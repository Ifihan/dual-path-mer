"""LOSO training with nested validation, weighted CE, robust early stopping, and checkpointing."""
import os
import copy
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from config import CFG
from data import build_manifest, loso_folds, nested_val_split
from model import PhaseDisentangledMER
from evaluate import compute_metrics, format_metrics


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_cache(manifest, cfg):
    # Preload all cached features into memory (small); key = subject__filename.
    cache = {}
    for _, r in manifest.iterrows():
        key = f"{r['subject']}__{r['filename']}"
        cache[key] = np.load(os.path.join(cfg.cache_dir, key + ".npy"))
    return cache


class MERDataset(Dataset):
    def __init__(self, manifest, idx, cache, mean, std):
        self.rows = manifest.loc[idx].reset_index(drop=True)
        self.cache, self.mean, self.std = cache, mean, std

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        feat = self.cache[f"{r['subject']}__{r['filename']}"]
        feat = (feat - self.mean) / self.std
        return torch.tensor(feat, dtype=torch.float32), int(r["label"])


def norm_stats(manifest, idx, cache):
    # Per-channel z-score stats from TRAINING samples only (shape (2,3,1,1)).
    feats = np.stack([cache[f"{r['subject']}__{r['filename']}"] for _, r in manifest.loc[idx].iterrows()])
    mean = feats.mean(axis=(0, 3, 4), keepdims=True)[0]
    std = feats.std(axis=(0, 3, 4), keepdims=True)[0] + 1e-6
    return mean, std


def class_weights(labels, n_classes=3):
    counts = np.bincount(labels, minlength=n_classes)
    w = len(labels) / (n_classes * np.clip(counts, 1, None))
    return torch.tensor(w, dtype=torch.float32)


class EarlyStopping:
    """Keep best val-UF1 checkpoint; distinguish plateau, overfitting, and stagnation."""

    def __init__(self, patience=20, min_delta=1e-4, overfit_window=15):
        self.patience, self.min_delta, self.win = patience, min_delta, overfit_window
        self.best, self.best_epoch, self.best_state = -1.0, -1, None
        self.wait, self.tr_hist, self.val_hist = 0, [], []

    def step(self, epoch, train_loss, val_loss, val_uf1, model):
        self.tr_hist.append(train_loss)
        self.val_hist.append(val_loss)
        if val_uf1 > self.best + self.min_delta:
            self.best, self.best_epoch = val_uf1, epoch
            self.best_state = copy.deepcopy(model.state_dict())
            self.wait = 0
        else:
            self.wait += 1
        return self.wait >= self.patience or self._overfitting()

    def _overfitting(self):
        # Sustained memorisation: train loss falling while val loss rising over a window.
        if len(self.val_hist) <= self.win:
            return False
        tr, val = self.tr_hist[-self.win:], self.val_hist[-self.win:]
        return tr[-1] < tr[0] - self.min_delta and val[-1] > val[0] + self.min_delta


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    preds, gts, loss_sum, crit = [], [], 0.0, nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        out = model(x)
        loss_sum += crit(out, y).item() * len(y)
        preds += out.argmax(1).cpu().tolist()
        gts += y.cpu().tolist()
    return preds, gts, loss_sum / max(len(gts), 1)


def train_fold(manifest, cache, train_idx, val_idx, test_idx, cfg, seed, build_model):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device()
    mean, std = norm_stats(manifest, train_idx, cache)
    dl = lambda idx, sh: DataLoader(MERDataset(manifest, idx, cache, mean, std),
                                    batch_size=cfg.batch_size, shuffle=sh)
    tr_loader, val_loader, te_loader = dl(train_idx, True), dl(val_idx, False), dl(test_idx, False)

    model = build_model().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    weights = class_weights(manifest.loc[train_idx, "label"].tolist()).to(dev)
    crit = nn.CrossEntropyLoss(weight=weights)
    stopper = EarlyStopping(cfg.patience, cfg.min_delta, cfg.overfit_window)
    val_uf1_hist = []

    for epoch in range(cfg.max_epochs):
        model.train()
        tr_loss = 0.0
        for x, y in tr_loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(y)
        tr_loss /= len(train_idx)
        vp, vg, v_loss = predict(model, val_loader, dev)
        v_uf1 = compute_metrics(vg, vp)["uf1"]
        val_uf1_hist.append(v_uf1)
        if stopper.step(epoch, tr_loss, v_loss, v_uf1, model):
            break

    model.load_state_dict(stopper.best_state)
    tp, tg, _ = predict(model, te_loader, dev)
    history = dict(train_loss=stopper.tr_hist, val_loss=stopper.val_hist,
                   val_uf1=val_uf1_hist, best_epoch=stopper.best_epoch)
    return tp, tg, stopper.best_state, history


def run_loso(cfg, build_model, seed, run_name, verbose=True):
    manifest, _ = build_manifest(verbose=False)
    cache = load_cache(manifest, cfg)
    out_dir = os.path.join(cfg.results_dir, run_name, f"seed{seed}")
    ckpt_dir = os.path.join(cfg.ckpt_dir, run_name, f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    all_pred, all_gt, records = [], [], []
    for test_subj, train_idx, test_idx in loso_folds(manifest):
        # Repaired clips are excluded from train + val; kept only in the test fold.
        train_idx = [i for i in train_idx if not manifest.loc[i, "repaired"]]
        tr_idx, val_idx = nested_val_split(manifest, train_idx, cfg.n_val_subjects, seed)
        tp, tg, state, hist = train_fold(manifest, cache, tr_idx, val_idx, test_idx, cfg, seed, build_model)
        all_pred += tp
        all_gt += tg
        torch.save(state, os.path.join(ckpt_dir, f"{test_subj}.pt"))
        _save_subject(out_dir, test_subj, tp, tg, hist)
        for j, i in enumerate(test_idx):  # keep original emotion so grouped classes can be broken open
            r = manifest.loc[i]
            records.append(dict(subject=test_subj, filename=r["filename"], dataset=r["dataset"],
                                emotion=r["emotion"], label=tg[j], pred=tp[j], repaired=bool(r["repaired"])))
        if verbose:
            print(f"  {test_subj}: n={len(tg)} best_epoch={hist['best_epoch']} "
                  f"uf1_so_far={compute_metrics(all_gt, all_pred)['uf1']:.4f}")

    pd.DataFrame(records).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
    metrics = compute_metrics(all_gt, all_pred)
    with open(os.path.join(out_dir, "result_summary.txt"), "w") as f:
        f.write(format_metrics(metrics) + "\n")
        json.dump(metrics, f, indent=2)
    print(f"[{run_name} seed{seed}] {format_metrics(metrics)}")
    return metrics


def _save_subject(out_dir, subj, preds, gts, hist):
    # Per-subject result file (CausalNet-style) + training history.
    with open(os.path.join(out_dir, f"{subj}.txt"), "w") as f:
        f.write(f"best_epoch {hist['best_epoch']}\n")
        f.write("pred,gt\n")
        for p, g in zip(preds, gts):
            f.write(f"{p},{g}\n")
    np.save(os.path.join(out_dir, f"{subj}_history.npy"), hist, allow_pickle=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase_mode", default="disentangled",
                    choices=["shared", "disentangled", "shared_wide"])
    ap.add_argument("--positioner", default="softmax", choices=["softmax", "learned"])
    ap.add_argument("--region_kind", default="au", choices=["au", "uniform"])
    ap.add_argument("--cross_phase", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=CFG.n_seeds)
    ap.add_argument("--max_epochs", type=int, default=CFG.max_epochs)
    args = ap.parse_args()
    CFG.max_epochs = args.max_epochs
    mk = dict(phase_mode=args.phase_mode, positioner=args.positioner,
              region_kind=args.region_kind, cross_phase=bool(args.cross_phase))
    run_name = f"{args.phase_mode}_{args.positioner}_{args.region_kind}_xph{args.cross_phase}"
    for seed in range(args.seeds):
        run_loso(CFG, lambda: PhaseDisentangledMER(**mk), seed, run_name)


if __name__ == "__main__":
    main()
