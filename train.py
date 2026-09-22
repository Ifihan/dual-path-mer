"""LOSO training with nested validation, weighted CE, robust early stopping, and checkpointing."""
import os
import copy
import json
import shutil
import logging
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from config import CFG
from data import build_manifest, loso_folds, nested_val_split
from model import TwoPhaseMER
from evaluate import compute_metrics, format_metrics


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Clean run name: main variants by phase mode; ablations tagged only by the axis that changed.
def run_name_for(phase_mode, positioner, region_kind, cross_phase):
    tags = []
    if positioner != "softmax":
        tags.append("learnedpool")
    if region_kind != "au":
        tags.append("uniformgrid")
    if not cross_phase:
        tags.append("nofusion")
    return "_".join([phase_mode] + tags)


def make_logger(out_dir):
    # One log file per run/seed capturing config, per-epoch history, and results.
    logger = logging.getLogger(out_dir)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(os.path.join(out_dir, "train.log"), mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)
    logger.propagate = False
    return logger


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

    def __init__(self, patience=20, min_delta=1e-4, overfit_window=15, active=True):
        self.patience, self.min_delta, self.win, self.active = patience, min_delta, overfit_window, active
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
        if not self.active:  # keep best checkpoint but never halt (train full, observe curve)
            return False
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


def train_fold(manifest, cache, train_idx, val_idx, test_idx, cfg, seed, build_model, desc="", logger=None, verbose=True):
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
    stopper = EarlyStopping(cfg.patience, cfg.min_delta, cfg.overfit_window, cfg.early_stopping)
    val_uf1_hist = []

    if logger:
        logger.info(f"fold {desc}: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    bar = tqdm(range(cfg.max_epochs), desc=desc, leave=False, dynamic_ncols=True)
    for epoch in bar:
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
        vm = compute_metrics(vg, vp)
        v_uf1 = vm["uf1"]
        val_uf1_hist.append(v_uf1)
        # CausalNet's rule scores epochs on test-subject accuracy and halts once it reaches 1.0.
        score = vm["acc"] if cfg.select_on == "test" else v_uf1
        stop = stopper.step(epoch, tr_loss, v_loss, score, model)
        stop = stop or (cfg.select_on == "test" and score >= 1.0)
        if logger:
            logger.info(f"  epoch {epoch:3d}: train_loss={tr_loss:.4f} val_loss={v_loss:.4f} val_uf1={v_uf1:.4f}")
        bar.set_postfix(tr=f"{tr_loss:.3f}", val=f"{v_loss:.3f}", uf1=f"{v_uf1:.3f}", best=stopper.best_epoch)
        if verbose:  # per-epoch line printed above the live bar (CausalNet-style visibility)
            tqdm.write(f"  [{desc}] epoch {epoch:3d}: tr_loss={tr_loss:.4f} "
                       f"val_loss={v_loss:.4f} val_uf1={v_uf1:.4f} best_epoch={stopper.best_epoch}")
        if stop:
            break
    bar.close()
    if logger:
        logger.info(f"  -> best_epoch={stopper.best_epoch} best_val_uf1={stopper.best:.4f} (stopped at epoch {epoch})")

    model.load_state_dict(stopper.best_state)
    tp, tg, _ = predict(model, te_loader, dev)
    history = dict(train_loss=stopper.tr_hist, val_loss=stopper.val_hist,
                   val_uf1=val_uf1_hist, best_epoch=stopper.best_epoch)
    return tp, tg, stopper.best_state, history


def run_loso(cfg, build_model, seed, run_name, verbose=True):
    manifest, _ = build_manifest(verbose=False)
    cache = load_cache(manifest, cfg)
    runs_dir = os.path.join(cfg.results_dir, "runs", run_name, f"seed{seed}")
    logs_dir = os.path.join(cfg.results_dir, "logs")
    ckpt_dir = os.path.join(cfg.ckpt_dir, run_name, f"seed{seed}")
    for d in (runs_dir, logs_dir, ckpt_dir):
        os.makedirs(d, exist_ok=True)
    logger = make_logger(runs_dir)
    logger.info(f"run={run_name} seed={seed} device={device()}")
    logger.info(f"config: lr={cfg.lr} batch={cfg.batch_size} max_epochs={cfg.max_epochs} "
                f"patience={cfg.patience} min_delta={cfg.min_delta} overfit_window={cfg.overfit_window} "
                f"val_subjects={cfg.n_val_subjects} select_on={cfg.select_on}")
    logger.info(f"dataset: {len(manifest)} clips, {manifest['subject'].nunique()} folds, "
                f"classes={manifest['cls'].value_counts().to_dict()}")

    all_pred, all_gt, records, histories = [], [], [], {}
    fold_bar = tqdm(list(loso_folds(manifest)), desc=f"{run_name} seed{seed}", dynamic_ncols=True)
    for test_subj, train_idx, test_idx in fold_bar:
        # Repaired clips are excluded from train + val; kept only in the test fold.
        train_idx = [i for i in train_idx if not manifest.loc[i, "repaired"]]
        if cfg.select_on == "test":  # E5: no validation set, the test subject picks the epoch
            tr_idx, val_idx = train_idx, test_idx
        else:
            tr_idx, val_idx = nested_val_split(manifest, train_idx, cfg.n_val_subjects, seed, test_subj)
        tp, tg, state, hist = train_fold(manifest, cache, tr_idx, val_idx, test_idx,
                                         cfg, seed, build_model, test_subj, logger, verbose)
        all_pred += tp
        all_gt += tg
        histories[test_subj] = hist
        torch.save(state, os.path.join(ckpt_dir, f"{test_subj}.pt"))
        for j, i in enumerate(test_idx):  # keep original emotion so grouped classes can be broken open
            r = manifest.loc[i]
            records.append(dict(subject=test_subj, filename=r["filename"], dataset=r["dataset"],
                                emotion=r["emotion"], label=tg[j], pred=tp[j], repaired=bool(r["repaired"])))
        running = compute_metrics(all_gt, all_pred)["uf1"]
        fold_bar.set_postfix(uf1=f"{running:.4f}")
        logger.info(f"fold {test_subj} done: n={len(tg)} best_epoch={hist['best_epoch']} uf1_so_far={running:.4f}")
        if verbose:
            tqdm.write(f"  {test_subj}: n={len(tg)} best_epoch={hist['best_epoch']} uf1_so_far={running:.4f}")

    pd.DataFrame(records).to_csv(os.path.join(runs_dir, "preds.csv"), index=False)
    with open(os.path.join(runs_dir, "history.json"), "w") as f:
        json.dump(histories, f)
    metrics = compute_metrics(all_gt, all_pred)
    with open(os.path.join(runs_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"POOLED RESULT: {format_metrics(metrics)}")
    shutil.copy(os.path.join(runs_dir, "train.log"),
                os.path.join(logs_dir, f"accuracy_{run_name}.log"))  # quick-access log per variant
    print(f"[{run_name} seed{seed}] {format_metrics(metrics)}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase_mode", default="dual",
                    choices=["shared", "dual", "shared_matched"])
    ap.add_argument("--positioner", default="softmax", choices=["softmax", "learned"])
    ap.add_argument("--region_kind", default="au", choices=["au", "uniform"])
    ap.add_argument("--cross_phase", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=CFG.n_seeds)
    ap.add_argument("--max_epochs", type=int, default=CFG.max_epochs)
    ap.add_argument("--patience", type=int, default=CFG.patience)
    ap.add_argument("--no_early_stop", action="store_true", help="train full max_epochs, keep best checkpoint")
    ap.add_argument("--select_on", default="val", choices=["val", "test"],
                    help="test = CausalNet's rule (no val set, epoch chosen on the test subject)")
    args = ap.parse_args()
    CFG.max_epochs = args.max_epochs
    CFG.patience = args.patience
    CFG.early_stopping = not args.no_early_stop
    CFG.select_on = args.select_on
    mk = dict(phase_mode=args.phase_mode, positioner=args.positioner,
              region_kind=args.region_kind, cross_phase=bool(args.cross_phase))
    run_name = run_name_for(args.phase_mode, args.positioner, args.region_kind, bool(args.cross_phase))
    if args.select_on == "test":  # separate folders, never overwrite the nested-LOSO checkpoints
        run_name += "_testsel"
    for seed in range(args.seeds):
        run_loso(CFG, lambda: TwoPhaseMER(**mk), seed, run_name)


if __name__ == "__main__":
    main()
