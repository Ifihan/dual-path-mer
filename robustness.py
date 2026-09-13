"""RQ2 robustness: perturb key-frame indices with clamped Gaussian noise, measure degradation.

Loads the trained per-fold checkpoints, recomputes phase flow at perturbed onset/apex/offset
indices, and reports how pooled UF1/UAR degrade as sigma grows. Never touches training.
"""
import os
import json
import argparse
import numpy as np
import pandas as pd
import torch

from config import CFG
from data import loso_folds, nested_val_split
from preprocess import Aligner, clip_transform, feature_from_indices
from train import load_cache, norm_stats, device
from model import TwoPhaseMER
from evaluate import compute_metrics


def _perturb(idx, lo, hi, sigma, rng):
    return int(np.clip(round(idx + rng.normal(0, sigma)), lo, hi))


def run_robustness(run_name, build_model, sigmas=(0, 10, 20, 30), draws=3, seed=0, cfg=CFG):
    manifest = pd.read_pickle(os.path.join(cfg.cache_dir, "manifest.pkl"))  # resolved apex
    cache = load_cache(manifest, cfg)
    aligner, dev = Aligner(cfg), device()
    ckpt_dir = os.path.join(cfg.ckpt_dir, run_name, f"seed{seed}")
    pools = {(s, d): ([], []) for s in sigmas for d in range(draws)}

    for test_subj, train_idx, test_idx in loso_folds(manifest):
        train_idx = [i for i in train_idx if not manifest.loc[i, "repaired"]]
        tr_idx, _ = nested_val_split(manifest, train_idx, cfg.n_val_subjects, seed, test_subj)
        mean, std = norm_stats(manifest, tr_idx, cache)
        model = build_model().to(dev)
        model.load_state_dict(torch.load(os.path.join(ckpt_dir, f"{test_subj}.pt"), map_location=dev))
        model.eval()
        transforms = {i: clip_transform(manifest.loc[i], aligner) for i in test_idx}
        for s in sigmas:
            for d in range(draws):
                rng = np.random.default_rng(10_000 * s + d)
                preds, gts = pools[(s, d)]
                for i in test_idx:
                    feat = _clip_feature(manifest.loc[i], cache, transforms[i], aligner, s, rng, cfg)
                    x = torch.tensor((feat - mean) / std, dtype=torch.float32).unsqueeze(0).to(dev)
                    with torch.no_grad():
                        preds.append(model(x).argmax(1).item())
                    gts.append(int(manifest.loc[i, "label"]))

    return _aggregate(pools, sigmas, draws, run_name, seed, cfg)


def _clip_feature(row, cache, transform, aligner, sigma, rng, cfg):
    key = f"{row['subject']}__{row['filename']}"
    if sigma == 0:
        return cache[key]
    fmap, M = transform
    nums = sorted(fmap)
    lo, hi = nums[0], nums[-1]
    o = _perturb(int(row["onset"]), lo, hi, sigma, rng)
    a = _perturb(int(row["apex"]), lo, hi, sigma, rng)
    f = _perturb(int(row["offset"]), lo, hi, sigma, rng)
    feat = feature_from_indices(fmap, aligner, M, o, a, f, cfg.flow_size) if M is not None else None
    return feat if feat is not None else cache[key]


def _aggregate(pools, sigmas, draws, run_name, seed, cfg):
    curve = {}
    for s in sigmas:
        uf1 = [compute_metrics(*pools[(s, d)][::-1])["uf1"] for d in range(draws)]
        uar = [compute_metrics(*pools[(s, d)][::-1])["uar"] for d in range(draws)]
        curve[s] = dict(uf1_mean=float(np.mean(uf1)), uf1_std=float(np.std(uf1)),
                        uar_mean=float(np.mean(uar)), uar_std=float(np.std(uar)))
    runs_dir = os.path.join(cfg.results_dir, "runs", run_name)
    logs_dir = os.path.join(cfg.results_dir, "logs")
    os.makedirs(runs_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    with open(os.path.join(runs_dir, f"robustness_seed{seed}.json"), "w") as f:
        json.dump(curve, f, indent=2)
    lines = [f"sigma={s:2d}: UF1={curve[s]['uf1_mean']:.4f}±{curve[s]['uf1_std']:.4f} "
             f"UAR={curve[s]['uar_mean']:.4f}±{curve[s]['uar_std']:.4f}" for s in sigmas]
    open(os.path.join(logs_dir, f"robustness_{run_name}.log"), "w").write("\n".join(lines) + "\n")
    for ln in lines:
        print("  " + ln)
    return curve


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--phase_mode", default="dual")
    ap.add_argument("--positioner", default="softmax")
    ap.add_argument("--region_kind", default="au")
    ap.add_argument("--cross_phase", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draws", type=int, default=3)
    a = ap.parse_args()
    mk = dict(phase_mode=a.phase_mode, positioner=a.positioner,
              region_kind=a.region_kind, cross_phase=bool(a.cross_phase))
    run_robustness(a.run_name, lambda: TwoPhaseMER(**mk), draws=a.draws, seed=a.seed)
