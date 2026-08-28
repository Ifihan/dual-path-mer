"""Aggregate results across variants/seeds and plot learning + degradation curves."""
import os
import json
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CFG, CLASS_NAMES, CLASS_TO_IDX, CASME2_EMOTION_MAP, SAMM_EMOTION_MAP

EMOTION_TO_CLASS = {**CASME2_EMOTION_MAP, **SAMM_EMOTION_MAP}


def _seed_dirs(run_name):
    return sorted(glob.glob(os.path.join(CFG.results_dir, run_name, "seed*")))


def aggregate(run_names):
    # Mean +/- std of pooled metrics over seeds, per run.
    print(f"{'run':40s} {'UF1':>14s} {'UAR':>14s} {'ACC':>14s}")
    rows = []
    for run in run_names:
        vals = {k: [] for k in ("uf1", "uar", "acc")}
        for sd in _seed_dirs(run):
            p = os.path.join(sd, "result_summary.txt")
            if not os.path.exists(p):
                continue
            m = json.load(open(p))["uf1"] if False else _read_summary(p)
            for k in vals:
                vals[k].append(m[k])
        if not vals["uf1"]:
            continue
        cell = lambda k: f"{np.mean(vals[k]):.4f}±{np.std(vals[k]):.4f}"
        print(f"{run:40s} {cell('uf1'):>14s} {cell('uar'):>14s} {cell('acc'):>14s}")
        rows.append((run, vals))
    return rows


def _read_summary(path):
    # result_summary.txt = one text line then a JSON blob; parse the JSON.
    txt = open(path).read()
    return json.loads(txt[txt.index("{"):])


def plot_learning_curves(run_name, seed=0):
    # Mean train/val loss and val UF1 across folds (truncated to shortest fold).
    hists = [np.load(p, allow_pickle=True).item()
             for p in glob.glob(os.path.join(CFG.results_dir, run_name, f"seed{seed}", "*_history.npy"))]
    if not hists:
        print("no histories for", run_name)
        return
    n = min(len(h["train_loss"]) for h in hists)
    tr = np.mean([h["train_loss"][:n] for h in hists], axis=0)
    val = np.mean([h["val_loss"][:n] for h in hists], axis=0)
    uf1 = np.mean([h["val_uf1"][:n] for h in hists], axis=0)
    best = [h["best_epoch"] for h in hists]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(tr, label="train loss")
    ax[0].plot(val, label="val loss")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend()
    ax[0].set_title(f"{run_name}: mean loss (best epoch median={int(np.median(best))})")
    ax[1].plot(uf1, color="green"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val UF1")
    ax[1].set_title("mean validation UF1")
    fig.tight_layout()
    out = os.path.join(CFG.results_dir, run_name, f"curves_seed{seed}.png")
    fig.savefig(out, dpi=120); plt.close(fig)
    print("saved", out)


def plot_degradation(run_names, seed=0):
    # UF1 vs key-frame perturbation sigma, one line per run.
    fig, ax = plt.subplots(figsize=(6, 4))
    for run in run_names:
        p = os.path.join(CFG.results_dir, run, f"robustness_seed{seed}.json")
        if not os.path.exists(p):
            continue
        curve = json.load(open(p))
        sig = sorted(int(s) for s in curve)
        ax.errorbar(sig, [curve[str(s)]["uf1_mean"] for s in sig],
                    yerr=[curve[str(s)]["uf1_std"] for s in sig], marker="o", label=run)
    ax.set_xlabel("key-frame noise sigma (frames)"); ax.set_ylabel("pooled UF1")
    ax.set_title("Robustness to key-frame error"); ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(CFG.results_dir, "degradation.png")
    fig.savefig(out, dpi=120); plt.close(fig)
    print("saved", out)


def load_predictions(run_name, seed=0):
    p = os.path.join(CFG.results_dir, run_name, f"seed{seed}", "predictions.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def _heatmap(mat, row_labels, col_labels, title, path, row_norm=True):
    norm = mat / mat.sum(1, keepdims=True).clip(min=1) if row_norm else mat
    fig, ax = plt.subplots(figsize=(1.4 + 0.7 * len(col_labels), 1.2 + 0.5 * len(row_labels)))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=norm.max() if norm.size else 1)
    ax.set_xticks(range(len(col_labels))); ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > norm.max() * 0.6 else "black")
    ax.set_title(title); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    print("saved", path)


def plot_confusion(run_name, seed=0):
    # Standard 3x3 confusion matrix (true 3-class vs predicted 3-class).
    df = load_predictions(run_name, seed)
    if df is None:
        print("no predictions.csv for", run_name); return
    k = len(CLASS_NAMES)
    mat = np.zeros((k, k), dtype=int)
    for _, r in df.iterrows():
        mat[int(r["label"]), int(r["pred"])] += 1
    out = os.path.join(CFG.results_dir, run_name, f"confusion_seed{seed}.png")
    _heatmap(mat, CLASS_NAMES, CLASS_NAMES, f"{run_name}: confusion (row-normalised)", out)


def plot_emotion_breakdown(run_name, seed=0):
    # Original fine emotion (grouped) vs predicted 3-class: breaks the merged classes open.
    df = load_predictions(run_name, seed)
    if df is None:
        print("no predictions.csv for", run_name); return
    emotions = sorted(df["emotion"].unique(),
                      key=lambda e: (CLASS_TO_IDX[EMOTION_TO_CLASS[e]], e))
    mat = np.zeros((len(emotions), len(CLASS_NAMES)), dtype=int)
    for _, r in df.iterrows():
        mat[emotions.index(r["emotion"]), int(r["pred"])] += 1
    rows = [f"{e} ({EMOTION_TO_CLASS[e][:3]})" for e in emotions]
    out = os.path.join(CFG.results_dir, run_name, f"emotion_breakdown_seed{seed}.png")
    _heatmap(mat, rows, [f"pred {c}" for c in CLASS_NAMES],
             f"{run_name}: original emotion -> predicted class", out)
    print(f"  {run_name} predicted-class composition by original emotion:")
    for j, c in enumerate(CLASS_NAMES):
        comp = {emotions[i]: int(mat[i, j]) for i in range(len(emotions)) if mat[i, j]}
        print(f"    pred {c}: {comp}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--curves", action="store_true")
    ap.add_argument("--degradation", action="store_true")
    ap.add_argument("--confusion", action="store_true")
    ap.add_argument("--breakdown", action="store_true")
    a = ap.parse_args()
    aggregate(a.runs)
    for r in a.runs:
        if a.curves:
            plot_learning_curves(r)
        if a.confusion:
            plot_confusion(r)
        if a.breakdown:
            plot_emotion_breakdown(r)
    if a.degradation:
        plot_degradation(a.runs)
