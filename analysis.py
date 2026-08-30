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
RUNS = os.path.join(CFG.results_dir, "runs")


def _fig(name):
    os.makedirs(os.path.join(CFG.results_dir, "figures"), exist_ok=True)
    return os.path.join(CFG.results_dir, "figures", name)


def _seed_dirs(run_name):
    return sorted(glob.glob(os.path.join(RUNS, run_name, "seed*")))


def aggregate(run_names):
    # Mean +/- std of pooled metrics over seeds, per run.
    print(f"{'run':40s} {'UF1':>14s} {'UAR':>14s} {'ACC':>14s}")
    rows = []
    for run in run_names:
        vals = {k: [] for k in ("uf1", "uar", "acc")}
        for sd in _seed_dirs(run):
            p = os.path.join(sd, "metrics.json")
            if not os.path.exists(p):
                continue
            m = json.load(open(p))
            for k in vals:
                vals[k].append(m[k])
        if not vals["uf1"]:
            continue
        cell = lambda k: f"{np.mean(vals[k]):.4f}±{np.std(vals[k]):.4f}"
        print(f"{run:40s} {cell('uf1'):>14s} {cell('uar'):>14s} {cell('acc'):>14s}")
        rows.append((run, vals))
    return rows


def plot_learning_curves(run_name, seed=0):
    # Mean train/val loss and val UF1 across folds (truncated to shortest fold).
    hp = os.path.join(RUNS, run_name, f"seed{seed}", "history.json")
    if not os.path.exists(hp):
        print("no history.json for", run_name)
        return
    hists = list(json.load(open(hp)).values())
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
    out = _fig(f"history_{run_name}.png")
    fig.savefig(out, dpi=120); plt.close(fig)
    print("saved", out)


def plot_degradation(run_names, seed=0):
    # UF1 vs key-frame perturbation sigma, one line per run.
    fig, ax = plt.subplots(figsize=(6, 4))
    for run in run_names:
        p = os.path.join(RUNS, run, f"robustness_seed{seed}.json")
        if not os.path.exists(p):
            continue
        curve = json.load(open(p))
        sig = sorted(int(s) for s in curve)
        ax.errorbar(sig, [curve[str(s)]["uf1_mean"] for s in sig],
                    yerr=[curve[str(s)]["uf1_std"] for s in sig], marker="o", label=LABELS.get(run, run))
    ax.set_xlabel("key-frame noise sigma (frames)"); ax.set_ylabel("pooled UF1")
    ax.set_title("Robustness to key-frame error"); ax.legend(fontsize=7)
    fig.tight_layout()
    out = _fig("degradation.png")
    fig.savefig(out, dpi=120); plt.close(fig)
    print("saved", out)


def load_predictions(run_name, seed=0):
    p = os.path.join(RUNS, run_name, f"seed{seed}", "preds.csv")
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
    _heatmap(mat, CLASS_NAMES, CLASS_NAMES, f"{run_name}: confusion (row-normalised)",
             _fig(f"confusion_{run_name}.png"))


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
    _heatmap(mat, rows, [f"pred {c}" for c in CLASS_NAMES],
             f"{run_name}: original emotion -> predicted class", _fig(f"confusion_fine_{run_name}.png"))
    # per-fine-emotion sample distribution (test predictions), for the imbalance analysis
    dist = (df.groupby("emotion").size().rename("count").reset_index())
    dist["class"] = dist["emotion"].map(EMOTION_TO_CLASS)
    dist.sort_values(["class", "emotion"]).to_csv(
        os.path.join(CFG.results_dir, f"emotion_distribution_{run_name}.csv"), index=False)


MAIN = ["shared", "disentangled", "shared_wide"]
LABELS = {"shared": "Shared (baseline)", "disentangled": "Disentangled (proposed)",
          "shared_wide": "Shared-wide (capacity control)",
          "disentangled_learnedpool": "Learned positioner", "disentangled_uniformgrid": "Uniform grid (no AU prior)",
          "disentangled_nofusion": "No cross-phase fusion"}


def _agg_run(run):
    vals = {k: [] for k in ("uf1", "uar", "acc")}
    for sd in _seed_dirs(run):
        p = os.path.join(sd, "metrics.json")
        if os.path.exists(p):
            m = json.load(open(p))
            for k in vals:
                vals[k].append(m[k])
    return vals


def write_summary(run_names, seed=0):
    # One readable results/SUMMARY.md: RQ1 accuracy, ablations, and RQ2 robustness.
    cell = lambda v, k: f"{np.mean(v[k]):.4f} ± {np.std(v[k]):.4f}" if v[k] else "—"
    L = ["# Results summary", ""]
    L += ["## RQ1 — recognition accuracy (LOSO, pooled, mean ± std over seeds)", "",
          "| Variant | UF1 | UAR | ACC |", "|---|---|---|---|"]
    for r in [x for x in run_names if x in MAIN]:
        v = _agg_run(r)
        L.append(f"| {LABELS.get(r, r)} | {cell(v,'uf1')} | {cell(v,'uar')} | {cell(v,'acc')} |")
    abl = [x for x in run_names if x not in MAIN]
    if abl:
        L += ["", "## Ablations (disentangled model)", "", "| Ablation | UF1 | UAR | ACC |", "|---|---|---|---|"]
        for r in abl:
            v = _agg_run(r)
            L.append(f"| {LABELS.get(r, r)} | {cell(v,'uf1')} | {cell(v,'uar')} | {cell(v,'acc')} |")
    rob = [(r, json.load(open(os.path.join(RUNS, r, f"robustness_seed{seed}.json"))))
           for r in run_names if os.path.exists(os.path.join(RUNS, r, f"robustness_seed{seed}.json"))]
    if rob:
        sig = sorted(int(s) for s in rob[0][1])
        L += ["", "## RQ2 — robustness (pooled UF1 vs key-frame noise σ)", "",
              "| Variant | " + " | ".join(f"σ={s}" for s in sig) + " |", "|---|" + "---|" * len(sig)]
        for r, c in rob:
            L.append(f"| {LABELS.get(r, r)} | " + " | ".join(f"{c[str(s)]['uf1_mean']:.4f}" for s in sig) + " |")
    out = os.path.join(CFG.results_dir, "SUMMARY.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--curves", action="store_true")
    ap.add_argument("--degradation", action="store_true")
    ap.add_argument("--confusion", action="store_true")
    ap.add_argument("--breakdown", action="store_true")
    a = ap.parse_args()
    aggregate(a.runs)
    write_summary(a.runs)
    for r in a.runs:
        if a.curves:
            plot_learning_curves(r)
        if a.confusion:
            plot_confusion(r)
        if a.breakdown:
            plot_emotion_breakdown(r)
    if a.degradation:
        plot_degradation(a.runs)
