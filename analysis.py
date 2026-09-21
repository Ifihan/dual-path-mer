"""Aggregate results across variants/seeds and plot learning + degradation curves."""
import os
import json
import glob
import argparse
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CFG, CLASS_NAMES, CLASS_TO_IDX, CASME2_EMOTION_MAP, SAMM_EMOTION_MAP

EMOTION_TO_CLASS = {**CASME2_EMOTION_MAP, **SAMM_EMOTION_MAP}
RUNS = os.path.join(CFG.results_dir, "runs")
FIGDIR = os.path.join(CFG.results_dir, "figures")

COL_W, FULL_W = 3.3, 7.0  # single-column / full-width, inches, for the two-column paper

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.3,
    "legend.frameon": False,
})

# One colour per series, held constant across every figure so the mapping is learned once.
# Blue/orange/grey: the contribution advances, the baseline sits cool, the control recedes.
# Validated all-pairs (worst normal-vision dE 17.6, CVD 10.1). The grey is stepped light
# enough to stay separable from the blue in greyscale, since no hatch backs it up.
SERIES_COLORS = {"shared": "#1565c0", "dual": "#eb6834", "shared_matched": "#7c7c7c"}
# Ablations are not a series, so they share one hue and are read against a reference line.
ABLATION_COLOR = "#5b8ca8"


def set_run_dir(path):
    # Point every reader and writer at one run folder, archived or live.
    global RUNS, FIGDIR
    path = os.path.abspath(path)
    inner = os.path.join(path, "results")
    base = inner if os.path.isdir(os.path.join(inner, "runs")) else path
    RUNS = os.path.join(base, "runs")
    FIGDIR = os.path.join(path, "figures")
    CFG.results_dir = base


def _fig(name):
    os.makedirs(FIGDIR, exist_ok=True)
    return os.path.join(FIGDIR, name)


def _save(fig, name):
    out = _fig(f"{name}.png")
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def _metrics(run):
    out = []
    for sd in _seed_dirs(run):
        p = os.path.join(sd, "metrics.json")
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


# Pre-2026-09-03 runs use the old variant names; map them onto the canonical three.
ALIASES = {"disentangled": "dual", "shared_wide": "shared_matched",
           "disentangled_learnedpool": "dual_learnedpool",
           "disentangled_uniformgrid": "dual_uniformgrid",
           "disentangled_nofusion": "dual_nofusion"}


def _canon(run):
    return ALIASES.get(run, run)


def _colour(run):
    return SERIES_COLORS.get(_canon(run), ABLATION_COLOR)


def _wrap(run, width=13):
    return textwrap.fill(LABELS.get(_canon(run), run), width)


def _style(ax, runs):
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels([_wrap(r) for r in runs])
    ax.grid(axis="x", visible=False)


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
    have = [r for r in run_names
            if os.path.exists(os.path.join(RUNS, r, f"robustness_seed{seed}.json"))]
    if not have:
        print("no robustness sweeps in this run, skipping degradation plot")
        return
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


def _heatmap(mat, row_labels, col_labels, title, path, row_norm=True, xlab=None, ylab=None):
    # Cells carry the row share and the raw count, so the annotation matches the colour.
    mat = np.asarray(mat, dtype=float)
    norm = mat / mat.sum(1, keepdims=True).clip(min=1) if row_norm else mat
    fig, ax = plt.subplots(figsize=(1.6 + 0.8 * len(col_labels), 1.3 + 0.55 * len(row_labels)))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1 if row_norm else (norm.max() or 1))
    ax.set_xticks(range(len(col_labels))); ax.set_xticklabels(col_labels)
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels)
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            txt = f"{norm[i, j]:.2f}\n({int(mat[i, j])})" if row_norm else f"{int(mat[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                    color="white" if norm[i, j] > 0.6 else "black")
    if xlab: ax.set_xlabel(xlab)
    if ylab: ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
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
    _heatmap(mat, CLASS_NAMES, CLASS_NAMES, f"{LABELS.get(_canon(run_name), run_name)}: row share (count)",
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
    _heatmap(mat, rows, CLASS_NAMES,
             f"{LABELS.get(_canon(run_name), run_name)}: original emotion to predicted class",
             _fig(f"confusion_fine_{run_name}.png"),
             xlab="predicted class", ylab="original emotion")
    # per-fine-emotion sample distribution (test predictions), for the imbalance analysis
    dist = (df.groupby("emotion").size().rename("count").reset_index())
    dist["class"] = dist["emotion"].map(EMOTION_TO_CLASS)
    dist.sort_values(["class", "emotion"]).to_csv(
        os.path.join(CFG.results_dir, f"emotion_distribution_{run_name}.csv"), index=False)


MAIN = ["shared", "dual", "shared_matched"]
LABELS = {"shared": "Shared Phase Attention", "dual": "Dual-Path Attention",
          "shared_matched": "Shared (Capacity-Matched)",
          "dual_learnedpool": "Learned positioner", "dual_uniformgrid": "Uniform grid (no AU prior)",
          "dual_nofusion": "No cross-phase fusion"}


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
        L += ["", "## Ablations (dual-path model)", "", "| Ablation | UF1 | UAR | ACC |", "|---|---|---|---|"]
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


def _histories(run):
    # Every fold's history, pooled across seeds.
    out = []
    for sd in _seed_dirs(run):
        p = os.path.join(sd, "history.json")
        if os.path.exists(p):
            out += list(json.load(open(p)).values())
    return out


def _pooled(run, key):
    H = _histories(run)
    n = min(len(h[key]) for h in H)
    return np.array([h[key][:n] for h in H])


def plot_curves_compare(run_names, xmax=120):
    # All variants on one axis: where validation peaks, and how far past it training runs.
    runs = [r for r in run_names if _histories(r)]
    if not runs:
        return
    nf = len(_histories(runs[0]))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.4))
    for r in runs:
        uf = _pooled(r, "val_uf1")
        m = uf.mean(0)
        ci = 1.96 * uf.std(0) / np.sqrt(len(uf))
        x = np.arange(len(m))
        c = _colour(r)
        a1.fill_between(x, m - ci, m + ci, color=c, alpha=0.15, lw=0)
        a1.plot(x, m, color=c, lw=1.2, label=LABELS.get(r, r))
        pk = int(m.argmax())
        a1.plot([pk], [m[pk]], "o", ms=4, color=c, mec="white", mew=0.8, zorder=5)
        a1.annotate(str(pk), (pk, m[pk]), textcoords="offset points", xytext=(3, 4),
                    fontsize=6.5, color=c)
    a1.set_xlim(0, xmax)
    a1.set_xlabel("Epoch")
    a1.set_ylabel(f"Validation UF1\n(mean of {nf} folds, 95% CI)")
    a1.legend(loc="lower right")

    for r in runs:
        c = _colour(r)
        vl, tr = _pooled(r, "val_loss").mean(0), _pooled(r, "train_loss").mean(0)
        x = np.arange(len(vl))
        a2.plot(x, vl, color=c, lw=1.2)
        a2.plot(x, tr, color=c, lw=1.0, ls=":", alpha=0.85)
        mn = int(vl.argmin())
        a2.plot([mn], [vl[mn]], "o", ms=4, color=c, mec="white", mew=0.8, zorder=5)
    a2.set_xlim(0, xmax)
    a2.set_ylim(0, None)
    a2.set_xlabel("Epoch")
    a2.set_ylabel(f"Cross-entropy loss\n(mean of {nf} folds)")
    style = [plt.Line2D([], [], color="0.35", lw=1.2, label="validation"),
             plt.Line2D([], [], color="0.35", lw=1.0, ls=":", label="training")]
    a2.legend(handles=style, loc="upper left")
    fig.tight_layout()
    _save(fig, "curves_compare")


def plot_best_epoch(run_names):
    # Per-fold argmax vs the pooled peak: how unreliable per-fold selection is.
    runs = [r for r in run_names if _histories(r)]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for i, r in enumerate(runs):
        be = np.array([h["best_epoch"] for h in _histories(r)])
        c = _colour(r)
        y = len(runs) - 1 - i
        bp = ax.boxplot([be], positions=[y], orientation="horizontal", widths=0.5,
                        whis=(5, 95), showfliers=False, patch_artist=True)
        bp["boxes"][0].set(facecolor=c, alpha=0.45, edgecolor=c, lw=0.9)
        for k in ("whiskers", "caps"):
            for e in bp[k]:
                e.set(color=c, lw=0.9)
        bp["medians"][0].set(color="0.15", lw=1.4)
        ax.axvline(int(_pooled(r, "val_uf1").mean(0).argmax()), color=c, ls="--", lw=0.9)
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([_wrap(r, 16) for r in runs[::-1]])
    ax.set_xlim(0, None)
    ax.set_xlabel("Epoch of best validation UF1 per fold\n"
                  "(box = IQR, whiskers = 5th–95th pct; dashed = pooled peak)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, "best_epoch_spread")


def _cn_dataset(subj):
    # Composite subject ids: sub01 = CASME II, s01 = SMIC, 006 = SAMM.
    return "casme2" if subj.startswith("sub") else "smic" if subj.startswith("s") else "samm"


def _cn_seed_dirs(run_dir):
    # Seed folders sit at results/<mode>_seed<N>/, or one level deeper when a run groups
    # them under a sub-folder (e.g. results/nostop/<mode>_seed<N>/).
    base = os.path.join(os.path.abspath(run_dir), "results")
    dirs = [d for d in glob.glob(os.path.join(base, "*_seed*")) if os.path.isdir(d)]
    if not dirs:
        dirs = [d for d in glob.glob(os.path.join(base, "*", "*_seed*")) if os.path.isdir(d)]
    return sorted(dirs)


def causalnet_frames(run_dir):
    # matrix_acc holds [[pred, truth], ...] per clip, so per-clip predictions are recoverable.
    import re, ast
    preds, best = {}, {}
    for d in _cn_seed_dirs(run_dir):
        mode, seed = os.path.basename(d).rsplit("_seed", 1)
        rows, bs = [], []
        for f in sorted(glob.glob(os.path.join(d, "*_acc.txt"))):
            subj = os.path.basename(f)[: -len("_acc.txt")]
            t = open(f, errors="ignore").read()
            e = re.search(r"best epoach:\s*(\d+)", t)
            if e:
                bs.append(int(e.group(1)))
            m = re.search(r"matrix_acc:\s*(\[.*?\])\s*$", t, re.S | re.M)
            if m:
                for pair in ast.literal_eval(m.group(1)):
                    rows.append((subj, _cn_dataset(subj), int(pair[1]), int(pair[0])))
        if rows:
            preds.setdefault(mode, {})[seed] = pd.DataFrame(
                rows, columns=["subject", "dataset", "label", "pred"])
            best.setdefault(mode, []).extend(bs)
    return preds, best


def plot_causalnet_set(run_dir):
    # Same figure set as the MER runs, rebuilt from matrix_acc.
    from evaluate import compute_metrics
    preds, best = causalnet_frames(run_dir)
    if not preds:
        print("no matrix_acc data found, skipping CausalNet figures")
        return
    modes = sorted(preds, key=lambda m: (_canon(m) not in MAIN, _canon(m)))
    seeds = sorted(preds[modes[0]])
    n = len(seeds)
    met = {m: [compute_metrics(preds[m][s].label.tolist(), preds[m][s].pred.tolist())
               for s in sorted(preds[m])] for m in modes}

    print(f"{'variant':24} {'UF1':>16} {'UAR':>16} {'ACC':>16}   (n={n} seeds)")
    for m in modes:
        c = lambda k: f"{np.mean([x[k] for x in met[m]]):.4f}±{np.std([x[k] for x in met[m]]):.4f}"
        print(f"{m:24} {c('uf1'):>16} {c('uar'):>16} {c('acc'):>16}")

    # RQ1 bars, every seed shown
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    means = [np.mean([x["uf1"] for x in met[m]]) for m in modes]
    stds = [np.std([x["uf1"] for x in met[m]]) for m in modes]
    ax.bar(range(len(modes)), means, yerr=stds, capsize=3, edgecolor="white",
           color=[_colour(m) for m in modes], error_kw=dict(lw=1, ecolor="0.3"))
    for i, m in enumerate(modes):
        ax.scatter(np.full(n, i), [x["uf1"] for x in met[m]], s=8, color="0.2", zorder=3, alpha=.75)
    ax.set_ylim(0, max(a + b for a, b in zip(means, stds)) * 1.25)
    ax.set_ylabel(f"Unweighted F1 (mean of {n} seeds)")
    _style(ax, modes)
    _save(fig, "rq1_uf1")

    # Per-class F1
    x = np.arange(len(CLASS_NAMES)); w = 0.8 / len(modes)
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    for i, m in enumerate(modes):
        mean = [np.mean([x_["per_class_f1"][c] for x_ in met[m]]) for c in CLASS_NAMES]
        std = [np.std([x_["per_class_f1"][c] for x_ in met[m]]) for c in CLASS_NAMES]
        ax.bar(x + (i - (len(modes) - 1) / 2) * w, mean, w * .9, yerr=std, capsize=2,
               color=_colour(m), edgecolor="white", error_kw=dict(lw=.8, ecolor="0.3"),
               label=LABELS.get(_canon(m), m))
    ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES); ax.set_ylim(0, 1.0)
    ax.set_ylabel(f"Per-class F1 (mean of {n} seeds)")
    ax.grid(axis="x", visible=False); ax.legend(loc="upper right")
    _save(fig, "per_class_f1")

    # Per-dataset UF1 across the three composite datasets
    ds = [d for d in ("casme2", "smic", "samm")
          if (preds[modes[0]][seeds[0]].dataset == d).any()]
    x = np.arange(len(ds)); w = 0.8 / len(modes)
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    for i, m in enumerate(modes):
        mean, std = [], []
        for d in ds:
            v = [compute_metrics(df[df.dataset == d].label.tolist(),
                                 df[df.dataset == d].pred.tolist())["uf1"]
                 for df in preds[m].values()]
            mean.append(np.mean(v)); std.append(np.std(v))
        ax.bar(x + (i - (len(modes) - 1) / 2) * w, mean, w * .9, yerr=std, capsize=2,
               color=_colour(m), edgecolor="white", error_kw=dict(lw=.8, ecolor="0.3"),
               label=LABELS.get(_canon(m), m))
    ax.set_xticks(x); ax.set_xticklabels([d.upper() for d in ds]); ax.set_ylim(0, 1.0)
    ax.set_ylabel(f"Unweighted F1 (mean of {n} seeds)")
    ax.grid(axis="x", visible=False); ax.legend(loc="upper right")
    _save(fig, "per_dataset_uf1")

    # Confusion for each variant
    for m in modes:
        mat = np.zeros((len(CLASS_NAMES),) * 2, dtype=int)
        for df in preds[m].values():
            for lb, pr in zip(df.label, df.pred):
                mat[lb, pr] += 1
        _heatmap(mat, CLASS_NAMES, CLASS_NAMES,
                 f"{LABELS.get(_canon(m), m)}: confusion (row-normalised)",
                 _fig(f"confusion_{m}.png"))

    # Where each fold stopped
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for i, m in enumerate(modes):
        y = len(modes) - 1 - i
        bp = ax.boxplot([best[m]], positions=[y], orientation="horizontal", widths=0.5,
                        whis=(5, 95), showfliers=False, patch_artist=True)
        bp["boxes"][0].set(facecolor=_colour(m), alpha=.45, edgecolor=_colour(m), lw=.9)
        for k in ("whiskers", "caps"):
            for e in bp[k]:
                e.set(color=_colour(m), lw=.9)
        bp["medians"][0].set(color="0.15", lw=1.4)
    ax.set_yticks(range(len(modes)))
    ax.set_yticklabels([_wrap(m, 16) for m in modes[::-1]])
    ax.set_xlabel("Epoch of the retained checkpoint, per subject\n"
                  "(box = IQR, whiskers = 5th-95th pct)")
    ax.grid(axis="y", visible=False)
    _save(fig, "best_epoch_spread")


def causalnet_subject_acc(run_dir):
    # CausalNet layout: results/<mode>_seed<N>/<subject>_acc.txt, one 'best acc:' per subject.
    import re
    by_mode = {}
    for d in _cn_seed_dirs(run_dir):
        mode = os.path.basename(d).rsplit("_seed", 1)[0]
        for f in glob.glob(os.path.join(d, "*_acc.txt")):
            m = re.search(r"best acc:\s*([\d.]+)", open(f, errors="ignore").read())
            if m:
                by_mode.setdefault(mode, []).append(float(m.group(1)))
    return by_mode


def plot_causalnet_subjects(run_dir):
    # Per-subject accuracy is the only per-unit signal these runs keep. The pile-up at 1.000
    # is what the selection rule produces, so show the whole distribution, not a mean.
    by_mode = causalnet_subject_acc(run_dir)
    if not by_mode:
        print("no *_acc.txt found, skipping CausalNet subject plot")
        return
    modes = sorted(by_mode, key=lambda m: (_canon(m) not in MAIN, _canon(m)))
    edges = np.linspace(0, 1, 11)

    fig, axes = plt.subplots(1, len(modes), figsize=(FULL_W, 2.1), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, modes):
        v = np.array(by_mode[m])
        ax.hist(v, bins=edges, color=_colour(m), edgecolor="white", lw=0.6)
        perfect = int((v >= 1.0).sum())
        ax.set_title(f"{LABELS.get(_canon(m), m)}\n{perfect}/{len(v)} subjects at 1.000",
                     fontsize=7.5)
        ax.set_xlabel("per-subject accuracy")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel(f"subject-runs\n({len(by_mode[modes[0]])} per variant)")
    fig.tight_layout()
    _save(fig, "causalnet_subject_accuracy")


def plot_early_stop_effect(before_dir, after_dir, before_label="patience 40",
                           after_label="no early stop"):
    # Same nested protocol, two training lengths. Left: each seed's pooled UF1 before -> after,
    # joined so the pairing is visible. Right: where the retained checkpoint came from.
    # Hollow = before, filled = after, in both panels, so the run is never colour alone.
    from evaluate import compute_metrics
    runs = []
    for d in (before_dir, after_dir):
        preds, best = causalnet_frames(d)
        if not preds:
            print(f"no matrix_acc data under {d}, skipping early-stop figure")
            return
        uf1 = {m: {s: compute_metrics(df.label.tolist(), df.pred.tolist())["uf1"]
                   for s, df in preds[m].items()} for m in preds}
        runs.append((uf1, best))
    (u0, b0), (u1, b1) = runs
    modes = sorted(set(u0) & set(u1), key=lambda m: (_canon(m) not in MAIN, _canon(m)))
    budget = max(len(h["val_uf1"]) for sd in _cn_seed_dirs(after_dir)
                 if os.path.exists(os.path.join(sd, "history.json"))
                 for h in json.load(open(os.path.join(sd, "history.json"))).values())

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.7),
                                 gridspec_kw=dict(width_ratios=[1, 1.15]))
    rise = total = 0
    print(f"\nearly-stop effect: {os.path.basename(os.path.abspath(before_dir))} -> "
          f"{os.path.basename(os.path.abspath(after_dir))}")
    for i, m in enumerate(modes):
        c = _colour(m)
        seeds = sorted(set(u0[m]) & set(u1[m]))
        y0 = np.array([u0[m][s] for s in seeds]); y1 = np.array([u1[m][s] for s in seeds])
        x0, x1 = i - 0.2, i + 0.2
        for a, b in zip(y0, y1):
            a1.plot([x0, x1], [a, b], color=c, lw=0.9, alpha=0.55, zorder=2)
        a1.scatter(np.full(len(y0), x0), y0, s=16, facecolor="white", edgecolor=c, lw=1.0, zorder=3)
        a1.scatter(np.full(len(y1), x1), y1, s=16, color=c, edgecolor="white", lw=0.5, zorder=3)
        for x, y, ha in ((x0, y0, "right"), (x1, y1, "left")):
            a1.plot([x - 0.07, x + 0.07], [y.mean()] * 2, color="0.15", lw=1.4, zorder=4)
            a1.text(x + (-0.14 if ha == "right" else 0.14), y.mean(), f"{y.mean():.2f}",
                    ha=ha, va="center", fontsize=7, color="0.15")
        rise += int((y1 > y0).sum()); total += len(seeds)
        print(f"  {m:16} UF1 {y0.mean():.4f}±{y0.std():.4f} -> {y1.mean():.4f}±{y1.std():.4f}"
              f"  rising {(y1 > y0).sum()}/{len(seeds)}  median retained epoch "
              f"{np.median(b0[m]):.0f} -> {np.median(b1[m]):.0f}  (n={len(seeds)} seeds, "
              f"{len(b0[m])}/{len(b1[m])} subject-runs)")
    n = total // len(modes)
    a1.set_xticks(range(len(modes)))
    a1.set_xticklabels([_wrap(m, 14) for m in modes])
    a1.set_xlim(-0.8, len(modes) - 0.35)
    a1.set_ylim(0, 0.85)
    a1.set_ylabel(f"Pooled unweighted F1\n(one line per seed, n={n}; bar = mean)")
    a1.grid(axis="x", visible=False)
    a1.set_title(f"UF1 rises for {rise} of {total} seed pairs", fontsize=8, loc="left")

    rng = np.random.default_rng(0)
    yt, yl = [], []
    for i, m in enumerate(modes):
        c = _colour(m)
        g = (len(modes) - 1 - i) * 1.0
        for off, vals, filled in ((0.2, b0[m], False), (-0.2, b1[m], True)):
            y = g + off
            v = np.asarray(vals)
            a2.scatter(v, y + rng.uniform(-0.11, 0.11, len(v)), s=2.5, lw=0,
                       color=c, alpha=0.35 if filled else 0.5, zorder=2)
            bp = a2.boxplot([v], positions=[y], orientation="horizontal", widths=0.3,
                            whis=(5, 95), showfliers=False, patch_artist=True, zorder=3)
            face = (*matplotlib.colors.to_rgb(c), 0.55) if filled else (1, 1, 1, 0.0)
            bp["boxes"][0].set(facecolor=face, edgecolor=c, lw=1.0)
            for k in ("whiskers", "caps"):
                for e in bp[k]:
                    e.set(color=c, lw=0.9)
            bp["medians"][0].set(color="0.15", lw=1.4)
            med = np.median(v)
            a2.text(budget + 5, y, f"median {med:.0f}", va="center", fontsize=7, color="0.15")
        yt.append(g); yl.append(_wrap(m, 14))
    a2.axvline(budget, color="0.5", ls=":", lw=0.9)
    a2.text(budget - 2, len(modes) - 0.45, f"{budget}-epoch budget", ha="right", va="top",
            fontsize=7, color="0.4")
    a2.set_yticks(yt); a2.set_yticklabels(yl)
    a2.set_ylim(-0.55, len(modes) - 0.45)
    a2.set_xlim(0, budget * 1.2)
    a2.set_xlabel(f"Epoch of the retained checkpoint, per subject\n"
                  f"({len(b1[modes[0]])} per variant; box = IQR, whiskers = 5th-95th pct)")
    a2.grid(axis="y", visible=False)

    key = [plt.Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec="0.3", mew=1.0,
                      label=f"{before_label} ({os.path.basename(os.path.abspath(before_dir))})"),
           plt.Line2D([], [], ls="", marker="o", ms=4.5, mfc="0.3", mec="white", mew=0.5,
                      label=f"{after_label} ({os.path.basename(os.path.abspath(after_dir))})")]
    fig.legend(handles=key, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07),
               handletextpad=0.3, columnspacing=1.5)
    fig.tight_layout()
    _save(fig, "early_stop_effect")


def plot_ablations(run_names, full="dual"):
    # Removing a component is an effect, not a series: one hue, sorted, against the full model.
    full = next((r for r in run_names if _canon(r) == full), full)  # tolerate old variant names
    abl = [r for r in run_names if _canon(r) not in MAIN and _metrics(r)]
    if not abl or not _metrics(full):
        return
    ref = np.mean([m["uf1"] for m in _metrics(full)])
    vals = {r: [m["uf1"] for m in _metrics(r)] for r in abl}
    order = sorted(abl, key=lambda r: np.mean(vals[r]))
    n = len(vals[order[0]])
    y = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(COL_W, 0.55 * len(order) + 1.2))
    ax.barh(y, [np.mean(vals[r]) for r in order],
            xerr=[np.std(vals[r]) for r in order], capsize=3,
            color=ABLATION_COLOR, edgecolor="white", error_kw=dict(lw=1, ecolor="0.3"))
    for i, r in enumerate(order):
        ax.scatter(vals[r], np.full(n, i), s=8, color="0.2", zorder=3, alpha=0.75)
    ax.axvline(ref, color=_colour(full), lw=1.2, ls="--", zorder=4)
    ax.text(ref, len(order) - 0.35, f" {LABELS.get(full, full)} ({ref:.3f})",
            color=_colour(full), fontsize=7, va="bottom")
    ax.set_yticks(y); ax.set_yticklabels([_wrap(r, 18) for r in order])
    ax.set_xlim(0, max(ref, max(np.mean(vals[r]) for r in order)) * 1.35)
    ax.set_xlabel(f"Unweighted F1 (mean of {n} seeds)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, "ablations")


def plot_rq1(run_names):
    # Bar = mean over seeds, dots = every seed, so the spread is never hidden.
    runs = [r for r in run_names if _canon(r) in MAIN and _metrics(r)]
    if not runs:
        return
    vals = {r: [m["uf1"] for m in _metrics(r)] for r in runs}
    means = [np.mean(vals[r]) for r in runs]
    stds = [np.std(vals[r]) for r in runs]
    n = len(vals[runs[0]])

    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    bars = ax.bar(range(len(runs)), means, yerr=stds, capsize=3, edgecolor="white",
                  color=[_colour(r) for r in runs],
                  error_kw=dict(lw=1, ecolor="0.3"))
    for i, r in enumerate(runs):
        ax.scatter(np.full(n, i), vals[r], s=8, color="0.2", zorder=3, alpha=0.75)
    ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.3)
    ax.set_ylabel(f"Unweighted F1 (mean of {n} seeds)")
    _style(ax, runs)
    _save(fig, "rq1_uf1")


def plot_per_class(run_names):
    # Where the gain comes from: per-class F1, grouped by emotion class.
    runs = [r for r in run_names if _metrics(r)]
    if not runs:
        return
    n = len(_metrics(runs[0]))
    x = np.arange(len(CLASS_NAMES))
    w = 0.8 / len(runs)

    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    for i, r in enumerate(runs):
        ms = _metrics(r)
        mean = [np.mean([m["per_class_f1"][c] for m in ms]) for c in CLASS_NAMES]
        std = [np.std([m["per_class_f1"][c] for m in ms]) for c in CLASS_NAMES]
        off = (i - (len(runs) - 1) / 2) * w
        b = ax.bar(x + off, mean, w * 0.9, yerr=std, capsize=2,
                   color=_colour(r), edgecolor="white",
                   error_kw=dict(lw=0.8, ecolor="0.3"), label=LABELS.get(r, r))
    ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(f"Per-class F1 (mean of {n} seeds)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=1)
    _save(fig, "per_class_f1")


def plot_per_dataset(run_names, datasets=("casme2", "samm")):
    # Does the effect hold on both source datasets, or only one?
    from evaluate import compute_metrics
    runs = [r for r in run_names if _seed_dirs(r)]
    if not runs:
        return
    x = np.arange(len(datasets))
    w = 0.8 / len(runs)

    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    n = 0
    for i, r in enumerate(runs):
        mean, std = [], []
        for ds in datasets:
            per_seed = []
            for s in range(len(_seed_dirs(r))):
                df = load_predictions(r, s)
                if df is None:
                    continue
                d = df[df["dataset"] == ds]
                per_seed.append(compute_metrics(d["label"].tolist(), d["pred"].tolist())["uf1"])
            n = max(n, len(per_seed))
            mean.append(np.mean(per_seed)); std.append(np.std(per_seed))
        off = (i - (len(runs) - 1) / 2) * w
        b = ax.bar(x + off, mean, w * 0.9, yerr=std, capsize=2,
                   color=_colour(r), edgecolor="white",
                   error_kw=dict(lw=0.8, ecolor="0.3"), label=LABELS.get(r, r))
    ax.set_xticks(x); ax.set_xticklabels([d.upper() for d in datasets])
    ax.set_ylim(0, 0.75)
    ax.set_ylabel(f"Unweighted F1 (mean of {n} seeds)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    _save(fig, "per_dataset_uf1")


def plot_seed_deltas(run_names, reference="dual"):
    # Seeds are matched across variants, so the comparison is paired: plot every difference.
    reference = next((r for r in run_names if _canon(r) == reference), reference)
    others = [r for r in run_names if r != reference and _metrics(r)]
    if not _metrics(reference) or not others:
        return
    ref = [m["uf1"] for m in _metrics(reference)]

    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    for i, r in enumerate(others):
        d = np.array(ref) - np.array([m["uf1"] for m in _metrics(r)])
        ax.scatter(np.full(len(d), i), d, s=18, color=_colour(r), zorder=3)
        ax.plot([i - 0.2, i + 0.2], [d.mean()] * 2, color="0.25", lw=1.4, zorder=4)
        ax.text(i + 0.26, d.mean(), f"{d.mean():+.3f}", fontsize=7, va="center")
    ax.axhline(0, color="0.3", lw=1)
    ax.set_xlim(-0.5, len(others) - 0.3)
    ax.set_xticks(range(len(others)))
    ax.set_xticklabels([_wrap(r) for r in others])
    ax.set_ylabel(f"{LABELS.get(reference, reference)}\nminus control (UF1, per seed)")
    ax.grid(axis="x", visible=False)
    _save(fig, "seed_deltas")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", help="Run folder, e.g. mer_on_nested_loso_converged_20260914. "
                                      "Defaults to the live results/ directory.")
    ap.add_argument("--runs", nargs="+", default=["shared", "dual", "shared_matched"])
    ap.add_argument("--all", action="store_true", help="Every figure this run supports.")
    ap.add_argument("--causalnet", action="store_true",
                    help="Run folder is CausalNet-style (results/<mode>_seed<N>/*_acc.txt).")
    ap.add_argument("--early-stop-baseline", metavar="RUN_DIR",
                    help="With --causalnet: an earlier CausalNet run on the same protocol but "
                         "with early stopping; adds early_stop_effect.png comparing the two.")
    ap.add_argument("--curves", action="store_true")
    ap.add_argument("--degradation", action="store_true")
    ap.add_argument("--confusion", action="store_true")
    ap.add_argument("--breakdown", action="store_true")
    a = ap.parse_args()
    if a.causalnet:
        if not a.run_dir:
            raise SystemExit("--causalnet needs --run-dir")
        FIGDIR = os.path.join(os.path.abspath(a.run_dir), "figures")
        plot_causalnet_subjects(a.run_dir)
        plot_causalnet_set(a.run_dir)
        if a.early_stop_baseline:
            plot_early_stop_effect(a.early_stop_baseline, a.run_dir)
        raise SystemExit(0)
    if a.run_dir:
        set_run_dir(a.run_dir)
    runs = [r for r in a.runs if _seed_dirs(r)]  # only what this run actually contains
    if not runs:
        raise SystemExit(f"no runs found under {RUNS}")
    print(f"run dir: {RUNS}\nfigures: {FIGDIR}\nvariants: {', '.join(runs)}\n")

    aggregate(runs)
    write_summary(runs)
    main = [r for r in runs if _canon(r) in MAIN]  # the three-way comparison keeps its own colours
    plot_rq1(main)
    plot_per_class(main)
    plot_per_dataset(main)
    plot_seed_deltas(main)
    plot_curves_compare(main)
    plot_best_epoch(main)
    plot_ablations(runs)
    for r in runs:
        if a.all or a.curves:
            plot_learning_curves(r)
        if a.all or a.confusion:
            plot_confusion(r)
        if a.all or a.breakdown:
            plot_emotion_breakdown(r)
    if a.all or a.degradation:
        plot_degradation(runs)
