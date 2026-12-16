"""Aggregate results across variants/seeds and plot learning + degradation curves."""
import os
import json
import glob
import argparse
import textwrap
import numpy as np
import pandas as pd
from scipy import stats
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


def _runs_root(run_dir):
    # -> (results/runs, results) for an archived run folder, or the folder itself if it is
    # already a results base. Used to read a second run without disturbing the globals.
    path = os.path.abspath(run_dir)
    inner = os.path.join(path, "results")
    base = inner if os.path.isdir(os.path.join(inner, "runs")) else path
    return os.path.join(base, "runs"), base


def set_run_dir(path):
    # Point every reader and writer at one run folder, archived or live.
    global RUNS, FIGDIR
    RUNS, base = _runs_root(path)
    FIGDIR = os.path.join(os.path.abspath(path), "figures")
    CFG.results_dir = base


def _fig(name):
    os.makedirs(FIGDIR, exist_ok=True)
    return os.path.join(FIGDIR, name)


def _save(fig, name):
    out = _fig(f"{name}.png")
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


def _metrics(run, root=None):
    # root: an alternative results/runs directory, for reading a variant from another run.
    out = []
    for sd in _seed_dirs(run, root):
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


def _seed_dirs(run_name, root=None):
    return sorted(glob.glob(os.path.join(root or RUNS, run_name, "seed*")))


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


def _robustness(run):
    # -> (sigmas, seeds x sigmas array of pooled UF1, each already averaged over its noise draws).
    paths = sorted(glob.glob(os.path.join(RUNS, run, "robustness_seed*.json")))
    if not paths:
        return None, None
    curves = [json.load(open(p)) for p in paths]
    sig = sorted(int(k) for k in curves[0])
    return sig, np.array([[c[str(k)]["uf1_mean"] for k in sig] for c in curves])


def plot_degradation(run_names):
    # RQ2. Left: UF1 as key-frame noise grows. Right: the drop from each seed's own clean score,
    # which is the robustness question itself. Band = 95% interval of the mean across seeds.
    have = [(r, *_robustness(r)) for r in run_names if _robustness(r)[0]]
    if not have:
        print("no robustness sweeps in this run, skipping degradation plot")
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.4))
    for r, sig, u in have:
        n = len(u)
        for ax, y in ((a1, u), (a2, u - u[:, [0]])):
            m = y.mean(0)
            h = stats.t.ppf(0.975, n - 1) * y.std(0, ddof=1) / np.sqrt(n) if n > 1 else 0 * m
            ax.fill_between(sig, m - h, m + h, color=_colour(r), alpha=0.18, lw=0)
            ax.plot(sig, m, marker="o", ms=3.5, color=_colour(r), label=LABELS.get(_canon(r), r))
    for ax in (a1, a2):
        ax.set_xlabel("key-frame noise $\\sigma$ (frames)")
        ax.set_xticks(have[0][1])
    a1.set_ylabel("UF1")
    a2.set_ylabel("change from clean UF1")
    a2.axhline(0, color="0.3", lw=1)
    fig.tight_layout()
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=len(have), frameon=False)
    _save(fig, "degradation")


def load_predictions(run_name, seed=0):
    p = os.path.join(RUNS, run_name, f"seed{seed}", "preds.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def _heatmap(mat, row_labels, col_labels, title, path, row_norm=True, xlab=None, ylab=None, sd=None):
    # Cells carry the row share and the raw count, so the annotation matches the colour.
    # With sd, mat is already a mean row share and the cell shows its spread across seeds.
    mat = np.asarray(mat, dtype=float)
    norm = mat if sd is not None else (mat / mat.sum(1, keepdims=True).clip(min=1) if row_norm else mat)
    fig, ax = plt.subplots(figsize=(1.6 + 0.8 * len(col_labels), 1.3 + 0.55 * len(row_labels)))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1 if row_norm else (norm.max() or 1))
    ax.set_xticks(range(len(col_labels))); ax.set_xticklabels(col_labels)
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels)
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if sd is not None:
                txt = f"{norm[i, j]:.2f}\n\u00b1{sd[i, j]:.2f}"
            else:
                txt = f"{norm[i, j]:.2f}\n({int(mat[i, j])})" if row_norm else f"{int(mat[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                    color="white" if norm[i, j] > 0.6 else "black")
    if xlab: ax.set_xlabel(xlab)
    if ylab: ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    print("saved", path)


def _seed_preds(run_name):
    # Every seed's predictions; all seeds test the same clips.
    paths = [os.path.join(sd, "preds.csv") for sd in _seed_dirs(run_name)]
    return [pd.read_csv(p) for p in paths if os.path.exists(p)]


def _row_shares(dfs, rows, row_of):
    # Row-normalised confusion per seed, then mean and std across seeds; n = clips per row.
    mats = []
    for df in dfs:
        m = np.zeros((len(rows), len(CLASS_NAMES)))
        for r, p in zip(row_of(df), df["pred"].astype(int)):
            m[rows.index(r), p] += 1
        mats.append(m)
    n = mats[0].sum(1).astype(int)
    shares = np.array([m / m.sum(1, keepdims=True).clip(min=1) for m in mats])
    return shares.mean(0), shares.std(0), n


def plot_confusion(run_name):
    # 3x3 confusion, row shares averaged over seeds with their spread.
    dfs = _seed_preds(run_name)
    if not dfs:
        print("no predictions.csv for", run_name); return
    mean, sd, n = _row_shares(dfs, list(range(len(CLASS_NAMES))), lambda d: d["label"].astype(int))
    rows = [f"{c} ({k})" for c, k in zip(CLASS_NAMES, n)]
    _heatmap(mean, rows, CLASS_NAMES,
             "",
             _fig(f"confusion_{run_name}.png"), xlab="predicted class", ylab="true class (clips)", sd=sd)


def plot_emotion_breakdown(run_name):
    # Original fine emotion vs predicted 3-class, averaged over seeds: breaks the merged classes open.
    dfs = _seed_preds(run_name)
    if not dfs:
        print("no predictions.csv for", run_name); return
    df = dfs[0]
    emotions = sorted(df["emotion"].unique(),
                      key=lambda e: (CLASS_TO_IDX[EMOTION_TO_CLASS[e]], e))
    mean, sd, n = _row_shares(dfs, emotions, lambda d: d["emotion"])
    rows = [f"{e}, {EMOTION_TO_CLASS[e][:3]} ({k})" for e, k in zip(emotions, n)]
    _heatmap(mean, rows, CLASS_NAMES,
             "",
             _fig(f"confusion_fine_{run_name}.png"),
             xlab="predicted class", ylab="original emotion (clips)", sd=sd)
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
    rob = [(r, *_robustness(r)) for r in run_names if _robustness(r)[0]]
    if rob:
        sig = rob[0][1]
        L += ["", f"## RQ2 — robustness (pooled UF1 vs key-frame noise σ, mean ± std over {len(rob[0][2])} seeds)", "",
              "| Variant | " + " | ".join(f"σ={s}" for s in sig) + " |", "|---|" + "---|" * len(sig)]
        for r, _, u in rob:
            L.append(f"| {LABELS.get(r, r)} | " + " | ".join(f"{m:.4f} ± {d:.4f}" for m, d in zip(u.mean(0), u.std(0))) + " |")
    out = os.path.join(CFG.results_dir, "SUMMARY.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("saved", out)


def _histories(run, root=None):
    # Every fold's history, pooled across seeds.
    out = []
    for sd in _seed_dirs(run, root):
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
    a1.set_ylabel("validation UF1")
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
    a2.set_ylabel("loss")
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
    ax.set_ylabel("UF1")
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
    ax.set_ylabel("per-class F1")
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
    ax.set_ylabel("UF1")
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


def plot_selection_contrast(test_dir, nested_dir, mode="shared"):
    # One CausalNet configuration under two selection rules: what choosing the epoch on the
    # test subject does to per-subject accuracy.
    panels = [("Own protocol:\ntest subject picks epoch", test_dir),
              ("Nested LOSO:\nvalidation picks epoch", nested_dir)]
    edges = np.linspace(0, 1, 11)
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.2), sharey=True)
    for ax, (title, d) in zip(axes, panels):
        by = {_canon(k): v for k, v in causalnet_subject_acc(d).items()}
        v = np.array(by[_canon(mode)])
        ax.hist(v, bins=edges, weights=np.full(len(v), 1 / len(v)), color=_colour(mode),
                edgecolor="white", lw=0.6)
        ax.set_title(f"{title}\n{(v >= 1).mean():.0%} of subjects at 1.000", fontsize=7)
        ax.set_xlabel("per-subject accuracy")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("share of subject-runs")
    fig.tight_layout()
    _save(fig, "selection_contrast")


def _cn_uf1(run_dir):
    # {variant: [composite UF1 per seed]} from CausalNet's own CausalNet.xlsx output.
    out = {}
    for d in _cn_seed_dirs(run_dir):
        x = pd.read_excel(os.path.join(d, "CausalNet.xlsx"), header=None)
        mode = _canon(os.path.basename(d).rsplit("_seed", 1)[0])
        out.setdefault(mode, []).append(float(x.iloc[1][list(x.iloc[0]).index("all_uf1")]))
    return out


def _prop_uf1(run_dir, suffix=""):
    runs, _ = _runs_root(run_dir)
    return {v: [m["uf1"] for m in _metrics(v + suffix, runs)] for v in MAIN
            if _metrics(v + suffix, runs)}


def plot_protocol_effect(cn_test, cn_nested, prop_test, prop_nested):
    # Both systems under both selection rules; one line per attention configuration.
    panels = [("CausalNet", _cn_uf1(cn_test), _cn_uf1(cn_nested)),
              ("Proposed model", _prop_uf1(prop_test, "_testsel"), _prop_uf1(prop_nested))]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.4), sharey=True)
    for ax, (title, before, after) in zip(axes, panels):
        for v in MAIN:
            if v not in before or v not in after:
                continue
            c = _colour(v)
            for x, vals in ((0, before[v]), (1, after[v])):
                ax.scatter(np.full(len(vals), x), vals, s=6, color=c, alpha=0.35, lw=0, zorder=2)
            ax.plot([0, 1], [np.mean(before[v]), np.mean(after[v])], color=c, lw=1.4, marker="o",
                    ms=3.5, zorder=3, label=LABELS.get(v, v))
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["test subject\npicks epoch", "nested\nLOSO"])
        ax.set_xlim(-0.35, 1.35)
        ax.set_title(title, fontsize=8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("UF1")
    fig.tight_layout()
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=1, frameon=False, fontsize=6.5)
    _save(fig, "protocol_effect")


def _paired_run_figure(modes, u0, u1, b0, b1, name, before_key, after_key,
                       ylim=(0, 0.85), fmt="{:.2f}", marks=(), xmax=None, note_x=None,
                       note_fn=None, title_fn=None, unit="subject", note_bbox=None):
    """Two runs of the same protocol, seed-paired. Left: each seed's pooled UF1 before -> after,
    joined so the pairing is visible. Right: where the retained checkpoint came from, both runs.
    Hollow = before, filled = after, in both panels, so the run is never colour alone.
      u0/u1: {variant: {seed: uf1}};  b0/b1: {variant: [retained epoch per fold]}.
    """
    note_fn = note_fn or (lambda v, after: f"median {np.median(v):.0f}")
    xmax = xmax or (max(m[0] for m in marks) * 1.2 if marks else None)
    note_x = note_x if note_x is not None else (marks[0][0] + 5 if marks else 0)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.7),
                                 gridspec_kw=dict(width_ratios=[1, 1.15]))
    allx, ally, total = [], [], 0
    for i, m in enumerate(modes):
        c = _colour(m)
        seeds = sorted(set(u0[m]) & set(u1[m]))
        y0 = np.array([u0[m][s] for s in seeds]); y1 = np.array([u1[m][s] for s in seeds])
        allx.append(y0); ally.append(y1); total += len(seeds)
        x0, x1 = i - 0.2, i + 0.2
        for a, b in zip(y0, y1):
            a1.plot([x0, x1], [a, b], color=c, lw=0.9, alpha=0.55, zorder=2)
        a1.scatter(np.full(len(y0), x0), y0, s=16, facecolor="white", edgecolor=c, lw=1.0, zorder=3)
        a1.scatter(np.full(len(y1), x1), y1, s=16, color=c, edgecolor="white", lw=0.5, zorder=3)
        for x, y, ha in ((x0, y0, "right"), (x1, y1, "left")):
            a1.plot([x - 0.07, x + 0.07], [y.mean()] * 2, color="0.15", lw=1.4, zorder=4)
            a1.text(x + (-0.14 if ha == "right" else 0.14), y.mean(), fmt.format(y.mean()),
                    ha=ha, va="center", fontsize=7, color="0.15")
    n = total // len(modes)
    a1.set_xticks(range(len(modes)))
    a1.set_xticklabels([_wrap(m, 14) for m in modes])
    a1.set_xlim(-0.8, len(modes) - 0.35)
    a1.set_ylim(*ylim)
    a1.set_ylabel(f"Pooled unweighted F1\n(one line per seed, n={n}; bar = mean)")
    a1.grid(axis="x", visible=False)
    if title_fn:
        a1.set_title(title_fn(np.concatenate(allx), np.concatenate(ally)), fontsize=8, loc="left")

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
            a2.text(note_x, y, note_fn(v, filled), va="center", fontsize=7, color="0.15",
                    zorder=5, bbox=note_bbox)
        yt.append(g); yl.append(_wrap(m, 14))
    for x, lab in marks:
        a2.axvline(x, color="0.5", ls=":", lw=0.9)
        a2.text(x - 2, len(modes) - 0.45, lab, ha="right", va="top", fontsize=7, color="0.4")
    a2.set_yticks(yt); a2.set_yticklabels(yl)
    a2.set_ylim(-0.55, len(modes) - 0.45)
    a2.set_xlim(0, xmax)
    a2.set_xlabel(f"Epoch of the retained checkpoint, per {unit}\n"
                  f"({len(b1[modes[0]])} per variant; box = IQR, whiskers = 5th-95th pct)")
    a2.grid(axis="y", visible=False)

    key = [plt.Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec="0.3", mew=1.0,
                      label=before_key),
           plt.Line2D([], [], ls="", marker="o", ms=4.5, mfc="0.3", mec="white", mew=0.5,
                      label=after_key)]
    fig.legend(handles=key, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07),
               handletextpad=0.3, columnspacing=1.5)
    fig.tight_layout()
    _save(fig, name)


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

    rise = total = 0
    print(f"\nearly-stop effect: {os.path.basename(os.path.abspath(before_dir))} -> "
          f"{os.path.basename(os.path.abspath(after_dir))}")
    for m in modes:
        seeds = sorted(set(u0[m]) & set(u1[m]))
        y0 = np.array([u0[m][s] for s in seeds]); y1 = np.array([u1[m][s] for s in seeds])
        rise += int((y1 > y0).sum()); total += len(seeds)
        print(f"  {m:16} UF1 {y0.mean():.4f}±{y0.std():.4f} -> {y1.mean():.4f}±{y1.std():.4f}"
              f"  rising {(y1 > y0).sum()}/{len(seeds)}  median retained epoch "
              f"{np.median(b0[m]):.0f} -> {np.median(b1[m]):.0f}  (n={len(seeds)} seeds, "
              f"{len(b0[m])}/{len(b1[m])} subject-runs)")

    _paired_run_figure(
        modes, u0, u1, b0, b1, "early_stop_effect",
        before_key=f"{before_label} ({os.path.basename(os.path.abspath(before_dir))})",
        after_key=f"{after_label} ({os.path.basename(os.path.abspath(after_dir))})",
        marks=[(budget, f"{budget}-epoch budget")],
        title_fn=lambda a, b: f"UF1 rises for {int((b > a).sum())} of {len(a)} seed pairs")


def _budget_frames(run_dir, run_names):
    # Pooled UF1 per seed, retained epoch per fold, and the epoch budget, for one MER run.
    root = _runs_root(run_dir)[0]
    uf1, best = {}, {}
    for r in run_names:
        seeds = _seed_dirs(r, root)
        u = {os.path.basename(sd): json.load(open(os.path.join(sd, "metrics.json")))["uf1"]
             for sd in seeds if os.path.exists(os.path.join(sd, "metrics.json"))}
        if u:
            uf1[r] = u
            best[r] = [h["best_epoch"] for h in _histories(r, root)]
    budget = max((len(h["train_loss"]) for r in uf1 for h in _histories(r, root)), default=0)
    return uf1, best, budget


def plot_budget_effect(long_dir, short_dir, run_names=None, name="budget_effect"):
    # Same protocol, same seeds, two epoch budgets. Both runs keep the best-validated
    # checkpoint, so the only way a shorter budget can hurt is by cutting a fold off before
    # its validation peak. Left: each seed's pooled UF1 at both budgets, joined so the pairing
    # is visible, on a zero-anchored axis so a null result reads as flat. Right: where the
    # retained checkpoint actually came from, which is the mechanism behind the left panel.
    run_names = run_names or MAIN
    u0, b0, budget_long = _budget_frames(long_dir, run_names)
    u1, b1, budget_short = _budget_frames(short_dir, run_names)
    modes = [r for r in run_names if r in u0 and r in u1]
    if not modes:
        print("no variant present in both run folders, skipping budget figure")
        return

    print(f"\nbudget effect: {os.path.basename(os.path.abspath(long_dir))} ({budget_long} ep) -> "
          f"{os.path.basename(os.path.abspath(short_dir))} ({budget_short} ep)")
    for m in modes:
        seeds = sorted(set(u0[m]) & set(u1[m]))
        y0 = np.array([u0[m][s] for s in seeds]); y1 = np.array([u1[m][s] for s in seeds])
        past = np.mean(np.asarray(b0[m]) >= budget_short) * 100
        print(f"  {m:16} UF1 {y0.mean():.4f}±{y0.std():.4f} -> {y1.mean():.4f}±{y1.std():.4f}"
              f"  (±1 SD over n={len(seeds)} seeds)  mean change {(y1 - y0).mean():+.4f},"
              f" largest |change| {np.abs(y1 - y0).max():.4f}, identical "
              f"{int((y1 == y0).sum())}/{len(seeds)}  median retained epoch "
              f"{np.median(b0[m]):.0f} -> {np.median(b1[m]):.0f}"
              f"  ({past:.0f}% of {len(b0[m])} folds retained past epoch {budget_short})")

    def title(a, b):
        d = b - a
        return (f"Mean change {d.mean():+.4f} UF1, largest seed shift {np.abs(d).max():.3f}"
                f"\n({int((d == 0).sum())} of {len(d)} seed pairs identical)")

    def note(v, short):
        med = f"median {np.median(v):.0f}"
        return med if short else f"{med} · {np.mean(v >= budget_short) * 100:.0f}% past {budget_short}"

    hi = max(v for m in modes for u in (u0, u1) for v in u[m].values())
    _paired_run_figure(
        modes, u0, u1, b0, b1, name,
        before_key=f"{budget_long}-epoch budget ({os.path.basename(os.path.abspath(long_dir))})",
        after_key=f"{budget_short}-epoch budget ({os.path.basename(os.path.abspath(short_dir))})",
        ylim=(0, hi * 1.25), fmt="{:.3f}", unit="fold",
        marks=[(budget_short, f"{budget_short}-epoch budget")],
        xmax=budget_long, note_x=budget_long * 0.68, note_fn=note, title_fn=title,
        note_bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0))


def plot_ablations(run_names, full="dual", full_dir=None):
    # Removing a component is an effect, not a series: one hue, sorted, against the full model.
    # full_dir: read the full-model reference from another run folder, for the case where the
    # ablations were run separately from the main variants. Nothing is copied between folders.
    full_root = _runs_root(full_dir)[0] if full_dir else None
    ref_names = [os.path.basename(d) for d in
                 glob.glob(os.path.join(full_root or RUNS, "*")) if os.path.isdir(d)]
    full = next((r for r in ref_names if _canon(r) == full), full)  # tolerate old variant names
    abl = [r for r in run_names if _canon(r) not in MAIN and _metrics(r)]
    ref_m = _metrics(full, full_root)
    if not abl or not ref_m:
        return
    ref = np.mean([m["uf1"] for m in ref_m])
    ref_n = len(ref_m)
    vals = {r: [m["uf1"] for m in _metrics(r)] for r in abl}
    order = sorted(abl, key=lambda r: np.mean(vals[r]))
    n = len(vals[order[0]])
    y = np.arange(len(order))
    if full_dir:
        print(f"ablation reference: {full} from {os.path.basename(os.path.abspath(full_dir))} "
              f"(UF1 {ref:.4f}, n={ref_n} seeds)")

    fig, ax = plt.subplots(figsize=(COL_W, 0.55 * len(order) + 1.45))
    ax.barh(y, [np.mean(vals[r]) for r in order],
            xerr=[np.std(vals[r]) for r in order], capsize=3,
            color=ABLATION_COLOR, edgecolor="white", error_kw=dict(lw=1, ecolor="0.3"))
    for i, r in enumerate(order):
        ax.scatter(vals[r], np.full(n, i), s=8, color="0.2", zorder=3, alpha=0.75)
    ax.axvline(ref, color=_colour(full), lw=1.2, ls="--", zorder=4)
    ax.text(ref, len(order) - 0.3, f" {LABELS.get(_canon(full), full)} ({ref:.3f})",
            color=_colour(full), fontsize=7, va="bottom")
    ax.set_yticks(y); ax.set_yticklabels([_wrap(r, 18) for r in order])
    hi = max([ref] + [np.mean(vals[r]) + np.std(vals[r]) for r in order] +
             [max(vals[r]) for r in order])
    ax.set_xlim(0, hi * 1.3)
    ax.set_ylim(-0.6, len(order) - 0.15)
    ax.set_xlabel("UF1")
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
    ax.set_ylabel("UF1")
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
    ax.set_ylabel("per-class F1")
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
    ax.set_xticks(x); ax.set_xticklabels([{"casme2": "CASME II"}.get(d, d.upper()) for d in datasets])
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("UF1")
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
    ax.set_ylabel("dual-path minus control (UF1)")
    ax.grid(axis="x", visible=False)
    _save(fig, "seed_deltas")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", help="Run folder, e.g. runs/mer_on_nested_loso_120ep_main_20260922. "
                                      "Defaults to the live results/ directory.")
    ap.add_argument("--runs", nargs="+", default=["shared", "dual", "shared_matched"])
    ap.add_argument("--all", action="store_true", help="Every figure this run supports.")
    ap.add_argument("--causalnet", action="store_true",
                    help="Run folder is CausalNet-style (results/<mode>_seed<N>/*_acc.txt).")
    ap.add_argument("--early-stop-baseline", metavar="RUN_DIR",
                    help="With --causalnet: an earlier CausalNet run on the same protocol but "
                         "with early stopping; adds early_stop_effect.png comparing the two.")
    ap.add_argument("--selection-baseline", metavar="RUN_DIR",
                    help="With --causalnet: the same architecture under its own protocol (epoch "
                         "chosen on the test subject); adds selection_contrast.png.")
    ap.add_argument("--protocol-effect", nargs=4,
                    metavar=("CN_TEST", "CN_NESTED", "PROP_TEST", "PROP_NESTED"),
                    help="Both systems under both selection rules; writes protocol_effect.png "
                         "into PROP_TEST/figures.")
    ap.add_argument("--ablation-reference-dir", metavar="RUN_DIR",
                    help="Read the full-model reference line for ablations.png from another run "
                         "folder, for when the ablations were run separately from the main "
                         "variants. Nothing is copied between folders.")
    ap.add_argument("--ablation-reference", default="dual", metavar="VARIANT",
                    help="Variant used as the ablation reference (default: dual).")
    ap.add_argument("--budget-baseline", metavar="RUN_DIR",
                    help="An earlier run of the same protocol with a longer epoch budget; adds "
                         "budget_effect.png comparing it seed-for-seed with --run-dir.")
    ap.add_argument("--curves", action="store_true")
    ap.add_argument("--degradation", action="store_true")
    ap.add_argument("--confusion", action="store_true")
    ap.add_argument("--breakdown", action="store_true")
    a = ap.parse_args()
    if a.protocol_effect:
        FIGDIR = os.path.join(os.path.abspath(a.protocol_effect[2]), "figures")
        plot_protocol_effect(*a.protocol_effect)
        raise SystemExit(0)
    if a.causalnet:
        if not a.run_dir:
            raise SystemExit("--causalnet needs --run-dir")
        FIGDIR = os.path.join(os.path.abspath(a.run_dir), "figures")
        plot_causalnet_subjects(a.run_dir)
        plot_causalnet_set(a.run_dir)
        if a.early_stop_baseline:
            plot_early_stop_effect(a.early_stop_baseline, a.run_dir)
        if a.selection_baseline:
            plot_selection_contrast(a.selection_baseline, a.run_dir)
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
    plot_ablations(runs, full=a.ablation_reference, full_dir=a.ablation_reference_dir)
    if a.budget_baseline:
        if not a.run_dir:
            raise SystemExit("--budget-baseline needs --run-dir (the shorter-budget run)")
        plot_budget_effect(a.budget_baseline, a.run_dir, run_names=main)
    for r in runs:
        if a.all or a.curves:
            plot_learning_curves(r)
        if a.all or a.confusion:
            plot_confusion(r)
        if a.all or a.breakdown:
            plot_emotion_breakdown(r)
    if a.all or a.degradation:
        plot_degradation(runs)
