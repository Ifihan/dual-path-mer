"""Report diagrams drawn from real data: a dataset sample and the architecture overview.

Only CASME II subject 17, clip EP02_11 is shown. It is the clip in Figure 2 of the CASME II
paper (Yan et al., 2014: AU 4+9 with AU 17, 245 ms, apex near 110 ms), whose participant gave
written consent to publication of her photograph. SAMM participant images are not shown: its
release agreement allows them only with MMU approval and a consent list not held here.

Usage:  python diagrams.py
Writes: docs/AAAI_Press_LaTeX_Template/images/{dataset_sample,architecture}.png
"""
import os
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

from config import CFG
from preprocess import Aligner, clip_transform, _aligned, optical_flow
from regions import AU_REGIONS

CLIP = os.path.join(CFG.casme2_frames, "sub17", "EP02_11")
ONSET, APEX, OFFSET = 161, 181, 210                      # coding sheet frames, 200 fps
MS = {k: (n - ONSET) * 5 for k, n in (("onset", ONSET), ("apex", APEX), ("offset", OFFSET))}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "docs", "AAAI_Press_LaTeX_Template", "images")

C_CON, C_REL = "#b2182b", "#2166ac"                      # contraction / relaxation
GREY_FACE, GREY_EDGE = "#f3f3f3", "#606060"
FUSE_FACE, FUSE_EDGE = "#e3efe3", "#4a8f4a"
CLS_FACE, CLS_EDGE = "#e3eaf7", "#3b6fc9"

plt.rcParams.update({"font.size": 7, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})


def load():
    # Frames exactly as the pipeline sees them: one similarity alignment, TV-L1 flow per phase.
    al = Aligner()
    fmap, M = clip_transform({"frames_dir": CLIP, "onset": ONSET, "offset": OFFSET}, al)
    raw = [cv2.cvtColor(cv2.imread(fmap[n]), cv2.COLOR_BGR2RGB) for n in (ONSET, APEX, OFFSET)]
    gray = [_aligned(fmap, al, M, n) for n in (ONSET, APEX, OFFSET)]
    fc, fr = optical_flow(gray[0], gray[1]), optical_flow(gray[1], gray[2])
    lm = al.landmarks(cv2.cvtColor(raw[0], cv2.COLOR_RGB2GRAY))
    return raw, gray, fc, fr, lm


def region_slices(size):
    return {k: (slice(int(y0 * size), int(y1 * size)), slice(int(x0 * size), int(x1 * size)))
            for k, (x0, y0, x1, y1) in AU_REGIONS.items()}


def flow_rgb(f, vmax):
    # Hue = direction, saturation = magnitude, white where nothing moves.
    mag, ang = cv2.cartToPolar(f[..., 0].astype(np.float32), f[..., 1].astype(np.float32))
    hsv = np.zeros(f.shape[:2] + (3,), np.uint8)
    hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)
    hsv[..., 1] = np.clip(mag / vmax * 255, 0, 255).astype(np.uint8)
    hsv[..., 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


# ---------------------------------------------------------------- dataset sample
def face_crop(img, lm):
    x0, y0 = lm.min(0)
    x1, y1 = lm.max(0)
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, y0 + 0.42 * h
    half = 0.72 * max(w, h)
    return img[int(cy - half):int(cy + half), int(cx - half):int(cx + half)]


def dataset_sample(raw, lm):
    crops = [face_crop(im, lm) for im in raw]
    g = [cv2.cvtColor(c, cv2.COLOR_RGB2GRAY).astype(np.float32) for c in crops[:2]]
    diff = 255 - np.clip(np.abs(g[1] - g[0]) * 4, 0, 255)

    W, s, gap = 3.3, 0.76, 0.06
    fig = plt.figure(figsize=(W, 1.30))
    x0 = (W - 4 * s - 3 * gap) / 2
    panels = [(crops[0], f"onset\n{MS['onset']} ms"), (crops[1], f"apex\n{MS['apex']} ms"),
              (crops[2], f"offset\n{MS['offset']} ms"), (diff, "apex minus\nonset")]
    for i, (im, title) in enumerate(panels):
        ax = fig.add_axes([(x0 + i * (s + gap)) / W, 0.27, s / W, s / 1.30])
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("0.6")
        ax.set_title(title, fontsize=6.5, pad=2)
    # phase brackets on one line under the frames, meeting at the apex
    cx = [(x0 + i * (s + gap) + s / 2) / W for i in range(3)]
    y, d = 0.17, 0.004
    for (a, b), c, lab in (((cx[0], cx[1] - d), C_CON, "contraction"),
                           ((cx[1] + d, cx[2]), C_REL, "relaxation")):
        fig.add_artist(Line2D([a, b], [y, y], color=c, lw=1.6, transform=fig.transFigure))
        for xx in (a, b):
            fig.add_artist(Line2D([xx, xx], [y - 0.035, y + 0.035], color=c, lw=1.6,
                                  transform=fig.transFigure))
        fig.text((a + b) / 2, y - 0.05, lab, color=c, ha="center", va="top", fontsize=6.5)
    fig.savefig(os.path.join(OUT, "dataset_sample.png"))
    plt.close(fig)


# ---------------------------------------------------------------- architecture
def box(ax, x0, y0, x1, y1, text, face, edge, fs=7, lw=1.2, weight="bold"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=face, edgecolor=edge, lw=lw, zorder=3))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs,
            fontweight=weight, zorder=4, linespacing=1.25)


def arrow(ax, a, b, color="0.2", lw=1.1):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, color=color,
                                 lw=lw, shrinkA=0, shrinkB=0, zorder=2))


def image(ax, im, x0, y0, s, cmap=None, alpha=1.0):
    ax.imshow(im, extent=(x0, x0 + s, y0, y0 + s), cmap=cmap, vmin=0, vmax=255, alpha=alpha, zorder=1)
    ax.add_patch(Rectangle((x0, y0), s, s, fill=False, ec="0.6", lw=0.6, zorder=2))


def architecture(gray, fc, fr):
    S = gray[0].shape[0]
    reg = region_slices(S)
    mag = {p: {k: float(np.linalg.norm(f[sl], axis=-1).mean()) for k, sl in reg.items()}
           for p, f in (("c", fc), ("r", fr))}
    top = max(max(v.values()) for v in mag.values())
    brow = [reg["inner_brow_L"], reg["inner_brow_R"]]
    mc = np.mean([fc[sl].reshape(-1, 2).mean(0) for sl in brow], 0)
    mr = np.mean([fr[sl].reshape(-1, 2).mean(0) for sl in brow], 0)
    ang = angle(mc, mr)
    print(f"inner-brow mean flow: contraction {mc.round(3)}, relaxation {mr.round(3)}, angle {ang:.0f} deg")
    vmax = np.percentile(np.linalg.norm(np.concatenate([fc, fr]), axis=-1), 99)

    W, H = 7.0, 4.25
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    s = 0.72
    rows = {"onset": 3.46, "apex": 2.58, "offset": 1.70}              # key-frame y0, time runs down
    yc, yr = 3.02, 2.14                                              # contraction / relaxation row y0
    # key frames, in temporal order
    for k, im in zip(rows, gray):
        image(ax, im, 0.42, rows[k], s, cmap="gray")
        ax.text(0.36, rows[k] + s / 2, f"{k}\n{MS[k]} ms", ha="right", va="center", fontsize=6.5)
    # the two phase flows, each fed by exactly its own frame pair
    image(ax, flow_rgb(fc, vmax), 1.52, yc, s)
    image(ax, flow_rgb(fr, vmax), 1.52, yr, s)
    ax.text(1.52 + s / 2, yc + s + 0.05, "contraction flow", color=C_CON, ha="center", va="bottom",
            fontsize=6.5, fontweight="bold")
    ax.text(1.52 + s / 2, yr - 0.05, "relaxation flow", color=C_REL, ha="center", va="top",
            fontsize=6.5, fontweight="bold")
    fx = 0.42 + s + 0.03
    arrow(ax, (fx, rows["onset"] + s / 2), (1.50, yc + 0.55 * s), C_CON)
    arrow(ax, (fx, rows["apex"] + s / 2), (1.50, yc + 0.20 * s), C_CON)
    arrow(ax, (fx, rows["apex"] + s / 2), (1.50, yr + 0.80 * s), C_REL)
    arrow(ax, (fx, rows["offset"] + s / 2), (1.50, yr + 0.45 * s), C_REL)
    mid_c, mid_r = yc + s / 2, yr + s / 2
    # shared encoder: one box, one set of weights, both phases
    box(ax, 2.42, yr, 3.10, yc + s, "shared\nencoder", GREY_FACE, GREY_EDGE)
    for y in (mid_c, mid_r):
        arrow(ax, (1.52 + s + 0.02, y), (2.40, y))
        arrow(ax, (3.12, y), (3.30, y))
    # AU motion positioning: the 11 fixed regions, shaded by this clip's measured motion
    for p, y0, col in (("c", yc, C_CON), ("r", yr, C_REL)):
        image(ax, gray[1], 3.32, y0, s, cmap="gray", alpha=0.45)
        for k, (x0, ry0, x1, ry1) in AU_REGIONS.items():
            a = 0.08 + 0.8 * mag[p][k] / top
            ax.add_patch(Rectangle((3.32 + x0 * s, y0 + (1 - ry1) * s), (x1 - x0) * s, (ry1 - ry0) * s,
                                   facecolor=col, alpha=a, edgecolor=col, lw=0.4, zorder=2))
    ax.text(3.32 + s / 2, yc + s + 0.05, "AU motion\npositioning", ha="center", va="bottom",
            fontsize=6.5, fontweight="bold")
    # dual-path attention: separate parameters per phase
    box(ax, 4.26, mid_c - 0.25, 5.06, mid_c + 0.25, "attention\n$\\mathcal{A}_{\\theta_c}$", "#f9e3e3", C_CON)
    box(ax, 4.26, mid_r - 0.25, 5.06, mid_r + 0.25, "attention\n$\\mathcal{A}_{\\theta_r}$", "#e1eaf5", C_REL)
    ax.text(4.66, yc + s + 0.05, "dual-path\nattention", ha="center", va="bottom", fontsize=6.5,
            fontweight="bold")
    for y in (mid_c, mid_r):
        arrow(ax, (3.32 + s + 0.02, y), (4.24, y))
        arrow(ax, (5.08, y), (5.26, y))
    box(ax, 5.28, mid_r - 0.12, 5.98, mid_c + 0.12, "cross-phase\nfusion", FUSE_FACE, FUSE_EDGE)
    box(ax, 6.18, (mid_c + mid_r) / 2 - 0.42, 6.98, (mid_c + mid_r) / 2 + 0.42,
        "classifier\n\nnegative\npositive\nsurprise", CLS_FACE, CLS_EDGE)
    arrow(ax, (6.00, (mid_c + mid_r) / 2), (6.16, (mid_c + mid_r) / 2))

    # ---- why separate attention: measured flow in the inner-brow (AU 4) regions
    ax.add_artist(Line2D([0.1, 6.9], [1.50, 1.50], color="0.8", lw=0.8))
    c0, c1, r0, r1 = int(0.28 * S), int(0.72 * S), int(0.18 * S), int(0.42 * S)
    crop = gray[1][r0:r1, c0:c1]
    sc = 1.05 / (r1 - r0)                                       # inches per pixel
    step, k = 4, 0.10                                           # arrow length: inches per pixel of flow
    yy, xx = np.mgrid[r0 + 2:r1:step, c0 + 2:c1:step]
    for X0, f, col, lab in ((0.42, fc, C_CON, "contraction (onset to apex)"),
                            (2.62, fr, C_REL, "relaxation (apex to offset)")):
        Y0, w = 0.10, (c1 - c0) * sc
        ax.imshow(crop, extent=(X0, X0 + w, Y0, Y0 + (r1 - r0) * sc), cmap="gray",
                  vmin=0, vmax=255, alpha=0.5, zorder=1)
        ax.add_patch(Rectangle((X0, Y0), w, (r1 - r0) * sc, fill=False, ec="0.6", lw=0.6))
        for reg_name in ("inner_brow_L", "inner_brow_R"):
            x0, ry0, x1, ry1 = AU_REGIONS[reg_name]
            ax.add_patch(Rectangle((X0 + (x0 * S - c0) * sc, Y0 + (r1 - ry1 * S) * sc),
                                   (x1 - x0) * S * sc, (ry1 - ry0) * S * sc, fill=False, ec="0.3",
                                   lw=0.7, ls="--", zorder=3))
        px = X0 + (xx - c0 + 0.5) * sc
        py = Y0 + (r1 - yy - 0.5) * sc
        ax.quiver(px, py, f[yy, xx, 0] * k, -f[yy, xx, 1] * k, color=col, angles="xy",
                  scale_units="xy", scale=1, width=0.0018, headwidth=3.2, headlength=2.8, headaxislength=2.5, zorder=4)
        ax.text(X0 + w / 2, Y0 + (r1 - r0) * sc + 0.05, lab, color=col, ha="center", va="bottom",
                fontsize=6.5, fontweight="bold")
    tx = 4.86
    ax.text(tx, 0.80, f"Inner brows (AU 4, dashed):\ndown, then back up.\nMean directions {ang:.0f}\u00b0 apart.",
            fontsize=7, va="center", linespacing=1.4)

    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(os.path.join(OUT, "architecture.png"))
    plt.close(fig)


if __name__ == "__main__":
    raw, gray, fc, fr, lm = load()
    dataset_sample(raw, lm)
    architecture(gray, fc, fr)
    print("saved dataset_sample.png and architecture.png to", OUT)
