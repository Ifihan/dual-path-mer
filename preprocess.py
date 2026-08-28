"""Face detection, alignment, two-phase optical flow (+ optical strain), and disk caching."""
import os
import cv2
import numpy as np
import dlib

from config import CFG
from data import frame_map

# Canonical eye targets in the aligned frame (fractions of align_size).
_LEFT_EYE = (0.35, 0.38)
_RIGHT_EYE = (0.65, 0.38)


class Aligner:
    """dlib detector + 68-landmark predictor with similarity alignment to canonical eyes."""

    def __init__(self, cfg=CFG):
        self.cfg = cfg
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(cfg.landmark_model)

    def landmarks(self, gray):
        # Return 68x2 landmarks for the largest face, or None (retry with upsampling).
        for up in (0, 1):
            faces = self.detector(gray, up)
            if faces:
                f = max(faces, key=lambda r: r.width() * r.height())
                shape = self.predictor(gray, f)
                return np.array([[p.x, p.y] for p in shape.parts()], dtype=np.float32)
        return None

    def transform(self, lm):
        # Similarity transform mapping eye centers to the canonical template.
        left = lm[36:42].mean(0)
        right = lm[42:48].mean(0)
        s = self.cfg.align_size
        dst = np.array([[_LEFT_EYE[0] * s, _LEFT_EYE[1] * s],
                        [_RIGHT_EYE[0] * s, _RIGHT_EYE[1] * s]], dtype=np.float32)
        M, _ = cv2.estimateAffinePartial2D(np.array([left, right], dtype=np.float32), dst)
        return M

    def warp(self, gray, M):
        return cv2.warpAffine(gray, M, (self.cfg.align_size, self.cfg.align_size))


def _tvl1():
    # TV-L1 constructor across OpenCV builds; None if unavailable (e.g. no contrib module).
    of = getattr(cv2, "optflow", None)
    for owner, name in ((of, "DualTVL1OpticalFlow_create"), (of, "createOptFlow_DualTVL1"),
                        (cv2, "DualTVL1OpticalFlow_create")):
        if owner is not None and hasattr(owner, name):
            return getattr(owner, name)()
    return None


def optical_flow(prev, nxt):
    # TV-L1 flow with Farneback fallback; returns HxWx2 (u, v).
    tv = _tvl1()
    if tv is not None:
        try:
            return tv.calc(prev, nxt, None)
        except cv2.error:
            pass
    return cv2.calcOpticalFlowFarneback(prev, nxt, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def optical_strain(flow):
    # Optical strain magnitude from flow gradients.
    u, v = flow[..., 0], flow[..., 1]
    uy, ux = np.gradient(u)
    vy, vx = np.gradient(v)
    exy = 0.5 * (uy + vx)
    return np.sqrt(ux ** 2 + vy ** 2 + 2 * exy ** 2).astype(np.float32)


def _phase_feature(prev, nxt, size):
    # Stack [u, v, strain], resize to network resolution -> (3, size, size).
    flow = optical_flow(prev, nxt)
    strain = optical_strain(flow)
    feat = np.dstack([flow[..., 0], flow[..., 1], strain])
    feat = cv2.resize(feat, (size, size), interpolation=cv2.INTER_LINEAR)
    return feat.transpose(2, 0, 1).astype(np.float32)


def _load_gray(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE) if path else None


def clip_transform(row, aligner):
    # Frame map + one similarity transform estimated from a landmarked key frame.
    fmap = frame_map(row["frames_dir"])
    onset, offset = int(row["onset"]), int(row["offset"])
    for n in (onset, offset, (onset + offset) // 2):
        g = _load_gray(fmap.get(n))
        if g is None:
            continue
        lm = aligner.landmarks(g)
        if lm is not None:
            return fmap, aligner.transform(lm)
    return fmap, None


def _aligned(fmap, aligner, M, n):
    g = _load_gray(fmap.get(n))
    return aligner.warp(g, M) if g is not None else None


def feature_from_indices(fmap, aligner, M, onset, apex, offset, size):
    # Two-phase feature (2,3,size,size) from explicit key-frame indices.
    o, a, f = (_aligned(fmap, aligner, M, onset), _aligned(fmap, aligner, M, apex),
               _aligned(fmap, aligner, M, offset))
    if o is None or a is None or f is None:
        return None
    xc = _phase_feature(o, a, size)   # contraction: onset -> apex
    xr = _phase_feature(a, f, size)   # relaxation: apex -> offset
    return np.stack([xc, xr]).astype(np.float32)


def process_clip(row, aligner):
    # Return (feature (2,3,size,size), resolved apex, ok flag). Aligns via onset landmarks.
    fmap, M = clip_transform(row, aligner)
    if M is None:
        return None, None, False
    onset, offset = int(row["onset"]), int(row["offset"])
    onset_img = _aligned(fmap, aligner, M, onset)
    if onset_img is None:
        return None, None, False
    apex = row["apex"]
    if row["repaired"] or not np.isfinite(apex):
        apex = _repair_apex(fmap, aligner, M, onset, offset, onset_img)
    apex = int(apex)
    feat = feature_from_indices(fmap, aligner, M, onset, apex, offset, aligner.cfg.flow_size)
    return (feat, apex, True) if feat is not None else (None, None, False)


def _repair_apex(fmap, aligner, M, onset, offset, onset_img):
    # Apex = frame of peak intensity-difference from onset, computed on aligned crops.
    best_n, best_d = onset + 1, -1.0
    for n in range(onset + 1, offset):
        g = _load_gray(fmap.get(n))
        if g is None:
            continue
        d = float(np.abs(aligner.warp(g, M).astype(np.float32) - onset_img).mean())
        if d > best_d:
            best_d, best_n = d, n
    return best_n


def precompute_all(manifest, cfg=CFG, verbose=True):
    # Cache per-clip features; return updated manifest with resolved apex + processing status.
    aligner = Aligner(cfg)
    os.makedirs(cfg.cache_dir, exist_ok=True)
    apex_out, ok_out, failed = [], [], []
    for i, row in manifest.iterrows():
        feat, apex, ok = process_clip(row, aligner)
        if ok:
            out = os.path.join(cfg.cache_dir, f"{row['subject']}__{row['filename']}.npy")
            np.save(out, feat)
        else:
            failed.append((row["subject"], row["filename"]))
        apex_out.append(apex if ok else np.nan)
        ok_out.append(ok)
    manifest = manifest.copy()
    manifest["apex"] = apex_out
    manifest["cached"] = ok_out
    if verbose:
        print(f"cached: {int(np.sum(ok_out))}/{len(manifest)} | face-fail: {failed}")
    return manifest


if __name__ == "__main__":
    from data import build_manifest
    m, _ = build_manifest(verbose=False)
    # Smoke test: one CASME II, one SAMM, and one repaired clip.
    aligner = Aligner()
    sample = [m[m.dataset == "casme2"].iloc[0],
              m[m.dataset == "samm"].iloc[0],
              m[m.repaired].iloc[0]]
    for row in sample:
        feat, apex, ok = process_clip(row, aligner)
        tag = "repaired" if row["repaired"] else "clean"
        print(f"{row['subject']} {row['filename']} [{tag}] ok={ok} "
              f"apex={apex} shape={None if feat is None else feat.shape} "
              f"range=[{feat.min():.2f},{feat.max():.2f}]" if ok else
              f"{row['subject']} {row['filename']} FAILED")
