"""Dataset loading, annotation parsing, 3-class mapping, frame validation, and LOSO splits."""
import os
import re
import glob
import zlib
import numpy as np
import pandas as pd

from config import CFG, CASME2_EMOTION_MAP, SAMM_EMOTION_MAP, CLASS_TO_IDX


def frame_map(frames_dir):
    # Map integer frame index -> file path; handles CASME 'img46.jpg' and SAMM variable padding.
    out = {}
    for p in glob.glob(os.path.join(frames_dir, "*.jpg")):
        name = os.path.basename(p)
        if name.startswith("."):  # skip macOS AppleDouble files
            continue
        m = re.search(r"(\d+)\.jpg$", name)
        if m:
            out[int(m.group(1))] = p
    return out


def _load_casme2(cfg):
    df = pd.read_excel(cfg.casme2_coding)
    rows = []
    for _, r in df.iterrows():
        emo = str(r["Estimated Emotion"]).strip().lower()
        if emo not in CASME2_EMOTION_MAP:
            continue
        subj = int(r["Subject"])
        fname = str(r["Filename"]).strip()
        frames_dir = os.path.join(cfg.casme2_frames, f"sub{subj:02d}", fname)
        rows.append(dict(
            dataset="casme2", subject=f"casme2_sub{subj:02d}", filename=fname,
            frames_dir=frames_dir,
            onset=r["OnsetFrame"], apex=r["ApexFrame"], offset=r["OffsetFrame"],
            emotion=emo, cls=CASME2_EMOTION_MAP[emo],
        ))
    return pd.DataFrame(rows)


def _load_samm(cfg):
    raw = pd.read_excel(cfg.samm_coding, header=None)
    hdr = next(i for i in range(len(raw))
               if any("onset" in str(x).lower() for x in raw.iloc[i]))
    df = pd.read_excel(cfg.samm_coding, header=hdr)
    rows = []
    for _, r in df.iterrows():
        emo = str(r["Estimated Emotion"]).strip().lower()
        if emo not in SAMM_EMOTION_MAP:
            continue
        subj = int(r["Subject"])
        fname = str(r["Filename"]).strip()
        frames_dir = os.path.join(cfg.samm_frames, f"{subj:03d}", fname)
        rows.append(dict(
            dataset="samm", subject=f"samm_{subj:03d}", filename=fname,
            frames_dir=frames_dir,
            onset=r["Onset Frame"], apex=r["Apex Frame"], offset=r["Offset Frame"],
            emotion=emo, cls=SAMM_EMOTION_MAP[emo],
        ))
    return pd.DataFrame(rows)


def _validate(df):
    # Clamp onset/offset to frames on disk, flag apex repair, drop unusable clips.
    keep, dropped = [], []
    for _, r in df.iterrows():
        nums = sorted(frame_map(r["frames_dir"]))
        if len(nums) < 2:
            dropped.append((r["subject"], r["filename"], "no_frames"))
            continue
        lo, hi = nums[0], nums[-1]
        onset = int(np.clip(_to_int(r["onset"], lo), lo, hi))
        offset = int(np.clip(_to_int(r["offset"], hi), lo, hi))
        if onset >= offset:
            dropped.append((r["subject"], r["filename"], "onset>=offset"))
            continue
        apex_raw = _to_int(r["apex"], None)
        repaired = apex_raw is None or not (onset < apex_raw < offset)
        apex = np.nan if repaired else int(apex_raw)  # real apex filled later by preprocess
        rec = r.to_dict()
        rec.update(onset=onset, apex=apex, offset=offset,
                   repaired=bool(repaired), label=CLASS_TO_IDX[r["cls"]])
        keep.append(rec)
    return pd.DataFrame(keep), dropped


def _to_int(v, default):
    try:
        return int(float(v))
    except (ValueError, TypeError):
        return default


def build_manifest(cfg=CFG, verbose=True):
    # Unified, validated manifest across CASME II + SAMM.
    df = pd.concat([_load_casme2(cfg), _load_samm(cfg)], ignore_index=True)
    manifest, dropped = _validate(df)
    if verbose:
        _summary(manifest, dropped)
    return manifest, dropped


def loso_folds(manifest):
    # One fold per subject: that subject is test, the rest are train.
    subjects = sorted(manifest["subject"].unique())
    for test_subj in subjects:
        test_idx = manifest.index[manifest["subject"] == test_subj].tolist()
        train_idx = manifest.index[manifest["subject"] != test_subj].tolist()
        yield test_subj, train_idx, test_idx


def nested_val_split(manifest, train_idx, n_val_subjects, seed, fold_key=""):
    # Hold out whole subjects for validation; redraw until all classes and both datasets appear.
    rng = np.random.default_rng(zlib.crc32(f"{seed}:{fold_key}".encode()))
    pool = manifest.loc[train_idx]
    train_subjects = sorted(pool["subject"].unique())
    size = min(n_val_subjects, len(train_subjects) - 1)
    n_cls, n_ds = len(CLASS_TO_IDX), pool["dataset"].nunique()

    val_subjects = None
    for _ in range(200):
        cand = set(rng.choice(train_subjects, size=size, replace=False))
        if val_subjects is None:
            val_subjects = cand
        sel = pool[pool["subject"].isin(cand)]
        if sel["label"].nunique() == n_cls and sel["dataset"].nunique() == n_ds:
            val_subjects = cand
            break

    val = [i for i in train_idx if manifest.loc[i, "subject"] in val_subjects]
    tr = [i for i in train_idx if manifest.loc[i, "subject"] not in val_subjects]
    return tr, val


def _summary(manifest, dropped):
    print(f"clips kept: {len(manifest)} | dropped: {len(dropped)}")
    for ds in ["casme2", "samm"]:
        sub = manifest[manifest["dataset"] == ds]
        counts = sub["cls"].value_counts().to_dict()
        print(f"  {ds}: {len(sub)} clips, {sub['subject'].nunique()} subjects, "
              f"classes={counts}, repaired={int(sub['repaired'].sum())}")
    print(f"  combined classes: {manifest['cls'].value_counts().to_dict()}")
    print(f"  LOSO folds: {manifest['subject'].nunique()}")
    if dropped:
        print("  dropped clips:", dropped)


if __name__ == "__main__":
    m, _ = build_manifest()
