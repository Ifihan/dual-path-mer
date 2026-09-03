#!/usr/bin/env bash
# Full experiment sweep. Run on the VM after setting MER_DATA_ROOT (and MER_LANDMARK_MODEL).
# Each train.py call runs LOSO x N seeds (config.n_seeds); robustness reuses saved checkpoints.
set -e

export MER_DATA_ROOT="${MER_DATA_ROOT:-/home/victoriaolusheye/mer_project}"
export MER_LANDMARK_MODEL="${MER_LANDMARK_MODEL:-$MER_DATA_ROOT/shape_predictor_68_face_landmarks.dat}"
PY="python"

# 0. Build the optical-flow cache from raw video (one-time; needs the datasets on disk).
$PY - <<'PYEOF'
from data import build_manifest
from preprocess import precompute_all
m,_ = build_manifest()
m = precompute_all(m)
m.to_pickle(__import__("config").CFG.cache_dir + "/manifest.pkl")
PYEOF

# 1. RQ1: core comparison (shared baseline, dual-path contribution, capacity-matched control).
$PY train.py --phase_mode shared         --positioner softmax --region_kind au --cross_phase 1
$PY train.py --phase_mode dual           --positioner softmax --region_kind au --cross_phase 1
$PY train.py --phase_mode shared_matched --positioner softmax --region_kind au --cross_phase 1

# 2. Ablations (on the dual model unless noted).
$PY train.py --phase_mode dual --positioner learned --region_kind au      --cross_phase 1  # learned positioner
$PY train.py --phase_mode dual --positioner softmax --region_kind uniform --cross_phase 1  # uniform grid
$PY train.py --phase_mode dual --positioner softmax --region_kind au      --cross_phase 0  # no cross-phase fusion

# 3. RQ2: robustness to key-frame error for the main variants (reuses seed0 checkpoints).
$PY robustness.py --run_name shared         --phase_mode shared
$PY robustness.py --run_name dual           --phase_mode dual
$PY robustness.py --run_name shared_matched --phase_mode shared_matched

# 4. Aggregate tables + SUMMARY.md + learning curves + confusion + emotion breakdown + degradation plot.
$PY analysis.py --curves --confusion --breakdown --degradation --runs \
  shared dual shared_matched \
  dual_learnedpool dual_uniformgrid dual_nofusion
