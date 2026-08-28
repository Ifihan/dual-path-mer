#!/usr/bin/env bash
# Full experiment sweep. Run on the VM after setting MER_DATA_ROOT (and MER_LANDMARK_MODEL).
# Each train.py call runs LOSO x N seeds (config.n_seeds); robustness reuses saved checkpoints.
set -e
PY="python"

# 0. Build the optical-flow cache from raw video (one-time; needs the datasets on disk).
$PY - <<'PYEOF'
from data import build_manifest
from preprocess import precompute_all
m,_ = build_manifest()
m = precompute_all(m)
m.to_pickle(__import__("config").CFG.cache_dir + "/manifest.pkl")
PYEOF

# 1. RQ1: core comparison (shared baseline, disentangled contribution, width-matched control).
$PY train.py --phase_mode shared        --positioner softmax --region_kind au --cross_phase 1
$PY train.py --phase_mode disentangled  --positioner softmax --region_kind au --cross_phase 1
$PY train.py --phase_mode shared_wide   --positioner softmax --region_kind au --cross_phase 1

# 2. External baseline: CausalNet-style network on our identical flow/folds.
$PY baseline_causalnet.py

# 3. Ablations (on the disentangled model unless noted).
$PY train.py --phase_mode disentangled  --positioner learned --region_kind au      --cross_phase 1  # learned positioner
$PY train.py --phase_mode disentangled  --positioner softmax --region_kind uniform --cross_phase 1  # uniform grid
$PY train.py --phase_mode disentangled  --positioner softmax --region_kind au      --cross_phase 0  # no cross-phase fusion

# 4. RQ2: robustness to key-frame error for the main variants (reuses seed0 checkpoints).
$PY robustness.py --run_name shared_softmax_au_xph1       --phase_mode shared
$PY robustness.py --run_name disentangled_softmax_au_xph1 --phase_mode disentangled
$PY robustness.py --run_name shared_wide_softmax_au_xph1  --phase_mode shared_wide

# 5. Aggregate tables + learning curves + confusion + emotion breakdown + degradation plot.
$PY analysis.py --curves --confusion --breakdown --degradation --runs \
  shared_softmax_au_xph1 disentangled_softmax_au_xph1 shared_wide_softmax_au_xph1 \
  causalnet_baseline \
  disentangled_learned_au_xph1 disentangled_softmax_uniform_xph1 disentangled_softmax_au_xph0
