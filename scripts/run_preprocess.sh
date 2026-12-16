#!/usr/bin/env bash
# Build the optical-flow cache from raw video (one-time; needs CASME_II/ and SAMM_Dataset/
# under MER_DATA_ROOT). Run this before scripts/run_e1a.sh.
set -e
cd "$(dirname "$0")/.."   # run from the repo root, wherever it is called from

export MER_DATA_ROOT="${MER_DATA_ROOT:-$HOME/mer_project}"
export MER_LANDMARK_MODEL="${MER_LANDMARK_MODEL:-$MER_DATA_ROOT/shape_predictor_68_face_landmarks.dat}"
PY="${PY:-python}"

$PY - <<'PYEOF'
from data import build_manifest
from preprocess import precompute_all
m, _ = build_manifest()
m = precompute_all(m)
m.to_pickle(__import__("config").CFG.cache_dir + "/manifest.pkl")
PYEOF
