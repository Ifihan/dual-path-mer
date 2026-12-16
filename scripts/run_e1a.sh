#!/usr/bin/env bash
# E1a: the three main attention variants (shared / dual-path / capacity-matched).
# Usage:  bash scripts/run_e1a.sh              (120 epochs, 5 seeds)
#         EPOCHS=200 bash scripts/run_e1a.sh   (override)
set -e
cd "$(dirname "$0")/.."   # run from the repo root, wherever it is called from

export MER_DATA_ROOT="${MER_DATA_ROOT:-$HOME/mer_project}"
export MER_LANDMARK_MODEL="${MER_LANDMARK_MODEL:-$MER_DATA_ROOT/shape_predictor_68_face_landmarks.dat}"
PY="${PY:-python}"
EPOCHS="${EPOCHS:-120}"
SEEDS="${SEEDS:-5}"

echo "E1a: 3 variants x $SEEDS seeds, $EPOCHS epochs, no early stopping"

for m in shared dual shared_matched; do
  echo "=== $m ==="
  $PY train.py --phase_mode "$m" --positioner softmax --region_kind au --cross_phase 1 \
      --seeds "$SEEDS" --no_early_stop --max_epochs "$EPOCHS"
done

echo "Done. Results in results/runs/{shared,dual,shared_matched}/"
