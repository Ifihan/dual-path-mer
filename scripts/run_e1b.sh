#!/usr/bin/env bash
# E1b: the three ablations of the dual-path model.
#   dual_learnedpool  - learned positioner instead of the parameter-free softmax
#   dual_uniformgrid  - uniform grid instead of the AU regions
#   dual_nofusion     - cross-phase fusion switched off
# Must use the same epoch budget as E1a, or Table 3 is not comparable with Table 2.
# Usage:  bash scripts/run_e1b.sh              (120 epochs, 5 seeds)
#         EPOCHS=200 bash scripts/run_e1b.sh   (override)
set -e
cd "$(dirname "$0")/.."   # run from the repo root, wherever it is called from

export MER_DATA_ROOT="${MER_DATA_ROOT:-$HOME/mer_project}"
export MER_LANDMARK_MODEL="${MER_LANDMARK_MODEL:-$MER_DATA_ROOT/shape_predictor_68_face_landmarks.dat}"
PY="${PY:-python}"
EPOCHS="${EPOCHS:-120}"
SEEDS="${SEEDS:-5}"

echo "E1b: 3 ablations x $SEEDS seeds, $EPOCHS epochs, no early stopping"

echo "=== dual_learnedpool ==="
$PY train.py --phase_mode dual --positioner learned --region_kind au --cross_phase 1 \
    --seeds "$SEEDS" --no_early_stop --max_epochs "$EPOCHS"

echo "=== dual_uniformgrid ==="
$PY train.py --phase_mode dual --positioner softmax --region_kind uniform --cross_phase 1 \
    --seeds "$SEEDS" --no_early_stop --max_epochs "$EPOCHS"

echo "=== dual_nofusion ==="
$PY train.py --phase_mode dual --positioner softmax --region_kind au --cross_phase 0 \
    --seeds "$SEEDS" --no_early_stop --max_epochs "$EPOCHS"

echo "Done. Results in results/runs/dual_{learnedpool,uniformgrid,nofusion}/"
