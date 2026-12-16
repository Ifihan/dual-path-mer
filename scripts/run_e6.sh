#!/usr/bin/env bash
# E6: RQ2 key-frame robustness. Evaluation only - no training.
# Reloads the per-fold checkpoints written by E1a, recomputes the phase optical
# flows at perturbed onset/apex/offset indices, and reports the UF1/UAR
# degradation curve over sigma = 0, 10, 20, 30 frames.
#
# Requires checkpoints/{shared,dual,shared_matched}/seed{0..4}/*.pt from scripts/run_e1a.sh.
#
# Usage:  bash scripts/run_e6.sh              (3 variants x 5 seeds, 3 noise draws)
#         SEEDS=1 bash scripts/run_e6.sh      (smoke test on seed 0 only)
#         DRAWS=5 bash scripts/run_e6.sh      (more noise draws)
set -e
cd "$(dirname "$0")/.."   # run from the repo root, wherever it is called from

export MER_DATA_ROOT="${MER_DATA_ROOT:-$HOME/mer_project}"
export MER_LANDMARK_MODEL="${MER_LANDMARK_MODEL:-$MER_DATA_ROOT/shape_predictor_68_face_landmarks.dat}"
PY="${PY:-python}"
SEEDS="${SEEDS:-5}"
DRAWS="${DRAWS:-3}"

for m in shared dual shared_matched; do
  for s in $(seq 0 $((SEEDS - 1))); do
    if [ ! -d "checkpoints/$m/seed$s" ]; then
      echo "MISSING: checkpoints/$m/seed$s - run scripts/run_e1a.sh first" >&2
      exit 1
    fi
  done
done

echo "E6: 3 variants x $SEEDS seeds x $DRAWS draws, sigma in {0,10,20,30}"

for m in shared dual shared_matched; do
  for s in $(seq 0 $((SEEDS - 1))); do
    echo "=== $m seed$s ==="
    $PY robustness.py --run_name "$m" --phase_mode "$m" --positioner softmax \
        --region_kind au --cross_phase 1 --seed "$s" --draws "$DRAWS"
  done
done

echo "Done. Curves in results/runs/{shared,dual,shared_matched}/robustness_seed*.json"
