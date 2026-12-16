#!/usr/bin/env bash
# E5: the proposed model under CausalNet's protocol (the reverse of E4).
# No validation set; each fold keeps the epoch with the best TEST-subject accuracy and
# halts once it reaches 1.0, exactly as CausalNet's released code does.
# Writes to results/runs/<variant>_testsel/ and checkpoints/<variant>_testsel/, so the
# nested-LOSO checkpoints that E6 reads are never touched.
# Usage:  bash scripts/run_e5.sh              (120 epochs, 5 seeds)
#         SEEDS=1 bash scripts/run_e5.sh      (smoke test)
set -e
cd "$(dirname "$0")/.."   # run from the repo root, wherever it is called from

export MER_DATA_ROOT="${MER_DATA_ROOT:-$HOME/mer_project}"
export MER_LANDMARK_MODEL="${MER_LANDMARK_MODEL:-$MER_DATA_ROOT/shape_predictor_68_face_landmarks.dat}"
PY="${PY:-python}"
EPOCHS="${EPOCHS:-120}"
SEEDS="${SEEDS:-5}"

echo "E5: 3 variants x $SEEDS seeds, $EPOCHS epochs, epoch selected on the test subject"

for m in shared dual shared_matched; do
  echo "=== ${m}_testsel ==="
  $PY train.py --phase_mode "$m" --positioner softmax --region_kind au --cross_phase 1 \
      --seeds "$SEEDS" --no_early_stop --max_epochs "$EPOCHS" --select_on test
done

echo "Done. Results in results/runs/{shared,dual,shared_matched}_testsel/"
