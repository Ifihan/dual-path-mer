#!/usr/bin/env bash
# Observation run: train the 3 core variants WITHOUT early stopping so the curves extend
# past the plateau. 1 seed, 300 epochs (enough to see beyond the ~28-epoch plateau).
set -e

export MER_DATA_ROOT="${MER_DATA_ROOT:-/home/victoriaolusheye/mer_project}"
export MER_LANDMARK_MODEL="${MER_LANDMARK_MODEL:-$MER_DATA_ROOT/shape_predictor_68_face_landmarks.dat}"
PY="python"
EPOCHS=300

$PY train.py --phase_mode dual           --seeds 1 --no_early_stop --max_epochs $EPOCHS
$PY train.py --phase_mode shared         --seeds 1 --no_early_stop --max_epochs $EPOCHS
$PY train.py --phase_mode shared_matched --seeds 1 --no_early_stop --max_epochs $EPOCHS

$PY analysis.py --curves --runs dual shared shared_matched