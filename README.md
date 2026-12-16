# Phase-Disentangled Attention for Micro-Expression Recognition

Controlled study of **shared vs dual-path (phase-separate) attention**, anchored to 11 fixed FACS
AU regions, for micro-expression recognition on CASME II + SAMM (3-class MEGC composite, 52
subjects, nested leave-one-subject-out). RQ1 asks about recognition accuracy, RQ2 about robustness
to key-frame error.

## Layout
```
config.py        paths, label maps, hyperparameters (data root from MER_DATA_ROOT)
data.py          coding-sheet parsing, 3-class mapping, apex repair, LOSO + nested validation split
preprocess.py    dlib alignment -> TV-L1 flow + optical strain -> (2,3,28,28) cache
regions.py       11 fixed FACS AU regions (+ 3x3 uniform-grid ablation)
model.py         encoder + AU positioning + phase attention + cross-phase fusion + head
train.py         LOSO x seeds, weighted CE, best-epoch selection, checkpoints
evaluate.py      pooled ACC/WAR/UAR/WF1/UF1 + confusion + per-class
robustness.py    RQ2: clamped-Gaussian key-frame perturbation of saved checkpoints
analysis.py      summary tables and figures for a run folder
diagrams.py      report diagrams (dataset sample, architecture overview)
scripts/         experiment scripts: run_preprocess.sh, run_e1a.sh, run_e1b.sh, run_e5.sh, run_e6.sh
CausalNet/       retrofitted CausalNet repo (nested LOSO); gitignored, not part of this repo
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export MER_DATA_ROOT=/path/to/data      # holds CASME_II/ and SAMM_Dataset/
export MER_LANDMARK_MODEL=/path/to/shape_predictor_68_face_landmarks.dat
```
The scripts default `MER_DATA_ROOT` to `$HOME/mer_project` and `MER_LANDMARK_MODEL` to
`$MER_DATA_ROOT/shape_predictor_68_face_landmarks.dat`. Set `PY` to choose the interpreter.

## Run
Run on one GPU, in this order (each script moves to the repo root itself):
```bash
bash scripts/run_preprocess.sh   # one-time: build the optical-flow cache in cache/
bash scripts/run_e1a.sh          # E1a: shared, dual, shared_matched
bash scripts/run_e1b.sh          # E1b ablations: dual_learnedpool, dual_uniformgrid, dual_nofusion
bash scripts/run_e5.sh           # E5: same three variants, epoch selected on the test subject
bash scripts/run_e6.sh           # E6 (RQ2): key-frame noise on the E1a checkpoints; run after scripts/run_e1a.sh
```
The training scripts default to 120 epochs, 5 seeds and no early stopping; override with
`EPOCHS=... SEEDS=...`. `scripts/run_e6.sh` takes `SEEDS` and `DRAWS` (default 3 noise draws,
sigma 0/10/20/30 frames).

Single runs go through `train.py`:
```bash
python train.py --phase_mode dual --positioner softmax --region_kind au --cross_phase 1 \
    --seeds 5 --no_early_stop --max_epochs 120
```
- `--phase_mode` `shared | dual | shared_matched`; `--positioner` `softmax | learned`;
  `--region_kind` `au | uniform`; `--cross_phase` `1 | 0`.
- `--select_on val` (default) picks the epoch on held-out validation subjects; `--select_on test`
  reproduces CausalNet's rule (no validation set, epoch chosen on the test subject) and writes to
  `<variant>_testsel/`.
- Without the flags, `train.py` falls back to `config.py` (`max_epochs` 800, early stopping on,
  patience 50, 5 seeds); the scripts always pass `--no_early_stop --max_epochs 120`.

Outputs go to `results/runs/<variant>/seed<N>/` (`metrics.json`, `history.json`, `preds.csv`,
`train.log`), `results/logs/` and `checkpoints/<variant>/seed<N>/`. The variant name is the
phase mode plus any of `learnedpool`, `uniformgrid`, `nofusion` (e.g. `dual_nofusion`).
Robustness curves go to `results/runs/<variant>/robustness_seed<N>.json`.

## Analysis
`analysis.py` writes figures into `<run-dir>/figures/`. Examples:
```bash
python analysis.py --run-dir <main-run> --all
python analysis.py --run-dir <main-run> --degradation
python analysis.py --run-dir <ablation-run> --runs dual_nofusion dual_learnedpool dual_uniformgrid \
    --ablation-reference-dir <main-run>
python analysis.py --causalnet --run-dir <causalnet-nested-run> --selection-baseline <causalnet-original-run>
python analysis.py --protocol-effect <CN_TEST> <CN_NESTED> <PROP_TEST> <PROP_NESTED>
```
CausalNet runs are aggregated with
`python CausalNet/aggregate_results.py --results_dir <run>/results`.
`python diagrams.py` redraws the dataset-sample and architecture figures.

## Protocol notes
- **Nested LOSO** over pooled CASME II + SAMM (52 subject folds); a 4-subject inner hold-out
  picks the best epoch on validation UF1, so the test subject never chooses the checkpoint.
- **Apex repair:** clips with a missing or invalid apex are repaired (onset/offset clamped to
  on-disk frames, apex re-estimated from the aligned crop) and used at test time only.
- **Normalisation** statistics are computed per fold from training subjects only.

## Adding a dataset
Add a loader in `data.py` mirroring `_load_casme2` / `_load_samm`, with its emotion map in
`config.py`.
