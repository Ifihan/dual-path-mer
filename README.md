# Phase-Disentangled Attention for Micro-Expression Recognition

Controlled study of **shared vs. phase-disentangled attention**, anchored to AU regions, for
micro-expression recognition on CASME II + SAMM (3-class MEGC composite, LOSO). Built on the
CausalNet/HTNet lineage. Answers RQ1 (accuracy) and RQ2 (robustness to key-frame error).

## Layout
```
config.py               paths, label maps, hyperparameters (env-overridable)
data.py                 coding-sheet parsing, 3-class mapping, apex repair, LOSO + nested-val
preprocess.py           dlib align -> TV-L1 flow + optical strain -> (2,3,28,28) cache
regions.py              11 fixed FACS AU regions (+ uniform-grid ablation)
model.py                encoder + AU positioning + phase attention + cross-phase fusion + head
train.py                LOSO x seeds, weighted CE, robust early stopping, checkpoints
evaluate.py             pooled ACC/WAR/UAR/WF1/UF1 + confusion + per-class (matches CausalNet)
robustness.py           RQ2: clamped-Gaussian key-frame perturbation, degradation curves
baseline_causalnet.py   CausalNet-style network on our identical flow/folds
analysis.py             aggregate tables, learning curves, degradation plot
run_all.sh              full experiment sweep
```

## Setup (VM)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export MER_DATA_ROOT=/path/to/mer-project          # holds CASME_II/ and SAMM_Dataset/
export MER_LANDMARK_MODEL=/path/to/shape_predictor_68_face_landmarks.dat
```

## Run
```bash
bash run_all.sh          # cache -> train (RQ1 + ablations) -> baseline -> robustness -> analysis
```
Or individually, e.g. the core comparison and its robustness:
```bash
python train.py --phase_mode disentangled --seeds 3 --max_epochs 800
python robustness.py --run_name disentangled_softmax_au_xph1 --phase_mode disentangled
python analysis.py --runs shared_softmax_au_xph1 disentangled_softmax_au_xph1 --curves --degradation
```

## Protocol notes
- **LOSO** over pooled CASME II + SAMM (52 subject folds); **nested subject-independent
  validation** picks the best epoch (val UF1) — no test-fold peeking.
- **Apex repair**: clips with missing/invalid onset/apex/offset are repaired (clamped to
  on-disk frames; apex re-estimated by peak intensity-difference on the aligned crop) and
  used at **test time only** (excluded from train + val).
- **Normalization** stats are computed per fold from **training subjects only**.
- **Seeds**: default 3 (config `n_seeds`); set 5 to match CausalNet's reported STD.
- Reproducing CausalNet's *published* numbers is a separate step: run the actual repo
  (`code/CausalNet`) on its own precomputed flow; treat as context, not the head-to-head.

## Extending to SMIC / MMEW
Add a loader in `data.py` mirroring `_load_casme2` / `_load_samm` and its emotion map in
`config.py`; the rest of the pipeline (LOSO, model, robustness) is dataset-agnostic.
