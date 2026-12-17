# Key-Frame and Motion Location Based Micro-Expression Recognition: Dual-Path Attention for Robustness to Key-Frame Errors

Does giving the two phases of a micro-expression (onset to apex, apex to offset) their own
attention improve recognition? Shared vs dual-path attention over 11 FACS AU regions, on
CASME II + SAMM (3 classes, 52 subjects, nested leave-one-subject-out).

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export MER_DATA_ROOT=/path/to/data   # holds CASME_II/ and SAMM_Dataset/ (default: ~/mer_project)
```

## Run
```bash
bash scripts/run_preprocess.sh   # once: build the optical-flow cache
bash scripts/run_e1a.sh          # main comparison: shared, dual, shared_matched
bash scripts/run_e1b.sh          # ablations
bash scripts/run_e5.sh           # same model, epoch picked on the test subject
bash scripts/run_e6.sh           # robustness to key-frame noise (after run_e1a)
```
Defaults: 120 epochs, 5 seeds. Results go to `results/runs/<variant>/seed<N>/`.

## Figures
```bash
python analysis.py --run-dir <run folder> --all
```
See `python analysis.py --help` for the other figures.

## Code
```
config.py, data.py, preprocess.py   settings, data loading, optical-flow cache
regions.py, model.py                AU regions and the model
train.py, evaluate.py               training and metrics
robustness.py                       key-frame noise test
analysis.py, diagrams.py            figures
```
