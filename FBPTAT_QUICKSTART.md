# FBPTAT classifier: how to produce the real output

FBPTAT here is an Elman recurrent network that reads the cells of one image as a sequence (cells by decreasing area, 31 per-cell features from blocks 2-4: shape, texture, APC, LoG, HDS edge, pure-IMF, IMF energies) and is trained by **fractional back-propagation through time** (FBPTT).
The weight update is the first-order truncation of the Caputo derivative of order `nu`:  `w <- w - lr*g - frac_lr*g*|w|^(1-nu)/Gamma(2-nu)`, with `g` the exact BPTT gradient.
**Caution:** this update is reconstructed from a third-party summary of the FBPTT paper (Khan et al., Circuits Syst Signal Process 2018, doi 10.1007/s00034-017-0572-z); the paper's full text was not available, so it implements the same idea but is not guaranteed identical to the published algorithm.
The run compares FBPTT with ordinary BPTT (and BPTT with lr + frac_lr) and a logistic baseline on the same session-aware folds (5 contiguous folds, embargo 37). Everything runs on CPU.

Code is tested (`tests/test_fbptat.py`, 9 tests): closed-form update, equivalence with plain gradient descent at the limits, finite-difference check of the BPTT gradient, padding invariance, learning, and an end-to-end run on synthetic data. **No result on the real dataset exists until the steps below are run on the real images.**

## Option 0: this machine, one command (needs KAGGLE_USERNAME and KAGGLE_KEY as environment secrets)
```bash
bash scripts/run_fbptat_local.sh      # downloads the images, preprocesses, trains 10 epochs; about 25 min on 4 cores
```

## Option A: anywhere the images are (about 30-40 min on 4 CPU cores)
```bash
pip install -e ".[ml]"
leukemia-pp run --input <path>/Original --output data/full_run_all --config configs/full_all_representations.json --workers 4   # HDS + BEEMD on, ~15 min
leukemia-ml fbptat --run-dir data/full_run_all --out results_for_paper/fbptat                                                    # ~15 min
```
Outputs in `results_for_paper/fbptat/`: `cv_summary.json` / `cv_summary.md` (FBPTT, BPTT, logistic; pooled metrics, 95% cluster-bootstrap CIs, paired FBPTT-minus-BPTT test), `fold{k}_predictions.csv`, `fold{k}_train_log_{fbptt,bptt}.jsonl`.

## Option B: Kaggle notebook (CPU)
New notebook, add the dataset `mehradaria/leukemia`, turn Internet on, paste `scripts/kaggle/fbptat_cpu/run.py`, run. It writes only small files to `/kaggle/working/results/fbptat`.

## Short training budget
Add `--quick` (or set `FBPTAT_QUICK=1` in the Kaggle script): 15 epochs, patience 5, one fractional order (nu = 0.7). About 3 minutes of training in total; the preprocessing (about 15 minutes) is the same. Whatever budget is used must be stated next to the results.

## Hyper-parameters
`--hidden 32 --epochs 60 --lr 0.05 --frac-lr 0.05 --nus 0.9 0.7 0.5 --patience 10 --seeds 0`. Within each fold, the configuration of each family is chosen by validation macro-F1 only; test images are scored once.
