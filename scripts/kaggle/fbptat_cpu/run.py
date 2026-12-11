"""Kaggle CPU kernel: FBPTAT classification, end to end (no GPU needed, about 30-40 minutes).

1. HDS + BEEMD preprocessing of the 3,256 images (4 CPU cores) into /tmp (NOT /kaggle/working, so the output stays small),
2. leukemia-ml fbptat: recurrent network trained by fractional BPTT vs ordinary BPTT vs a logistic baseline, session-aware 5-fold CV,
3. the small result files are written to /kaggle/working/results/fbptat (cv_summary.json/.md, per-fold predictions and training logs).

Attach: the dataset mehradaria/leukemia (images) and either a code dataset that contains this repository or enable internet (git clone)."""
import glob
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
REPO_URL = os.environ.get("FBPTAT_REPO_URL", "https://github.com/shrirudragoud/leukemia-detection-and-Segmentation")
BRANCH = os.environ.get("FBPTAT_BRANCH", "claude/sweet-hawking-lrormj")


def sh(cmd):
    print(f"\n[{(time.time() - T0) / 60:.1f} min] $ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, executable="/bin/bash", stdout=sys.stdout, stderr=sys.stdout)
    if r.returncode:
        print(f"*** FAILED (exit {r.returncode}): {cmd}", flush=True)
        raise SystemExit(r.returncode)


raw = next((p for p in glob.glob("/kaggle/input/**/Original", recursive=True) if os.path.isdir(os.path.join(p, "Benign"))), None)
if raw is None:
    raise SystemExit("images not found: attach the dataset mehradaria/leukemia (folder Original/Benign|Early|Pre|Pro)")
print("images:", raw, flush=True)

code = next((os.path.dirname(p) for p in glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)
             if os.path.exists(os.path.join(os.path.dirname(p), "src", "leukemia_ml", "fbptat.py"))), None)
repo = "/kaggle/working/repo"
if code:
    shutil.copytree(code, repo, dirs_exist_ok=True)
else:
    sh(f"git clone --depth 1 --branch {BRANCH} {REPO_URL} {repo}")      # needs internet and a public repository
os.chdir(repo)

sh("nproc && python --version && python -c \"import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())\"")
sh("pip install -q -e . scikit-learn")
sh(f"leukemia-pp run --input '{raw}' --output /tmp/full_run_all --config configs/full_all_representations.json --workers 4")
sh("python -c \"import json; s=json.load(open('/tmp/full_run_all/run_summary.json')); print(s); assert s['n_ok']==3256 and s['n_failed']==0\"")
quick = " --quick" if os.environ.get("FBPTAT_QUICK") else ""          # set FBPTAT_QUICK=1 for the short training budget
sh("leukemia-ml fbptat --run-dir /tmp/full_run_all --out /kaggle/working/results/fbptat --boot 1000" + quick)
for f in ("run_summary.json", "config.json", "manifest.csv"):
    shutil.copy2(f"/tmp/full_run_all/{f}", f"/kaggle/working/results/fbptat/pp_{f}")
sh("ls -la /kaggle/working/results/fbptat && du -sh /kaggle/working/results")
print(f"\nDONE in {(time.time() - T0) / 60:.1f} min", flush=True)
