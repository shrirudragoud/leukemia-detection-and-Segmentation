"""Result files used by the thesis. Every value read through these wrappers is logged (chapter, file, path), which
produces thesis/RESULTS_TRACE.md. Only files tracked in the repository are used: docs/results, results_for_paper,
configs and the tracked per-fold prediction files in docs/results/cv_run."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import core

ROOT = Path(__file__).resolve().parents[1]
USED: set[tuple[str, str, str]] = set()          # (chapter context, file, path)


class TD(dict):
    def __init__(self, data, fname, path=""):
        super().__init__(data)
        self._f, self._p = fname, path

    def _wrap(self, v, k):
        p = f"{self._p}/{k}"
        if isinstance(v, dict):
            return TD(v, self._f, p)
        if isinstance(v, list):
            return TL(v, self._f, p)
        USED.add((core.CTX, self._f, p))
        return v

    def __getitem__(self, k): return self._wrap(super().__getitem__(k), k)
    def get(self, k, default=None): return self._wrap(super().get(k, default), k) if k in self else default
    def items(self): return [(k, self[k]) for k in self.keys()]
    def values(self): return [self[k] for k in self.keys()]


class TL(list):
    def __init__(self, data, fname, path=""):
        super().__init__(data)
        self._f, self._p = fname, path

    def _wrap(self, v, i):
        p = f"{self._p}/{i}"
        if isinstance(v, dict):
            return TD(v, self._f, p)
        if isinstance(v, list):
            return TL(v, self._f, p)
        USED.add((core.CTX, self._f, p))
        return v

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        return self._wrap(super().__getitem__(i), i)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


def load(rel: str):
    d = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    return TD(d, rel) if isinstance(d, dict) else TL(d, rel)


R = "docs/results/"
CV = load(R + "cv_dinobloom_s_frozen_mil.json")
FB = load("results_for_paper/fbptat/cv_summary.json")
MODELCARD = load("results_for_paper/fbptat/model_files.json")
GUIDEMO = load("results_for_paper/fbptat/gui_demo.json")
ABL = load(R + "ablation_sources_contiguous.json")
LEAK = load(R + "leakage_analysis.json")
AUD = load(R + "audit_full_dataset.json")
DS = load(R + "dataset_stats.json")
SES = load(R + "session_structure.json")
HDSB = load(R + "hds_benchmark.json")
SE = load(R + "stage_examples.json")
SA = load(R + "stage_ablation.json")
SL = load(R + "stage_layer_stats.json")
FS = load(R + "feature_stats.json")
CELLS = load(R + "cells_summary.json")
CURVE = load(R + "curve_summary.json")
EMB = load(R + "embedding_summary.json")
XAI = load(R + "xai_summary.json")
TEST = load(R + "test_summary.json")
G01 = load("results_for_paper/g01_lora_dinobloom_s/cv_summary.json")
G01CFG = load("configs/ml/gpu/g01_lora_dinobloom_s.json")
CVCFG = load(R + "cv_dinobloom_s_frozen_mil_config.json")
FOLD = [load(f"{R}cv_run/fold{k}/metrics.json") for k in range(5)]
CL = ["Benign", "Early", "Pre", "Pro"]
TITLE = ("Automated Detection of Acute Lymphoblastic Leukemia Cells in Blood Smear Images: Stabilised Edge Detection, Curvature-Based Segmentation, "
         "Mode Decomposition and Attention-Based Classification with Session-Aware Evaluation")

f1 = lambda x: f"{x:.1f}"      # noqa: E731
f2 = lambda x: f"{x:.2f}"      # noqa: E731
f3 = lambda x: f"{x:.3f}"      # noqa: E731
pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
ci = lambda d: f"{d['lo']:.3f} to {d['hi']:.3f}"  # noqa: E731


def misclassified() -> list[list[str]]:
    """Rows of the images the headline model got wrong, from the tracked per-fold prediction files."""
    rows = []
    for k in range(5):
        fn = f"{R}cv_run/fold{k}/predictions.csv"
        USED.add((core.CTX, fn, "all rows"))
        with open(ROOT / fn, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["label"] != r["pred"]:
                    probs = [float(r[f"p_{j}"]) for j in range(4)]
                    rows.append([r["image_id"], str(k + 1), CL[int(r["label"])], CL[int(r["pred"])], f"{max(probs):.3f}", r["n_cells"]])
    return sorted(rows)
