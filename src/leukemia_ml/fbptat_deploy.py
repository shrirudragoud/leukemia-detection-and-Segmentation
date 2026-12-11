"""Train and export the FBPTAT (FBPTT) classifier as ONE self-contained model file, and load it back for inference.

The file (`torch.save`, loadable with `weights_only=True`) holds the network weights, the feature scaler, the exact feature
names and order, the temperature, the preprocessing configuration and stain reference of the pipeline run the model was
trained on, which images were used for training / validation / test, and the cross-validated results of the same method
(for display only). With it, a raw image can be classified without the training run directory.

Two kinds of model can be exported (`holdout_fold`):
  * None  : trained on every image except a validation stretch (used for early stopping and temperature). Best model to
            use; only the validation stretch is held out, so evaluation on other images is optimistic.
  * k     : exactly the protocol of cross-validation fold k (train / val / embargo / test), test images never touched.
            Use it to evaluate on held-out images.
The selection of the fractional order among `nus` uses the validation macro-F1 only, as in the cross-validation.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .data.datasets import FeatureScaler
from .data.index import load_index
from .data.splits import contiguous_split
from .eval import calibration
from .eval.metrics import macro_f1, summarize
from .fbptat import FEATURE_GROUPS, ElmanClassifier, FitConfig, build_sequences, fit, predict_logits
from .fbptat_cv import _temperature, candidates

log = logging.getLogger(__name__)
FORMAT = "fbptat-bundle-1"


def _split(idx, holdout_fold: int | None, n_folds: int, val_offset: int, embargo: int) -> np.ndarray:
    if holdout_fold is not None:
        return contiguous_split(idx, n_folds, holdout_fold, val_offset, embargo)
    sp = contiguous_split(idx, n_folds, (n_folds - val_offset) % n_folds, val_offset, embargo)   # val = last stretch
    sp[sp == "test"] = "train"
    return sp


def export_model(run_dir, out_path, *, holdout_fold: int | None = None, cv_summary=None, hidden=32, epochs=10, batch=32,
                 lr=0.05, frac_lr=0.05, nus=(0.9, 0.7, 0.5), patience=10, seed=0, n_folds=5, val_offset=2, embargo=37,
                 groups=FEATURE_GROUPS) -> dict:
    run_dir = Path(run_dir)
    idx = load_index(run_dir, "4way", tuple(groups), False)
    C = idx.n_classes
    sp = _split(idx, holdout_fold, n_folds, val_offset, embargo)
    idx.image_split = sp
    tr, va, te = (idx.image_indices(s) for s in ("train", "val", "test"))
    scaler = FeatureScaler(idx.features[np.isin(idx.image_of_cell, tr)])
    scaled = scaler(idx.features)
    S = {k: build_sequences(idx, scaled, im) for k, im in (("tr", tr), ("va", va))}
    best = None
    for name, fam, kw in candidates(lr, frac_lr, nus):
        if fam != "fbptt":
            continue
        cfg = FitConfig(hidden=hidden, epochs=epochs, batch=batch, patience=patience, seed=seed, **kw)
        model, hist = fit(S["tr"], S["va"], cfg, C)
        lv = predict_logits(model, S["va"])
        f1 = macro_f1(S["va"].y, lv.argmax(1), C)
        log.info("%s  val macro-F1 %.3f  epochs %d", name, f1, len(hist))
        if best is None or f1 > best["f1"]:
            best = {"name": name, "cfg": cfg, "model": model, "hist": hist, "f1": f1, "lv": lv}
    T = _temperature(best["lv"], S["va"].y)
    val_summary = summarize(S["va"].y, calibration.apply_temperature(best["lv"], T))
    held = {}
    if len(te):                                                   # test images of a held-out fold: scored here once
        St = build_sequences(idx, scaled, te)
        held = summarize(St.y, calibration.apply_temperature(predict_logits(best["model"], St), T))

    pipe = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    stain = json.loads((run_dir / "stain_reference.json").read_text(encoding="utf-8")) if (run_dir / "stain_reference.json").exists() else None
    cv = None
    if cv_summary and Path(cv_summary).exists():
        s = json.loads(Path(cv_summary).read_text(encoding="utf-8"))
        cv = {"protocol": s["protocol"], "n_images": s["n_images"], "n_groups": s["n_groups"], "pooled": s["pooled"], "pooled_ci": s["pooled_ci"],
              "per_fold": [{"fold": f["fold"], **{k: f["test"][k] for k in ("balanced_accuracy", "macro_f1", "auroc_ovr")}} for f in s["per_fold"]],
              "baselines": {m: {"pooled": b["pooled"], "pooled_ci": b["pooled_ci"]} for m, b in s["baselines"].items()}}
    meta = {
        "format": FORMAT, "model": "Elman RNN trained with fractional back-propagation through time (FBPTT), first-iteration FBPTAT model",
        "holdout_fold": holdout_fold, "selected": best["name"], "nu": best["cfg"].nu, "fit_config": asdict(best["cfg"]),
        "class_labels": list(idx.class_labels), "feature_names": list(idx.feature_names), "feature_groups": list(groups),
        "max_len": 64, "order": "cells sorted by decreasing area", "temperature": T,
        "pipeline_config": pipe, "stain_reference": stain,
        "n_train_images": int(len(tr)), "n_val_images": int(len(va)), "n_test_images": int(len(te)),
        "train_image_ids": [str(x) for x in idx.images[tr]], "val_image_ids": [str(x) for x in idx.images[va]],
        "test_image_ids": [str(x) for x in idx.images[te]],
        "val_metrics": {k: v for k, v in val_summary.items() if isinstance(v, (int, float, list))},
        "heldout_metrics": {k: v for k, v in held.items() if isinstance(v, (int, float, list))},
        "cv_reference": cv, "history": best["hist"],
        "warning": "Research prototype, not a medical device. The fractional update rule is a reconstruction, not verified against the published method.",
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best["model"].state_dict(), "in_dim": int(idx.features.shape[1]), "hidden": hidden, "n_classes": C,
                "scaler_median": torch.tensor(scaler.median, dtype=torch.float64), "scaler_mean": torch.tensor(scaler.mean, dtype=torch.float64),
                "scaler_std": torch.tensor(scaler.std, dtype=torch.float64), "meta_json": json.dumps(meta, default=float)}, out)
    return meta


def load_model_file(path):
    """-> (model, meta, scaler arrays). Raises ValueError for a file that is not an FBPTAT bundle."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    if "meta_json" not in d:
        raise ValueError("not an FBPTAT model file")
    meta = json.loads(d["meta_json"])
    if meta.get("format") != FORMAT:
        raise ValueError(f"unsupported model format {meta.get('format')!r}")
    model = ElmanClassifier(d["in_dim"], d["hidden"], d["n_classes"])
    model.load_state_dict(d["state_dict"])
    model.eval()
    sc = {k: d[f"scaler_{k}"].numpy() for k in ("median", "mean", "std")}
    return model, meta, sc
