"""Classify raw blood-smear images with an exported FBPTAT model file (no training run directory needed)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from .fbptat_deploy import load_model_file

IMAGE_EXT = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


@dataclass
class Prediction:
    image_id: str
    ok: bool
    message: str = ""
    probs: np.ndarray | None = None
    pred: int = -1
    label: str = ""
    n_cells: int = 0
    used_cells: int = 0
    overlay_rgb: np.ndarray | None = None          # image with the cell outlines
    flag: str = ""                                 # "train" | "val" | "test" | "unseen"
    extra: dict = field(default_factory=dict)


def read_bgr(path) -> np.ndarray | None:
    """Decode an image to 8-bit BGR; works with non-ASCII paths on Windows (cv2.imread does not)."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


class FbptatPredictor:
    def __init__(self, model_path):
        from leukemia_pp.config import PipelineConfig
        from leukemia_pp.stain import ReinhardReference
        self.model, self.meta, self.sc = load_model_file(model_path)
        self.path = str(model_path)
        self.classes = self.meta["class_labels"]
        self.cols = self.meta["feature_names"]
        pc = self.meta["pipeline_config"]
        self.cfg = PipelineConfig.from_dict(pc.get("config", pc))
        s = self.meta["stain_reference"]
        self.ref = ReinhardReference(mean=np.array(s["mean"], np.float64), std=np.array(s["std"], np.float64), n_images=s.get("n_images", 20)) if s else None
        self.split_of = {i: "train" for i in self.meta["train_image_ids"]}
        self.split_of.update({i: "val" for i in self.meta["val_image_ids"]})
        self.split_of.update({i: "test" for i in self.meta["test_image_ids"]})

    def flag_for(self, image_id: str) -> str:
        return self.split_of.get(image_id, "unseen")

    def predict_bgr(self, bgr: np.ndarray, image_id: str = "", outline: bool = True) -> Prediction:
        from leukemia_pp.pipeline import process_array
        res = process_array(bgr, self.cfg, self.ref)
        rows = res.cell_rows
        pr = Prediction(image_id, False, flag=self.flag_for(image_id), n_cells=len(rows))
        if not rows:
            pr.message = "no cells found in this image"
            return pr
        rows = sorted(rows, key=lambda r: -float(np.nan_to_num(r["cell_area"])))[: self.meta["max_len"]]
        X = np.array([[float(r.get(c, np.nan)) for c in self.cols] for r in rows], np.float64)
        filled = np.where(np.isfinite(X), X, self.sc["median"])
        Z = np.nan_to_num(((filled - self.sc["mean"]) / self.sc["std"]).astype(np.float32))
        with torch.no_grad():
            logits = self.model(torch.from_numpy(Z)[None], torch.tensor([len(Z)])).numpy()[0]
        z = logits / self.meta["temperature"]
        p = np.exp(z - z.max())
        p /= p.sum()
        pr.ok, pr.probs, pr.pred, pr.used_cells = True, p, int(p.argmax()), len(rows)
        pr.label = self.classes[pr.pred]
        if outline:
            img = res.arrays["rgb_norm"].copy()
            lab = res.arrays["cell_labels"].astype(np.int32)
            edge = (cv2.dilate(lab.astype(np.float32), np.ones((3, 3), np.uint8)) != cv2.erode(lab.astype(np.float32), np.ones((3, 3), np.uint8)))
            img[edge & (lab > 0)] = (255, 215, 0)
            pr.overlay_rgb = img
        return pr

    def predict_file(self, path) -> Prediction:
        path = Path(path)
        bgr = read_bgr(path)
        if bgr is None:
            return Prediction(path.stem, False, message="cannot read image")
        try:
            return self.predict_bgr(bgr, path.stem)
        except Exception as e:                                   # a bad image must not stop a batch
            return Prediction(path.stem, False, message=f"{type(e).__name__}: {e}")


def class_from_path(path: Path, classes) -> int:
    """Class index from the name of the folder or the file (Benign / Early / Pre / Pro), else -1."""
    names = [p.lower() for p in (path.parent.name, path.stem)]
    for n in names:
        for i, c in enumerate(classes):
            if n == c.lower():
                return i
    for n in names:
        for i, c in enumerate(classes):
            if f"-{c.lower()}-" in f"-{n.replace(' ', '-').replace('_', '-')}-":
                return i
    return -1


def metrics(y, pred, probs, n_classes: int) -> dict:
    """Accuracy, balanced accuracy, macro-F1, per-class recall and confusion matrix (classes absent from y are skipped)."""
    y, pred = np.asarray(y), np.asarray(pred)
    cm = np.zeros((n_classes, n_classes), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    rec = [cm[c, c] / cm[c].sum() if cm[c].sum() else float("nan") for c in range(n_classes)]
    prec = [cm[c, c] / cm[:, c].sum() if cm[:, c].sum() else float("nan") for c in range(n_classes)]
    f1 = [2 * p * r / (p + r) if p == p and r == r and (p + r) > 0 else (0.0 if cm[c].sum() else float("nan")) for c, (p, r) in enumerate(zip(prec, rec))]
    present = [c for c in range(n_classes) if cm[c].sum()]
    return {"n": int(len(y)), "accuracy": float((y == pred).mean()) if len(y) else float("nan"),
            "balanced_accuracy": float(np.nanmean([rec[c] for c in present])) if present else float("nan"),
            "macro_f1": float(np.nanmean([f1[c] for c in present])) if present else float("nan"),
            "recall": rec, "precision": prec, "confusion": cm.tolist()}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Classify blood-smear images with an exported FBPTAT model file")
    ap.add_argument("model"); ap.add_argument("images", nargs="+")
    a = ap.parse_args(argv)
    P = FbptatPredictor(a.model)
    for f in a.images:
        r = P.predict_file(f)
        print(f"{f}: " + (f"{r.label}  " + "  ".join(f"{c} {p:.3f}" for c, p in zip(P.classes, r.probs)) + f"  ({r.used_cells}/{r.n_cells} cells, {r.flag})" if r.ok else f"FAILED: {r.message}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
