"""Writes results_for_paper/fbptat/model_files.json (what the exported model files contain) and gui_demo.json (the demonstration run
of the GUI on 48 images: 24 held-out test images and 24 training images of the fold-0 model, sampled with a fixed seed)."""
import csv, hashlib, json, random
from pathlib import Path
import numpy as np
import torch
from leukemia_ml.fbptat_infer import FbptatPredictor, metrics

R = Path(__file__).resolve().parent.parent
OUT = R / "results_for_paper/fbptat"
card = {}
for f in ("fbptat_fbptt", "fbptat_fbptt_holdout_fold0"):
    path = R / "models" / f"{f}.pt"
    m = json.loads(torch.load(path, weights_only=True)["meta_json"])
    card[f] = {"file": f"models/{f}.pt", "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "holdout_fold": m["holdout_fold"], "selected": m["selected"], "nu": m["nu"], "temperature": m["temperature"], "n_features": len(m["feature_names"]),
               "hidden": m["fit_config"]["hidden"], "epochs": m["fit_config"]["epochs"], "n_train_images": m["n_train_images"], "n_val_images": m["n_val_images"],
               "n_test_images": m["n_test_images"], "val_metrics": {k: v for k, v in m["val_metrics"].items() if k != "confusion"},
               "heldout_metrics": {k: v for k, v in m["heldout_metrics"].items() if k != "confusion"}}
json.dump(card, open(OUT / "model_files.json", "w"), indent=1)

P = FbptatPredictor(R / "models/fbptat_fbptt_holdout_fold0.pt")
files = {p.stem: p for p in (R / "data/dataset_dl/Original").rglob("*.jpg")}
random.seed(1)
ids = []
for ids_ in (P.meta["test_image_ids"], P.meta["train_image_ids"]):
    ids += random.sample(ids_, 24)
rows = []
for i in ids:
    r = P.predict_file(files[i]); t = P.classes.index(files[i].parent.name)
    rows.append({"image": i, "true": t, "pred": r.pred, "subset": r.flag, "conf": float(r.probs[r.pred]), "ok": r.ok})
with open(OUT / "gui_demo_predictions.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
demo = {"n": len(rows), "model": "models/fbptat_fbptt_holdout_fold0.pt", "seed": 1, "classes": P.classes}
for name, sel in (("all", rows), ("test", [r for r in rows if r["subset"] == "test"]), ("train", [r for r in rows if r["subset"] == "train"])):
    demo[name] = metrics([r["true"] for r in sel], [r["pred"] for r in sel], None, 4)
# raw image -> model file must reproduce the saved cross-validation predictions of fold 0 (same features, same weights)
import csv as _csv
ref = {r["image_id"]: r for r in _csv.DictReader(open(OUT / "fold0_predictions.csv"))}
chk = list(ref)[::8][:80]
same, dmax = 0, 0.0
for i in chk:
    r = P.predict_file(files[i]); pc = np.array([float(ref[i][f"p_{k}"]) for k in range(4)])
    same += int(r.pred == int(ref[i]["pred"])); dmax = max(dmax, float(np.abs(r.probs - pc).max()))
demo["raw_image_check"] = {"n": len(chk), "same_class": same, "max_prob_difference": dmax}
json.dump(demo, open(OUT / "gui_demo.json", "w"), indent=1, default=float)
print({k: (round(demo[k]["balanced_accuracy"], 3), demo[k]["n"]) for k in ("all", "test", "train")})
