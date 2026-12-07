"""Session-aware cross-validation of the FBPTAT classifier (CPU).

Protocol = the protocol of the headline model: five contiguous folds per class, validation stretch two folds after the
test fold, embargo of 37 capture numbers (`data.splits.contiguous_split`). In every fold, several training
configurations are fitted on the training images; the configuration of each family (BPTT, FBPTT) is chosen by the
validation macro-F1 ONLY, and the test images are scored once. A logistic classifier on the image means of the same
features is evaluated on the same splits, so that the three rows of the comparison use identical folds.
"""
from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path

import numpy as np

from .data.datasets import FeatureScaler
from .data.index import load_index
from .data.splits import contiguous_split
from .eval import calibration, stats
from .eval.metrics import balanced_accuracy, macro_f1, summarize
from .fbptat import FEATURE_GROUPS, FitConfig, build_sequences, fit, predict_logits

log = logging.getLogger(__name__)
KEYS = ("balanced_accuracy", "macro_f1", "auroc_ovr", "ece")


def candidates(lr: float, frac_lr: float, nus) -> list[tuple[str, str, dict]]:
    """(name, family, FitConfig overrides). `BPTT (lr + frac_lr)` controls for the larger effective step of FBPTT."""
    out = [("BPTT", "bptt", dict(lr=lr, frac_lr=0.0, nu=1.0)),
           ("BPTT (lr + frac_lr)", "bptt", dict(lr=lr + frac_lr, frac_lr=0.0, nu=1.0))]
    out += [(f"FBPTT nu={nu:g}", "fbptt", dict(lr=lr, frac_lr=frac_lr, nu=float(nu))) for nu in nus]
    return out


def _temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature fitted on validation logits; falls back to 1 when the fit is degenerate (for example perfectly
    separable validation logits, where the optimum runs to zero and the optimiser can return NaN)."""
    t = calibration.fit_temperature(logits, y)
    return float(t) if np.isfinite(t) and t > 0 else 1.0


def _logistic(idx, tr, te, n_classes):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def feats(images):
        return np.array([np.nan_to_num(idx.features[idx.cells_of_image(int(i))]).mean(0) for i in images])
    ytr = idx.image_label[tr]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, class_weight="balanced"))
    clf.fit(feats(tr), ytr)
    p = np.zeros((len(te), n_classes))
    p[:, clf.classes_] = clf.predict_proba(feats(te))
    return p


def _pooled(y, probs, groups, n_boot):
    pred, n_classes = probs.argmax(1), probs.shape[1]
    return {"pooled": summarize(y, probs),
            "pooled_ci": {"balanced_accuracy": stats.cluster_bootstrap(lambda i: balanced_accuracy(y[i], pred[i], n_classes), groups, n_boot),
                          "macro_f1": stats.cluster_bootstrap(lambda i: macro_f1(y[i], pred[i], n_classes), groups, n_boot)}}


def run_fbptat_cv(run_dir, out_dir, *, n_folds=5, embargo=37, val_offset=2, hidden=32, epochs=60, batch=32,
                  lr=0.05, frac_lr=0.05, nus=(0.9, 0.7, 0.5), patience=10, seeds=(0,), n_boot=1000,
                  folds=None, groups=FEATURE_GROUPS) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    idx = load_index(run_dir, "4way", tuple(groups), False)
    C = idx.n_classes
    cands = candidates(lr, frac_lr, nus)
    folds = list(range(n_folds)) if folds is None else list(folds)
    acc = {m: {"probs": [], "y": [], "g": [], "ids": []} for m in ("FBPTT", "BPTT", "logistic")}
    per_fold = {m: [] for m in acc}
    detail = []
    for k in folds:
        sp = contiguous_split(idx, n_folds, k, val_offset, embargo)
        idx.image_split = sp
        tr, va, te = (idx.image_indices(s) for s in ("train", "val", "test"))
        scaler = FeatureScaler(idx.features[np.isin(idx.image_of_cell, tr)])
        scaled = scaler(idx.features)
        S = {s: build_sequences(idx, scaled, im) for s, im in (("tr", tr), ("va", va), ("te", te))}
        runs = []
        for name, fam, kw in cands:
            for seed in seeds:
                cfg = FitConfig(hidden=hidden, epochs=epochs, batch=batch, patience=patience, seed=seed, **kw)
                model, hist = fit(S["tr"], S["va"], cfg, C)
                lv, lt = predict_logits(model, S["va"]), predict_logits(model, S["te"])
                val_f1 = macro_f1(S["va"].y, lv.argmax(1), C)
                runs.append({"name": name if len(seeds) == 1 else f"{name} seed={seed}", "family": fam, "val_f1": val_f1,
                             "lv": lv, "lt": lt, "hist": hist,
                             "test_ba": balanced_accuracy(S["te"].y, lt.argmax(1), C)})
                log.info("fold %d  %-28s val macroF1 %.3f  test balAcc %.3f  epochs %d", k, runs[-1]["name"], val_f1, runs[-1]["test_ba"], len(hist))
        chosen = {"FBPTT": max((r for r in runs if r["family"] == "fbptt"), key=lambda r: r["val_f1"]),
                  "BPTT": max((r for r in runs if r["family"] == "bptt"), key=lambda r: r["val_f1"])}
        y_te, ids = S["te"].y, idx.images[S["te"].image]
        grp = idx.image_group[S["te"].image]
        for m, r in chosen.items():
            T = _temperature(r["lv"], S["va"].y)
            p_raw, p_cal = calibration.apply_temperature(r["lt"], 1.0), calibration.apply_temperature(r["lt"], T)
            per_fold[m].append({"fold": k, "test": summarize(y_te, p_raw), "test_calibrated": summarize(y_te, p_cal), "temperature": T,
                                "selected": r["name"], "epochs": len(r["hist"]), "val_macro_f1": r["val_f1"],
                                "split": {"n_train_images": len(S["tr"]), "n_val_images": len(S["va"]), "n_test_images": len(S["te"])}})
            acc[m]["probs"].append(p_cal); acc[m]["y"].append(y_te); acc[m]["g"].append(grp); acc[m]["ids"].append(ids)
            with open(out / f"fold{k}_train_log_{m.lower()}.jsonl", "w", encoding="utf-8") as fh:
                for h in r["hist"]:
                    fh.write(json.dumps(h) + "\n")
        pl = _logistic(idx, tr, te, C)
        per_fold["logistic"].append({"fold": k, "test": summarize(y_te, pl)})
        acc["logistic"]["probs"].append(pl); acc["logistic"]["y"].append(y_te); acc["logistic"]["g"].append(grp); acc["logistic"]["ids"].append(ids)
        with open(out / f"fold{k}_predictions.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["image_id", "group", "label", "pred"] + [f"p_{c}" for c in range(C)] + ["n_cells"])
            pc = acc["FBPTT"]["probs"][-1]
            for j in range(len(y_te)):
                w.writerow([ids[j], grp[j], int(y_te[j]), int(pc[j].argmax())] + [f"{v:.5f}" for v in pc[j]]
                           + [len(idx.cells_of_image(int(S["te"].image[j])))])
        detail.append({"fold": k, "candidates": [{"name": r["name"], "family": r["family"], "val_macro_f1": r["val_f1"], "test_balanced_accuracy": r["test_ba"], "epochs": len(r["hist"])} for r in runs]})

    cat = {m: {k_: np.concatenate(v) for k_, v in d.items()} for m, d in acc.items()}
    for m in cat:
        assert len(set(cat[m]["ids"])) == len(cat[m]["ids"]), "an image was tested in more than one fold"
    res = {m: _pooled(cat[m]["y"], cat[m]["probs"], cat[m]["g"], n_boot) for m in cat}
    yy, gg = cat["FBPTT"]["y"], cat["FBPTT"]["g"]
    pa, pb = cat["FBPTT"]["probs"].argmax(1), cat["BPTT"]["probs"].argmax(1)
    paired = stats.paired_bootstrap(lambda i: balanced_accuracy(yy[i], pa[i], C), lambda i: balanced_accuracy(yy[i], pb[i], C), gg, n_boot)

    def fold_stats(m):
        return {"mean": {k_: float(np.mean([f["test"][k_] for f in per_fold[m]])) for k_ in KEYS},
                "sd": {k_: float(np.std([f["test"][k_] for f in per_fold[m]], ddof=1)) if len(per_fold[m]) > 1 else float("nan") for k_ in KEYS}}
    summary = {
        "name": "fbptat_cv", "model": "Elman RNN trained with fractional back-propagation through time (FBPTT)",
        "folds": folds, "n_images": int(len(yy)), "n_groups": int(len(set(gg))),
        "protocol": f"{n_folds} contiguous session-aware folds per class, embargo {embargo} image numbers, validation stretch {val_offset} folds after the test fold; "
                    "configuration of each family chosen by validation macro-F1; pooled out-of-fold predictions (temperature-scaled for FBPTT and BPTT); 95% cluster-bootstrap CI over groups",
        "features": list(groups), "n_features": int(idx.features.shape[1]),
        "fit_config": {"hidden": hidden, "epochs": epochs, "batch": batch, "lr": lr, "frac_lr": frac_lr, "nus": list(nus), "patience": patience, "seeds": list(seeds), "optimiser": "FractionalSGD, gradient clipping at norm 1.0"},
        "pooled": res["FBPTT"]["pooled"], "pooled_ci": res["FBPTT"]["pooled_ci"],
        "per_fold_mean": fold_stats("FBPTT")["mean"], "per_fold_sd": fold_stats("FBPTT")["sd"], "per_fold": per_fold["FBPTT"],
        "baselines": {m: {"pooled": res[m]["pooled"], "pooled_ci": res[m]["pooled_ci"], "per_fold": per_fold[m], **fold_stats(m)} for m in ("BPTT", "logistic")},
        "paired_fbptt_minus_bptt_balanced_accuracy": paired, "candidates_by_fold": detail, "seconds": round(time.time() - t0, 1),
    }
    (out / "cv_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    lines = ["# FBPTAT cross-validation", "", summary["protocol"], "", "| Model | Balanced accuracy | 95% CI | Macro-F1 | AUROC | Sensitivity | Specificity |", "|---|---|---|---|---|---|---|"]
    for lab, m in (("FBPTT (selected nu)", "FBPTT"), ("BPTT (selected lr)", "BPTT"), ("Logistic, image-mean features", "logistic")):
        p, c = res[m]["pooled"], res[m]["pooled_ci"]["balanced_accuracy"]
        lines.append(f"| {lab} | {p['balanced_accuracy']:.3f} | {c['lo']:.3f} to {c['hi']:.3f} | {p['macro_f1']:.3f} | {p['auroc_ovr']:.3f} | {p['sensitivity']:.3f} | {p['specificity']:.3f} |")
    lines += ["", f"FBPTT minus BPTT, balanced accuracy: {paired['diff']:+.3f} (95% CI {paired['lo']:+.3f} to {paired['hi']:+.3f}, p = {paired['p']:.3f})."]
    (out / "cv_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
