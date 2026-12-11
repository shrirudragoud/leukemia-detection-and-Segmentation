"""leukemia-ml: crops | embed | probe | train | cv | fbptat | ablate | preflight | bundle"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from .config import ExperimentConfig


def _cfg(args) -> ExperimentConfig:
    cfg = ExperimentConfig.from_json(args.config) if args.config else ExperimentConfig()
    return cfg


def _cmd_crops(args) -> int:
    from .data.crops import build_crop_cache
    from .data.index import load_index
    cfg = _cfg(args)
    idx = load_index(cfg.data.run_dir, cfg.data.task, (), cfg.data.exclude_border_cells)
    print(build_crop_cache(cfg.data, idx, workers=args.workers, force=args.force))
    return 0


def _cmd_embed(args) -> int:
    from .data.crops import build_crop_cache
    from .data.datasets import load_crops
    from .data.index import load_index
    from .embed import extract_embeddings
    cfg = _cfg(args)
    idx = load_index(cfg.data.run_dir, cfg.data.task, (), cfg.data.exclude_border_cells)
    d = build_crop_cache(cfg.data, idx)
    emb, info = extract_embeddings(load_crops(d), cfg.model, d, cfg.train.device,
                                   limit=args.limit, force=args.force)
    print(json.dumps({"shape": list(emb.shape), **info}, indent=2))
    return 0


def _cmd_probe(args) -> int:
    from .data.crops import build_crop_cache
    from .data.datasets import load_crops
    from .data.index import load_index
    from .embed import extract_embeddings
    from .eval.probe import image_features, run_probe
    cfg = _cfg(args)
    idx = load_index(cfg.data.run_dir, cfg.data.task, cfg.data.feature_groups,
                     cfg.data.exclude_border_cells)
    d = build_crop_cache(cfg.data, idx)
    emb, _ = extract_embeddings(load_crops(d), cfg.model, d, cfg.train.device)
    X, img = image_features(idx, np.asarray(emb), idx.features if cfg.model.use_features else None)
    res = run_probe(idx, X, img, seeds=tuple(range(args.seeds)))
    print(json.dumps({"mean": res["mean"], "std": res["std"], "n_images": res["n_images"],
                      "n_groups": res["n_groups"]}, indent=2))
    return 0


def _cmd_train(args) -> int:
    from .train.loop import Trainer
    cfg = _cfg(args)
    out = Path(args.out) / f"{cfg.name}_{cfg.hash()}"
    res = Trainer(cfg, out).fit()
    t = res["test"]
    print(json.dumps({"out": str(out), "test_balanced_accuracy": t["balanced_accuracy"],
                      "test_macro_f1": t["macro_f1"], "epochs": res["epochs_run"],
                      "seconds": res["seconds"]}, indent=2))
    return 0


def _cmd_ablate(args) -> int:
    from .experiments import load_variants, run_probe_ablation
    base, variants = load_variants(args.spec)
    rep = run_probe_ablation(base, variants, args.out, seeds=tuple(range(args.seeds)),
                             n_boot=args.boot, device=args.device, scheme=args.scheme,
                             embargo=args.embargo)
    print((Path(args.out) / "ablation.md").read_text(encoding="utf-8"))
    return 0 if rep["rows"] else 3


def _cmd_cv(args) -> int:
    from .cv import run_cv
    cfg = _cfg(args)
    out = Path(args.out) / f"{cfg.name}_{cfg.hash()}"
    s = run_cv(cfg, out, folds=args.folds, n_boot=args.boot)
    print((out / "cv_summary.md").read_text(encoding="utf-8"))
    return 0 if s["pooled"]["n"] else 3


def _cmd_fbptat(args) -> int:
    from .fbptat_cv import run_fbptat_cv
    if args.quick:                                   # short budget: 15 epochs, patience 5, one fractional order
        args.epochs, args.patience, args.nus = min(args.epochs, 15), 5, [0.7]
    s = run_fbptat_cv(args.run_dir, args.out, hidden=args.hidden, epochs=args.epochs, batch=args.batch, lr=args.lr,
                      frac_lr=args.frac_lr, nus=tuple(args.nus), patience=args.patience, seeds=tuple(args.seeds),
                      n_boot=args.boot, folds=args.folds)
    print((Path(args.out) / "cv_summary.md").read_text(encoding="utf-8"))
    return 0 if s["pooled"]["n"] else 3


def _cmd_fbptat_export(args) -> int:
    from .fbptat_deploy import export_model
    m = export_model(args.run_dir, args.out, holdout_fold=args.holdout_fold, cv_summary=args.cv_summary, hidden=args.hidden,
                     epochs=args.epochs, batch=args.batch, lr=args.lr, frac_lr=args.frac_lr, nus=tuple(args.nus), patience=args.patience)
    print(json.dumps({k: m[k] for k in ("selected", "temperature", "n_train_images", "n_val_images", "n_test_images", "val_metrics", "heldout_metrics")}, indent=2, default=float))
    return 0


def _cmd_preflight(args) -> int:
    from .preflight import preflight
    info = preflight(_cfg(args), steps=args.steps)
    print(json.dumps(info, indent=2))
    return 0 if info["ok"] else 2


def _cmd_bundle(args) -> int:
    from .bundle import make_bundle
    m = make_bundle(_cfg(args), args.out, include_embeddings=args.embeddings)
    print(json.dumps({"tar_bytes": m["tar_bytes"], "files": len(m["files"])}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="leukemia-ml", description=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("crops", _cmd_crops), ("embed", _cmd_embed), ("probe", _cmd_probe),
                     ("train", _cmd_train)):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path)
        p.set_defaults(func=fn)
        if name == "crops":
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--force", action="store_true")
        if name == "embed":
            p.add_argument("--limit", type=int)
            p.add_argument("--force", action="store_true")
        if name == "probe":
            p.add_argument("--seeds", type=int, default=3)
        if name == "train":
            p.add_argument("--out", type=Path, default=Path("runs"))
    cv = sub.add_parser("cv", help="session-aware cross-validation (the full-run entry point)")
    cv.add_argument("--config", type=Path)
    cv.add_argument("--out", type=Path, default=Path("runs"))
    cv.add_argument("--folds", type=int, nargs="*", help="subset of folds (default: all)")
    cv.add_argument("--boot", type=int, default=1000)
    cv.set_defaults(func=_cmd_cv)

    fb = sub.add_parser("fbptat", help="FBPTAT classifier (recurrent net, fractional BPTT) vs BPTT vs logistic, session-aware CV on CPU")
    fb.add_argument("--run-dir", type=Path, default=Path("data/full_run_all"), help="leukemia-pp run with HDS and BEEMD enabled")
    fb.add_argument("--out", type=Path, default=Path("results_for_paper/fbptat"))
    fb.add_argument("--hidden", type=int, default=32)
    fb.add_argument("--epochs", type=int, default=60)
    fb.add_argument("--batch", type=int, default=32)
    fb.add_argument("--lr", type=float, default=0.05)
    fb.add_argument("--frac-lr", type=float, default=0.05, dest="frac_lr")
    fb.add_argument("--nus", type=float, nargs="+", default=[0.9, 0.7, 0.5])
    fb.add_argument("--patience", type=int, default=10)
    fb.add_argument("--seeds", type=int, nargs="+", default=[0])
    fb.add_argument("--boot", type=int, default=1000)
    fb.add_argument("--folds", type=int, nargs="*", help="subset of folds (default: all)")
    fb.add_argument("--quick", action="store_true", help="short training budget (about 3 minutes of training in total)")
    fb.set_defaults(func=_cmd_fbptat)

    fe = sub.add_parser("fbptat-export", help="train the FBPTAT (FBPTT) model and write ONE self-contained model file for the GUI / inference")
    fe.add_argument("--run-dir", type=Path, default=Path("data/full_run_all"))
    fe.add_argument("--out", type=Path, default=Path("models/fbptat_fbptt.pt"))
    fe.add_argument("--holdout-fold", type=int, default=None, dest="holdout_fold", help="hold out the test fold k of the cross-validation (default: train on all but a validation stretch)")
    fe.add_argument("--cv-summary", type=Path, default=Path("results_for_paper/fbptat/cv_summary.json"), dest="cv_summary")
    fe.add_argument("--hidden", type=int, default=32)
    fe.add_argument("--epochs", type=int, default=10)
    fe.add_argument("--batch", type=int, default=32)
    fe.add_argument("--lr", type=float, default=0.05)
    fe.add_argument("--frac-lr", type=float, default=0.05, dest="frac_lr")
    fe.add_argument("--nus", type=float, nargs="+", default=[0.9, 0.7, 0.5])
    fe.add_argument("--patience", type=int, default=10)
    fe.set_defaults(func=_cmd_fbptat_export)

    pf = sub.add_parser("preflight", help="check environment/files and time a training step")
    pf.add_argument("--config", type=Path)
    pf.add_argument("--steps", type=int, default=3)
    pf.set_defaults(func=_cmd_preflight)

    bd = sub.add_parser("bundle", help="pack tables + crop cache for a remote machine")
    bd.add_argument("--config", type=Path)
    bd.add_argument("--out", type=Path, required=True)
    bd.add_argument("--embeddings", action="store_true")
    bd.set_defaults(func=_cmd_bundle)

    ab = sub.add_parser("ablate", help="compare variants with grouped-CV probes + bootstrap stats")
    ab.add_argument("--spec", type=Path, required=True)
    ab.add_argument("--out", type=Path, required=True)
    ab.add_argument("--seeds", type=int, default=3)
    ab.add_argument("--boot", type=int, default=1000)
    ab.add_argument("--device", default="auto")
    ab.add_argument("--scheme", choices=("contiguous", "grouped"), default="contiguous")
    ab.add_argument("--embargo", type=int, default=37)
    ab.set_defaults(func=_cmd_ablate)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
