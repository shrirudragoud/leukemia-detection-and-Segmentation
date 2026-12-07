"""FBPTAT: fractional-order update, exact BPTT gradient, masking, learning, and the end-to-end CV runner on synthetic data.
These tests check CORRECTNESS of the implementation. Their numbers are never results."""
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_ml_data import make_dataset  # noqa: E402

from leukemia_ml.fbptat import (ElmanClassifier, FitConfig, FractionalSGD, Sequences, fit,  # noqa: E402
                                predict_logits)
from leukemia_pp.config import PipelineConfig  # noqa: E402
from leukemia_pp.pipeline import run  # noqa: E402


def test_fractional_step_matches_closed_form():
    p = torch.nn.Parameter(torch.tensor([-2.0, 0.0, 0.5], dtype=torch.float64))
    p.grad = torch.tensor([1.0, 1.0, -3.0], dtype=torch.float64)
    lr, frac, nu = 0.1, 0.2, 0.6
    w0, g = p.detach().clone(), p.grad.clone()
    FractionalSGD([p], lr, frac, nu).step()
    expected = w0 - lr * g - frac * g * w0.abs() ** (1 - nu) / math.gamma(2 - nu)
    assert torch.allclose(p.detach(), expected, atol=1e-12)
    assert p[1].item() == pytest.approx(-lr * 1.0)           # at w = 0 the fractional term vanishes


def test_nu_one_equals_bptt_with_summed_learning_rate():
    a = torch.nn.Parameter(torch.tensor([0.3, -1.2, 2.0]))
    b = torch.nn.Parameter(a.detach().clone())
    g = torch.tensor([0.5, -0.25, 1.0])
    a.grad, b.grad = g.clone(), g.clone()
    FractionalSGD([a], 0.05, 0.03, 1.0).step()               # |w|^0 = 1 and Gamma(1) = 1
    torch.optim.SGD([b], lr=0.08).step()
    assert torch.allclose(a, b, atol=1e-7)


def test_zero_fractional_rate_is_plain_gradient_descent():
    a = torch.nn.Parameter(torch.tensor([0.3, -1.2, 2.0]))
    b = torch.nn.Parameter(a.detach().clone())
    g = torch.tensor([0.5, -0.25, 1.0])
    a.grad, b.grad = g.clone(), g.clone()
    FractionalSGD([a], 0.05, 0.0, 0.5).step()
    torch.optim.SGD([b], lr=0.05).step()
    assert torch.allclose(a, b)


def test_invalid_order_is_rejected():
    p = torch.nn.Parameter(torch.zeros(1))
    for nu in (0.0, -0.1, 1.2):
        with pytest.raises(ValueError):
            FractionalSGD([p], 0.1, 0.1, nu)


def test_bptt_gradient_matches_finite_differences():
    torch.manual_seed(0)
    m = ElmanClassifier(3, 4, 2, seed=1).double()
    x = torch.randn(3, 5, 3, dtype=torch.float64)
    ln = torch.tensor([5, 3, 4])
    y = torch.tensor([0, 1, 1])
    loss = torch.nn.functional.cross_entropy(m(x, ln), y)
    loss.backward()
    for name, p in m.named_parameters():
        flat = p.detach().view(-1)
        for j in (0, flat.numel() // 2, flat.numel() - 1):
            eps = 1e-6
            old = flat[j].item()
            flat[j] = old + eps
            up = torch.nn.functional.cross_entropy(m(x, ln), y).item()
            flat[j] = old - eps
            dn = torch.nn.functional.cross_entropy(m(x, ln), y).item()
            flat[j] = old
            assert p.grad.view(-1)[j].item() == pytest.approx((up - dn) / (2 * eps), abs=1e-6), name


def test_padding_does_not_change_the_output():
    torch.manual_seed(0)
    m = ElmanClassifier(3, 6, 4, seed=2)
    x = torch.randn(1, 3, 3)
    alone = m(x, torch.tensor([3]))
    padded = torch.zeros(2, 7, 3)
    padded[0, :3] = x[0]
    padded[1] = torch.randn(7, 3)
    both = m(padded, torch.tensor([3, 7]))
    assert torch.allclose(alone[0], both[0], atol=1e-6)


def _task(n, seed):
    """Class = sign pattern of the mean of the first feature over a variable-length sequence."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(n):
        t = int(rng.integers(2, 9))
        y = int(rng.integers(0, 2))
        x = rng.normal(0, 1, (t, 3)).astype(np.float32)
        x[:, 0] += 1.5 if y else -1.5
        xs.append(x); ys.append(y)
    return Sequences(xs, np.array(ys), np.arange(n))


@pytest.mark.parametrize("frac_lr,nu", [(0.0, 1.0), (0.05, 0.7)])
def test_training_learns_a_sequence_task(frac_lr, nu):
    tr, va, te = _task(160, 0), _task(60, 1), _task(80, 2)
    model, hist = fit(tr, va, FitConfig(hidden=8, epochs=25, lr=0.05, frac_lr=frac_lr, nu=nu, patience=25, seed=0), 2)
    acc = (predict_logits(model, te).argmax(1) == te.y).mean()
    assert acc > 0.9 and hist[-1]["train_loss"] < hist[0]["train_loss"]


# ------------------------------------------------------------------ end-to-end smoke run on a synthetic dataset
@pytest.fixture(scope="module")
def synth_all(tmp_path_factory):
    base = tmp_path_factory.mktemp("fbptat_synth")
    make_dataset(base / "raw")
    out = base / "run"
    cfg = PipelineConfig.from_dict({"split": {"sequence_block": 3}, "hds": {"enabled": True}, "beemd": {"enabled": True}, "save_previews": False})
    run(base / "raw", out, cfg, workers=1)
    return out


def test_cv_runner_end_to_end(synth_all, tmp_path):
    from leukemia_ml.fbptat_cv import run_fbptat_cv
    s = run_fbptat_cv(synth_all, tmp_path, n_folds=4, embargo=1, val_offset=2, hidden=8, epochs=3, batch=8, nus=(0.8,),
                      patience=3, n_boot=20)
    assert s["n_images"] == 48 and s["pooled"]["n"] == 48           # every image tested exactly once
    assert set(s["baselines"]) == {"BPTT", "logistic"} and len(s["per_fold"]) == 4
    assert s["n_features"] == 31 or s["n_features"] > 20
    for k in range(4):
        rows = (tmp_path / f"fold{k}_predictions.csv").read_text().strip().split("\n")[1:]
        assert rows and all(abs(sum(float(v) for v in r.split(",")[4:8]) - 1) < 1e-3 for r in rows)
        assert (tmp_path / f"fold{k}_train_log_fbptt.jsonl").exists() and (tmp_path / f"fold{k}_train_log_bptt.jsonl").exists()
    assert json.loads((tmp_path / "cv_summary.json").read_text())["name"] == "fbptat_cv"
    assert (tmp_path / "cv_summary.md").read_text().startswith("# FBPTAT cross-validation")


def test_temperature_falls_back_when_the_fit_is_degenerate():
    from leukemia_ml.fbptat_cv import _temperature
    y = np.array([0, 1, 2, 3] * 5)
    assert _temperature(np.eye(4)[y] * 6.0, y) > 0 and np.isfinite(_temperature(np.eye(4)[y] * 6.0, y))
