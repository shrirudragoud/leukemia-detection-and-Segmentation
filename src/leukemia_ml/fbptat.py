"""FBPTAT-style classifier: an Elman recurrent network trained by fractional back-propagation through time (FBPTT).

The project proposal names a recurrent network trained with fractional-order gradient descent as the classifier of
the block diagram. This module implements that idea on CPU:

* the network reads the cells of one image as a sequence (cells ordered by decreasing area; each step is the vector of
  per-cell features of blocks 2-4: shape, texture, APC, LoG, HDS edge, pure-IMF and IMF energies) and classifies the
  image from its last hidden state;
* the gradient of the cost with respect to the weights is the exact back-propagation-through-time (BPTT) gradient
  (autograd of the unrolled network, masked for variable length);
* the weight update replaces the first-order step by the first-order truncation of the Caputo fractional derivative of
  order nu (0 < nu <= 1) with lower terminal 0:

      w <- w - lr * g - frac_lr * g * |w|**(1 - nu) / Gamma(2 - nu)

  where g is the BPTT gradient. With frac_lr = 0 this is plain gradient descent (BPTT); with nu = 1 the fractional term
  is frac_lr * g, so the step equals BPTT with learning rate lr + frac_lr.

PROVENANCE OF THE UPDATE RULE. The fractional update above is reconstructed from a third-party summary of the FBPTT
paper of Khan, Ahmad, Naseem and Moinuddin (Circuits Syst Signal Process 37(2):593-612, doi 10.1007/s00034-017-0572-z)
and from the standard Caputo first-order truncation. The paper's full text could not be read, so this is NOT guaranteed
to be identical to the published algorithm; it is an implementation of the same idea, and it is documented as such.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .eval.metrics import macro_f1

FEATURE_GROUPS = ("cell_shape", "cell_texture", "apc", "log", "hds_edge", "imf_pure", "imf_energy")


# ------------------------------------------------------------------ optimiser
class FractionalSGD(torch.optim.Optimizer):
    """w <- w - lr*g - frac_lr * g * |w|^(1-nu) / Gamma(2-nu)  (first-order Caputo truncation, lower terminal 0)."""

    def __init__(self, params, lr: float, frac_lr: float = 0.0, nu: float = 1.0):
        if not 0.0 < nu <= 1.0:
            raise ValueError("fractional order nu must be in (0, 1]")
        if lr < 0 or frac_lr < 0:
            raise ValueError("learning rates must be non-negative")
        super().__init__(params, dict(lr=lr, frac_lr=frac_lr, nu=nu))

    @torch.no_grad()
    def step(self):
        for grp in self.param_groups:
            coef = grp["frac_lr"] / math.gamma(2.0 - grp["nu"])
            for p in grp["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                step = grp["lr"] * g
                if coef:                                   # both terms use the weights BEFORE the update
                    step = step + coef * g * p.abs().pow(1.0 - grp["nu"])
                p.sub_(step)


# ------------------------------------------------------------------ network
class ElmanClassifier(nn.Module):
    """h_t = tanh(W_x x_t + W_h h_{t-1} + b); logits = W_o h_T + b_o, T = true length of each sequence."""

    def __init__(self, in_dim: int, hidden: int, n_classes: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        s = 1.0 / math.sqrt(hidden)
        self.W_x = nn.Parameter((torch.rand(hidden, in_dim, generator=g) * 2 - 1) * (1.0 / math.sqrt(in_dim)))
        q, _ = torch.linalg.qr(torch.randn(hidden, hidden, generator=g))
        self.W_h = nn.Parameter((0.8 * q).contiguous())
        self.b_h = nn.Parameter(torch.zeros(hidden))
        self.W_o = nn.Parameter((torch.rand(n_classes, hidden, generator=g) * 2 - 1) * s)
        self.b_o = nn.Parameter(torch.zeros(n_classes))
        self.hidden = hidden

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """x (B, T, D) padded with zeros, lengths (B,) >= 1. Padding steps leave the state unchanged."""
        b, t_max, _ = x.shape
        h = x.new_zeros(b, self.hidden)
        for t in range(t_max):
            h_new = torch.tanh(x[:, t] @ self.W_x.T + h @ self.W_h.T + self.b_h)
            h = torch.where((t < lengths).unsqueeze(1), h_new, h)
        return h @ self.W_o.T + self.b_o


# ------------------------------------------------------------------ data
@dataclass
class Sequences:
    x: list[np.ndarray]          # each (T_i, D) float32, standardised
    y: np.ndarray                # (N,)
    image: np.ndarray            # (N,) image index into CellIndex.images

    def __len__(self) -> int:
        return len(self.y)


def build_sequences(index, scaled: np.ndarray, images: np.ndarray, max_len: int = 64) -> Sequences:
    """Cells of each image, ordered by decreasing area, as a sequence of standardised feature vectors."""
    xs, ys, im = [], [], []
    for i in images:
        rows = index.cells_of_image(int(i))
        if len(rows) == 0:
            continue
        rows = rows[np.argsort(-np.nan_to_num(index.area[rows]), kind="stable")][:max_len]
        xs.append(np.nan_to_num(scaled[rows]).astype(np.float32))
        ys.append(int(index.image_label[i]))
        im.append(int(i))
    return Sequences(xs, np.array(ys), np.array(im))


def collate(seqs: Sequences, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lens = np.array([len(seqs.x[r]) for r in rows])
    out = np.zeros((len(rows), lens.max(), seqs.x[0].shape[1]), np.float32)
    for k, r in enumerate(rows):
        out[k, :lens[k]] = seqs.x[r]
    return torch.from_numpy(out), torch.from_numpy(lens), torch.from_numpy(seqs.y[rows])


def class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse-square-root class frequency, normalised to mean 1 (the weighting of the headline model)."""
    counts = np.bincount(labels, minlength=n_classes).astype(float).clip(min=1)
    w = np.sqrt(counts.sum() / (n_classes * counts))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# ------------------------------------------------------------------ training
@dataclass(frozen=True)
class FitConfig:
    hidden: int = 32
    epochs: int = 60
    batch: int = 32
    lr: float = 0.05
    frac_lr: float = 0.0
    nu: float = 1.0
    patience: int = 10
    label_smoothing: float = 0.1
    clip: float = 1.0
    seed: int = 0


@torch.no_grad()
def predict_logits(model: nn.Module, seqs: Sequences, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(seqs), batch):
        x, ln, _ = collate(seqs, np.arange(s, min(s + batch, len(seqs))))
        out.append(model(x, ln).numpy())
    return np.concatenate(out) if out else np.zeros((0, model.W_o.shape[0]))


def fit(train: Sequences, val: Sequences, cfg: FitConfig, n_classes: int) -> tuple[ElmanClassifier, list[dict]]:
    """Train with (fractional) BPTT; keep the weights of the best validation macro-F1 epoch."""
    torch.manual_seed(cfg.seed)
    model = ElmanClassifier(train.x[0].shape[1], cfg.hidden, n_classes, cfg.seed)
    opt = FractionalSGD(model.parameters(), cfg.lr, cfg.frac_lr, cfg.nu)
    w = class_weights(train.y, n_classes)
    rng = np.random.default_rng(cfg.seed)
    best, best_state, bad, hist = -1.0, None, 0, []
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(len(train))
        loss_sum, n_seen = 0.0, 0
        for s in range(0, len(order), cfg.batch):
            x, ln, y = collate(train, order[s:s + cfg.batch])
            loss = F.cross_entropy(model(x, ln), y, weight=w, label_smoothing=cfg.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            loss_sum += float(loss.detach()) * len(y)
            n_seen += len(y)
        pred = predict_logits(model, val).argmax(1)
        f1 = macro_f1(val.y, pred, n_classes)
        hist.append({"epoch": epoch, "train_loss": loss_sum / max(n_seen, 1), "val_macro_f1": f1})
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, hist
