"""Plots and paired comparison: first-iteration FBPTT network vs the main attention model.

Reads only saved outputs (results_for_paper/fbptat/*, docs/results/cv_run/*); writes PNGs to
results_for_paper/figs/ and results_for_paper/fbptat/compare.json. Nothing is retrained or invented.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, balanced_accuracy_score, f1_score

R = Path(__file__).resolve().parent.parent
OUT = R / "results_for_paper/figs"; OUT.mkdir(exist_ok=True)
CLS = ["Benign", "Early", "Pre", "Pro"]
C_OLD, C_NEW = "#C0572B", "#1F5F8B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

old = pd.concat([pd.read_csv(R / f"results_for_paper/fbptat/fold{k}_predictions.csv").assign(fold=k) for k in range(5)]).sort_values("image_id").reset_index(drop=True)
new = pd.concat([pd.read_csv(R / f"docs/results/cv_run/fold{k}/predictions.csv").assign(fold=k) for k in range(5)]).sort_values("image_id").reset_index(drop=True)
assert (old.image_id == new.image_id).all() and (old.label == new.label).all() and (old.fold == new.fold).all()
y = old.label.values; P = lambda d: d[[f"p_{i}" for i in range(4)]].values
po, pn = P(old), P(new)

def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1); e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e
def nll(p, y): return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())
def auroc(p, y): return float(np.mean([auc(*roc_curve(y == c, p[:, c])[:2]) for c in range(4)]))
def met(d, p):
    pr = p.argmax(1)
    return dict(balanced_accuracy=balanced_accuracy_score(y, pr), macro_f1=f1_score(y, pr, average="macro"), auroc_ovr=auroc(p, y),
                ece=ece(p, y), nll=nll(p, y), recall=[float((pr[y == c] == c).mean()) for c in range(4)],
                confusion=confusion_matrix(y, pr).tolist(),
                fold_ba=[float(balanced_accuracy_score(y[d.fold == k], pr[d.fold == k])) for k in range(5)],
                mean_conf_wrong=float(p.max(1)[pr != y].mean()), n_wrong=int((pr != y).sum()))
mo, mn = met(old, po), met(new, pn)

# paired cluster bootstrap over groups (same images, same folds)
groups = old.group.values; ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}
rng = np.random.default_rng(0); diffs = {"balanced_accuracy": [], "macro_f1": []}
for _ in range(2000):
    s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
    for k, f in (("balanced_accuracy", lambda a, b: balanced_accuracy_score(a, b)), ("macro_f1", lambda a, b: f1_score(a, b, average="macro"))):
        diffs[k].append(f(y[s], po[s].argmax(1)) * -1 + f(y[s], pn[s].argmax(1)))
paired = {k: dict(diff=mn[k] - mo[k], lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5))) for k, v in diffs.items()}
co, cn = old.pred.values == y, new.pred.values == y
paired["only_new_correct"] = int((cn & ~co).sum()); paired["only_old_correct"] = int((co & ~cn).sum()); paired["both_wrong"] = int((~co & ~cn).sum())
json.dump(dict(old=mo, new=mn, paired=paired, n=int(len(y))), open(R / "results_for_paper/fbptat/compare.json", "w"), indent=1)

# 1 training curves
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
for k in range(5):
    for tag, ls, col in (("fbptt", "-", C_OLD), ("bptt", "--", "#777")):
        L = pd.read_json(R / f"results_for_paper/fbptat/fold{k}_train_log_{tag}.jsonl", lines=True)
        lab = {"fbptt": "FBPTT", "bptt": "BPTT"}[tag] if k == 0 else None
        ax[0].plot(L.epoch + 1, L.train_loss, ls, color=col, alpha=.8, label=lab); ax[1].plot(L.epoch + 1, L.val_macro_f1, ls, color=col, alpha=.8, label=lab)
ax[0].set(xlabel="epoch", ylabel="training loss", title="(a) training loss"); ax[1].set(xlabel="epoch", ylabel="validation macro-F1", title="(b) validation macro-F1"); ax[0].legend(frameon=False)
ax[2].bar(np.arange(5) - .2, mo["fold_ba"], .4, color=C_OLD, label="FBPTT (first iteration)"); ax[2].bar(np.arange(5) + .2, mn["fold_ba"], .4, color=C_NEW, label="Attention model (main)")
ax[2].set(xticks=range(5), xlabel="test fold", ylabel="balanced accuracy", ylim=(.7, 1.1), title="(c) per fold"); ax[2].legend(frameon=False, loc="upper left", fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(OUT / "FB-CURVES.png"); plt.close(fig)

# 2 confusion matrices
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, m, t in zip(ax, (mo, mn), ("(a) FBPTT (first iteration)", "(b) Attention model (main)")):
    c = np.array(m["confusion"]); r = c / c.sum(1, keepdims=True); a.imshow(r, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4): a.text(j, i, f"{c[i, j]}\n{100 * r[i, j]:.0f}%", ha="center", va="center", color="white" if r[i, j] > .5 else "black", fontsize=8)
    a.set(xticks=range(4), yticks=range(4), xticklabels=CLS, yticklabels=CLS, xlabel="predicted", ylabel="true", title=t)
fig.tight_layout(); fig.savefig(OUT / "FB-CM.png"); plt.close(fig)

# 3 ROC, 4 recall, 5 reliability
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8))
for c, col in zip(range(4), ["#4C78A8", "#59A14F", "#E15759", "#B07AA1"]):
    for p, ls in ((po, "--"), (pn, "-")):
        f, t, _ = roc_curve(y == c, p[:, c]); ax[0].plot(f, t, ls, color=col, lw=1.3, label=CLS[c] if p is pn else None)
ax[0].plot([], [], "--", color="k", label="FBPTT (dashed)"); ax[0].plot([], [], "-", color="k", label="attention (solid)")
ax[0].set(xlabel="false positive rate", ylabel="true positive rate", title="(a) one-vs-rest ROC"); ax[0].legend(frameon=False, fontsize=7, loc="lower right")
w = .38; ax[1].bar(np.arange(4) - w / 2, mo["recall"], w, color=C_OLD, label="FBPTT"); ax[1].bar(np.arange(4) + w / 2, mn["recall"], w, color=C_NEW, label="attention")
ax[1].set(xticks=range(4), xticklabels=CLS, ylim=(0, 1.2), ylabel="recall", title="(b) recall per class"); ax[1].legend(frameon=False, loc="upper left", ncol=2)
for p, col, lab in ((po, C_OLD, "FBPTT"), (pn, C_NEW, "attention")):
    conf, ok = p.max(1), p.argmax(1) == y; b = np.linspace(.25, 1, 7); xs, ys = [], []
    for lo, hi in zip(b[:-1], b[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 10: xs.append(conf[m].mean()); ys.append(ok[m].mean())
    ax[2].plot(xs, ys, "o-", color=col, label=f"{lab} (ECE {ece(p, y):.3f})")
ax[2].plot([.25, 1], [.25, 1], ":", color="#999"); ax[2].set(xlabel="confidence", ylabel="accuracy", title="(c) reliability"); ax[2].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "FB-ROC-RECALL-CAL.png"); plt.close(fig)
print(json.dumps({k: {x: (round(v, 4) if isinstance(v, float) else v) for x, v in m.items() if x != "confusion"} for k, m in (("old", mo), ("new", mn))}, indent=1)); print(paired)
