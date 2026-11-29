"""New charts of the thesis, drawn from the result files (docs/results, runs, results_for_paper).
Run from anywhere:  python thesis/scripts/make_charts.py   (writes thesis/figures/c_*.png)"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "thesis" / "figures"
OUT.mkdir(exist_ok=True)
J = lambda p: json.loads((ROOT / p).read_text())  # noqa: E731
BLUE, ORANGE, GREY, RED, GREEN = "#1f4e8c", "#d9822b", "#8a94a3", "#b23a48", "#2e8b57"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#444", "axes.labelcolor": "#222", "xtick.color": "#333", "ytick.color": "#333"})
CLS = ["Benign", "Early", "Pre", "Pro"]

# ---- c_dataset: composition (docs/results/dataset_stats.json)
ds = J("docs/results/dataset_stats.json")["per_class"]
n_img = [ds[k]["images"] for k in CLS]
cells = [ds[k]["cells_per_image_mean"] for k in CLS]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
b = ax[0].bar(CLS, n_img, color=BLUE)
ax[0].set_ylabel("images"); ax[0].set_title("(a) Images per class", fontsize=9.5)
for r, v in zip(b, n_img):
    ax[0].text(r.get_x() + r.get_width() / 2, v + 12, str(v), ha="center", fontsize=8.5)
b = ax[1].bar(CLS, cells, color=ORANGE)
ax[1].set_ylabel("cells found per image (mean)"); ax[1].set_title("(b) Cells per image", fontsize=9.5)
for r, v in zip(b, cells):
    ax[1].text(r.get_x() + r.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=8.5)
plt.tight_layout(); plt.savefig(OUT / "c_dataset.png", dpi=200); plt.close()

# ---- c_audit: shortcut audit (docs/results/audit_full_dataset.json)
au = J("docs/results/audit_full_dataset.json")["results"]
short = {"background colour, raw image (3 numbers)": "Background colour, raw image",
         "background colour, after stain normalisation (3 numbers)": "Background colour, after stain normalisation",
         "scale-bar corner patch, raw image": "Scale-bar corner patch, raw image",
         "background colour of rgb_clean (sanity: constant)": "Background colour after neutralisation",
         "corner patch of rgb_clean (sanity: constant)": "Corner patch after neutralisation",
         "mean cell colour, stain-normalised (3 numbers)": "Mean cell colour, stain-normalised",
         "mean cell colour, white-balanced rgb_clean (3 numbers)": "Mean cell colour, white-balanced",
         "density (n_cells, wbc_area_frac)": "Cell count and cell area fraction",
         "cell shape": "Cell shape features", "cell texture (GLCM, entropy)": "Cell texture features", "cell colour": "Cell colour features",
         "shape + texture (no colour, no density)": "Shape and texture (no colour)", "ALL aggregated features": "All hand-made features"}
col = {"acquisition": RED, "after shortcut removal": GREEN, "residual": ORANGE, "tabular baseline": BLUE}
lab = {"acquisition": "Acquisition cues (before removal)", "after shortcut removal": "After shortcut removal",
       "residual": "Colour left in the cells", "tabular baseline": "Hand-made cell features"}
order = [r for g in col for r in au if r["group"] == g]
fig, ax = plt.subplots(figsize=(7.2, 4.7))
y = np.arange(len(order))[::-1]
ax.barh(y, [r["balanced_accuracy"] for r in order], color=[col[r["group"]] for r in order], height=0.68)
ax.set_yticks(y); ax.set_yticklabels([short.get(r["probe"], r["probe"]) for r in order], fontsize=8.3)
for yy, r in zip(y, order):
    ax.text(r["balanced_accuracy"] + 0.008, yy, f'{r["balanced_accuracy"]:.3f}', va="center", fontsize=8.3)
ax.axvline(0.25, color="#555", ls="--", lw=1)
ax.text(0.252, y.max() + 0.75, "chance = 0.25", fontsize=8, color="#555")
ax.set_xlim(0, 1.0); ax.set_xlabel("balanced accuracy (four classes)")
ax.legend(handles=[Patch(color=col[k], label=lab[k]) for k in col], fontsize=7.8, loc="upper center",
          bbox_to_anchor=(0.45, -0.13), ncol=2, frameon=False)
plt.tight_layout(); plt.savefig(OUT / "c_audit.png", dpi=200); plt.close()

# ---- c_stage_ablation: hand-made feature groups (docs/results/stage_ablation.json)
sa = J("docs/results/stage_ablation.json")["rows"]
names = {"shape (morphological)": "Shape", "texture (GLCM, entropy)": "Texture", "APC response layer": "APC layer",
         "LoG response layer": "LoG layer", "HDS edge indicator": "HDS edge indicator",
         "pure-IMF layer (BEEMD)": "Pure-IMF layer (BEEMD)", "IMF energies (BEEMD)": "IMF energies (BEEMD)",
         "shape + texture": "Shape + texture", "shape + texture + APC + LoG": "+ APC + LoG",
         "shape + texture + APC + LoG + HDS edge": "+ HDS edge",
         "... + pure-IMF layer and IMF energies": "+ pure-IMF and IMF energies"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
for a, rs, c, t in [(ax[0], sa[:7], GREY, "(a) Each group alone"), (ax[1], sa[7:], BLUE, "(b) Groups added step by step")]:
    yy = np.arange(len(rs))[::-1]
    a.barh(yy, [r["balanced_accuracy"] for r in rs], color=c, height=0.65)
    a.set_yticks(yy); a.set_yticklabels([names[r["variant"]] for r in rs], fontsize=8)
    for y_, r in zip(yy, rs):
        a.text(r["balanced_accuracy"] + 0.01, y_, f'{r["balanced_accuracy"]:.3f}', va="center", fontsize=8)
    a.axvline(0.25, color="#555", ls="--", lw=1); a.set_xlim(0, 1.0); a.set_title(t, fontsize=9.5); a.set_xlabel("balanced accuracy")
plt.tight_layout(); plt.savefig(OUT / "c_stage_ablation.png", dpi=200); plt.close()

# ---- c_models: frozen headline vs LoRA g01
fz = J("docs/results/cv_dinobloom_s_frozen_mil.json")
lo = J("results_for_paper/g01_lora_dinobloom_s/cv_summary.json")
fz_f = [f["test"]["balanced_accuracy"] for f in fz["per_fold"]]
lo_f = [f["test"]["balanced_accuracy"] for f in lo["per_fold"]]
fz_c = fz["pooled"]["per_class_recall"]
lo_c = lo["pooled"]["per_class_recall"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
x = np.arange(4); w = 0.38
ax[0].bar(x - w / 2, fz_c, w, color=BLUE, label="Frozen encoder (headline)")
ax[0].bar(x + w / 2, lo_c, w, color=ORANGE, label="LoRA fine-tuned (g01)")
ax[0].set_xticks(x); ax[0].set_xticklabels(CLS); ax[0].set_ylim(0.8, 1.0); ax[0].set_ylabel("recall"); ax[0].set_title("(a) Recall per class", fontsize=9.5)
for i, (a_, b_) in enumerate(zip(fz_c, lo_c)):
    ax[0].text(i - w / 2, a_ + 0.002, f"{a_:.2f}", ha="center", fontsize=7.5)
    ax[0].text(i + w / 2, b_ + 0.002, f"{b_:.2f}", ha="center", fontsize=7.5)
h_, l_ = ax[0].get_legend_handles_labels()
x = np.arange(5)
ax[1].bar(x - w / 2, fz_f, w, color=BLUE); ax[1].bar(x + w / 2, lo_f, w, color=ORANGE)
ax[1].set_xticks(x); ax[1].set_xticklabels([f"fold {i + 1}" for i in x]); ax[1].set_ylim(0.8, 1.0)
ax[1].set_ylabel("balanced accuracy"); ax[1].set_title("(b) Balanced accuracy per fold", fontsize=9.5)
fig.legend(h_, l_, loc="lower center", ncol=2, fontsize=8, frameon=False)
plt.tight_layout(rect=(0, 0.07, 1, 1)); plt.savefig(OUT / "c_models.png", dpi=200); plt.close()

# ---- c_timing: seconds per image per stage (docs/results/stage_examples.json)
se = J("docs/results/stage_examples.json")["seconds_per_image"]
lbl = {"stain": "Stain normalisation", "bilateral": "Bilateral denoising", "hds": "HDS", "beemd": "BEEMD and pure-IMF selection",
       "segment+features+layers": "Segmentation, features, APC and LoG"}
ms = {k: v * 1000 for k, v in se.items()}
tot = sum(ms.values())
fig, ax = plt.subplots(figsize=(7.2, 2.5))
ks = list(ms)[::-1]
bars = ax.barh([lbl[k] for k in ks], [ms[k] for k in ks], color=[ORANGE if k == "beemd" else BLUE for k in ks], height=0.62)
for b_, k in zip(bars, ks):
    ax.text(ms[k] + 8, b_.get_y() + b_.get_height() / 2, f"{ms[k]:.1f} ms ({100 * ms[k] / tot:.0f}%)", va="center", fontsize=8.3)
ax.set_xlim(0, 950); ax.set_xlabel(f"time per image on a CPU in milliseconds (total {tot:.0f} ms)")
plt.tight_layout(); plt.savefig(OUT / "c_timing.png", dpi=200); plt.close()
print("charts written to", OUT)
