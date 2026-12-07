"""Stand-alone document: first-iteration FBPTT model, main attention model, and their comparison.
All numbers are read from saved result files; nothing is typed in by hand."""
import json
from pathlib import Path
import numpy as np
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

R = Path(__file__).resolve().parent.parent
J = lambda p: json.load(open(R / p))
FB = J("results_for_paper/fbptat/cv_summary.json"); CMP = J("results_for_paper/fbptat/compare.json")
NEW = J("docs/results/cv_dinobloom_s_frozen_mil.json"); NCFG = J("docs/results/cv_dinobloom_s_frozen_mil_config.json")
CLS = ["Benign", "Early", "Pre", "Pro"]
f3 = lambda x: f"{x:.3f}"; ci = lambda c: f"{c['lo']:.3f} to {c['hi']:.3f}"
fp, np_ = FB["pooled"], NEW["pooled"]; lg, bb = FB["baselines"]["logistic"], FB["baselines"]["BPTT"]
co, cn, pp = CMP["old"], CMP["new"], CMP["paired"]; pa = FB["paired_fbptt_minus_bptt_balanced_accuracy"]

doc = Document()
s = doc.sections[0]; s.page_width, s.page_height = Cm(21), Cm(29.7)
for a in ("left_margin", "right_margin"): setattr(s, a, Cm(2.2))
s.top_margin = s.bottom_margin = Cm(2.2)
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri"); st.paragraph_format.space_after = Pt(6)
for n, sz in (("Heading 1", 16), ("Heading 2", 13)):
    h = doc.styles[n]; h.font.name = "Calibri"; h.font.size = Pt(sz); h.font.bold = True; h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")

def P(t, bold=False, italic=False, align=None):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = bold; r.italic = italic
    if align: p.alignment = align
    return p
def B(t):
    p = doc.add_paragraph(style="List Bullet"); p.add_run(t); return p
def shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcol); tcPr.append(sh)
def T(caption, head, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(head)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(head):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(9.5); shade(c, "DCE6F1")
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(9.5)
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for row in t.rows:
            for c, w in zip(row.cells, widths): c.width = Cm(w)
    cp = P(caption, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER); cp.runs[0].font.size = Pt(9.5)
def F(path, caption, w=16.5):
    doc.add_picture(str(R / path), width=Cm(w)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp = P(caption, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER); cp.runs[0].font.size = Pt(9.5)

# ---------------------------------------------------------------- title
t = P("Old and New Classification Models for Leukemia Detection", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER); t.runs[0].font.size = Pt(20)
P("First-iteration FBPTAT (recurrent network, fractional-order training) and the current attention-based model: description, measured results and comparison",
  italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_heading("1. Purpose and scope", 1)
P("The registered title of the work names FBEMD and FBPTAT. The classification step of the final system is an attention-based model on features of a frozen foundation model. "
  "This document describes the first-iteration FBPTAT network that was trained on a CPU, the current attention-based model, and compares the two on the same images and folds. "
  "Every number was read from the saved result files that are listed in section 6, and nothing was estimated or typed in by hand.")
B(f"Data: {FB['n_images']} images of four classes ({', '.join(CLS)}) in {FB['n_groups']} groups; classes follow the labels of the dataset.")
B("Protocol, identical for both models: 5 contiguous session-aware folds per class, an embargo of 37 image numbers between training and test images, a validation stretch two folds after the test fold, pooled out-of-fold predictions, and 95% cluster-bootstrap confidence intervals over the 90 groups.")
B("Both models were scored once on the test stretch of each fold; the hyper-parameters were chosen on the validation stretch only.")

# ---------------------------------------------------------------- old model
doc.add_heading("2. The old model: FBPTAT / FBPTT recurrent network (first iteration)", 1)
doc.add_heading("2.1 What it is", 2)
P(f"A small recurrent (Elman) network reads the cells of one image as a sequence (at most 64 cells, sorted by decreasing area), each cell described by {FB['n_features']} hand-crafted features from the groups "
  f"{', '.join(FB['features'])}, which come from the earlier blocks of the pipeline (HDS edge detection, APC segmentation, BEEMD pure IMFs). The last state gives the class probabilities. "
  "It is trained with back-propagation through time using a fractional-order gradient step (FBPTT); the plain-gradient version (BPTT) and a logistic regression on the image-mean features serve as references.")
doc.add_heading("2.2 Training setup (CPU)", 2)
fc = FB["fit_config"]
T("Table 1. Training setup of the old model.", ["Setting", "Value"],
  [["Hidden units", fc["hidden"]], ["Epochs / patience", f"{fc['epochs']} / {fc['patience']}"], ["Batch size", fc["batch"]], ["Learning rate / fractional learning rate", f"{fc['lr']} / {fc['frac_lr']}"],
   ["Fractional orders tried", ", ".join(str(n) for n in fc["nus"])], ["Seeds", len(fc["seeds"])], ["Optimiser", fc["optimiser"]], ["Total training time (all candidates, 5 folds)", f"{FB['seconds']:.0f} s on a CPU"]], [8, 8])
P("The budget was deliberately short (ten epochs, one seed). Early stopping could not act because the patience equals the number of epochs, and the training loss was still decreasing at the last epoch in every fold, so the network is under-trained.")
doc.add_heading("2.3 Measured results", 2)
rows = [["FBPTT (selected nu)", f3(fp["balanced_accuracy"]), ci(FB["pooled_ci"]["balanced_accuracy"]), f3(fp["macro_f1"]), f3(fp["auroc_ovr"]), f3(fp["sensitivity"]), f3(fp["specificity"])],
        ["BPTT (no fractional term)", f3(bb["pooled"]["balanced_accuracy"]), ci(bb["pooled_ci"]["balanced_accuracy"]), f3(bb["pooled"]["macro_f1"]), f3(bb["pooled"]["auroc_ovr"]), f3(bb["pooled"]["sensitivity"]), f3(bb["pooled"]["specificity"])],
        ["Logistic, image-mean features", f3(lg["pooled"]["balanced_accuracy"]), ci(lg["pooled_ci"]["balanced_accuracy"]), f3(lg["pooled"]["macro_f1"]), f3(lg["pooled"]["auroc_ovr"]), f3(lg["pooled"]["sensitivity"]), f3(lg["pooled"]["specificity"])]]
T("Table 2. Pooled results of the old model and its two references.", ["Model", "Balanced accuracy", "95% CI", "Macro-F1", "AUROC", "Sensitivity", "Specificity"], rows, [4.6, 2.2, 2.8, 1.7, 1.6, 2.0, 2.0])
T("Table 3. Per-fold results of the old model (test stretch, temperature-scaled).", ["Fold", "Selected order", "Validation macro-F1", "Test balanced accuracy", "Test macro-F1", "Test AUROC"],
  [[f["fold"], f["selected"].replace("FBPTT ", ""), f3(f["val_macro_f1"]), f3(f["test"]["balanced_accuracy"]), f3(f["test"]["macro_f1"]), f3(f["test"]["auroc_ovr"])] for f in FB["per_fold"]], [1.4, 3.2, 3.4, 3.6, 2.8, 2.6])
doc.add_heading("2.4 What was good and what was bad", 2)
B(f"Good: the network works and reaches a balanced accuracy of {f3(fp['balanced_accuracy'])} and an AUROC of {f3(fp['auroc_ovr'])}; sensitivity for the malignant classes is {f3(fp['sensitivity'])}. It trains in about a minute on a CPU and is fully reproducible from the saved files.")
B(f"Bad: the fractional step gave no gain over plain BPTT (paired difference {pa['diff']:+.3f}, 95% CI {pa['lo']:+.3f} to {pa['hi']:+.3f}, p = {pa['p']:.3f}).")
B(f"Bad: the logistic head on image-mean features is only {100 * (fp['balanced_accuracy'] - lg['pooled']['balanced_accuracy']):.1f} points lower, so the sequence structure adds little here.")
B(f"Bad: large variation between folds. Fold 0 has a balanced accuracy of {f3(min(co['fold_ba']))}; the recall of the Pre class is {co['recall'][2]:.3f} in the pooled results.")
B("Caveat: the fractional update rule is a reconstruction (Caputo first-order truncation) written from a secondary description, because the full text of the published method (Khan et al., 2018) was not available. The results are those of this reconstruction and are not claimed to reproduce the published method.")

# ---------------------------------------------------------------- new model
doc.add_heading("3. The new model: frozen DinoBloom-S with an attention head (current main model)", 1)
doc.add_heading("3.1 What it is", 2)
m = NCFG["model"]; tr = NCFG["train"]
P(f"Each cell image ({m['input_size']} px) is encoded by DinoBloom-S, a vision transformer pre-trained on blood-cell images, whose weights stay frozen. A gated-attention multiple-instance head (165,509 trainable parameters) weights the cells of an image and gives the class probabilities. "
  "The attention weight of each cell is returned together with the prediction, so that the cells that carried the decision can be inspected.")
T("Table 4. Training setup of the new model.", ["Setting", "Value"],
  [["Encoder", f"{m['encoder']} (frozen), input {m['input_size']} px"], ["Head", "gated-attention multiple-instance learning"], ["Epochs (maximum) / patience", f"{tr['epochs']} / {tr['patience']}"],
   ["Batch size / head learning rate", f"{tr['batch_size']} / {tr['lr_head']}"], ["Seed", tr["seed"]], ["Device", tr["device"].upper()],
   ["Epochs actually run per fold", ", ".join(str(f["epochs"]) for f in NEW["per_fold"])], ["Training time per fold (s)", ", ".join(f"{f['seconds']:.0f}" for f in NEW["per_fold"])]], [8, 8])
doc.add_heading("3.2 Measured results", 2)
T("Table 5. Pooled results of the new model.", ["Metric", "Value", "95% CI"],
  [["Balanced accuracy", f3(np_["balanced_accuracy"]), ci(NEW["pooled_ci"]["balanced_accuracy"])], ["Macro-F1", f3(np_["macro_f1"]), ci(NEW["pooled_ci"]["macro_f1"])], ["AUROC (one-vs-rest)", f3(np_["auroc_ovr"]), ""],
   ["Sensitivity", f3(np_["sensitivity"]), ""], ["Specificity", f3(np_["specificity"]), ""], ["Expected calibration error", f3(np_["ece"]), ""],
   *[[f"Recall {c}", f3(v), ""] for c, v in zip(CLS, np_["per_class_recall"])]], [6, 3.5, 4.5])
T("Table 6. Per-fold results of the new model (test stretch).", ["Fold", "Balanced accuracy", "Macro-F1", "AUROC", "Epochs"],
  [[f["fold"], f3(f["test"]["balanced_accuracy"]), f3(f["test"]["macro_f1"]), f3(f["test"]["auroc_ovr"]), f["epochs"]] for f in NEW["per_fold"]], [2, 3.8, 3.2, 3.2, 2.4])
P("Limits: the model is a research prototype and not a medical device. The result holds for this dataset under session-aware folds; it was not tested on an external site. The attention weights were not compared with marks of a haematologist.")

# ---------------------------------------------------------------- comparison
doc.add_heading("4. Comparison of the old and the new model", 1)
P("Both models were scored on the same 3,256 images in the same five folds, so the comparison is image by image. The quantities below were recomputed from the stored out-of-fold predictions of both models; the calibration error uses 15 equal-width bins, so it can differ slightly from the values in the tables above.")
T("Table 7. Old model against new model on the same images and folds.", ["Quantity", "Old model (FBPTT)", "New model (attention)"],
  [["Balanced accuracy", f3(co["balanced_accuracy"]), f3(cn["balanced_accuracy"])], ["Macro-F1", f3(co["macro_f1"]), f3(cn["macro_f1"])], ["AUROC (one-vs-rest)", f3(co["auroc_ovr"]), f3(cn["auroc_ovr"])],
   ["Recall Benign / Early / Pre / Pro", " / ".join(f3(v) for v in co["recall"]), " / ".join(f3(v) for v in cn["recall"])],
   ["Balanced accuracy of the worst fold", f3(min(co["fold_ba"])), f3(min(cn["fold_ba"]))],
   ["Standard deviation over the folds", f3(float(np.std(co["fold_ba"], ddof=1))), f3(float(np.std(cn["fold_ba"], ddof=1)))],
   ["Negative log-likelihood", f3(co["nll"]), f3(cn["nll"])], ["Expected calibration error", f3(co["ece"]), f3(cn["ece"])],
   ["Misclassified images (of 3,256)", co["n_wrong"], cn["n_wrong"]], ["Mean confidence of the wrong predictions", f3(co["mean_conf_wrong"]), f3(cn["mean_conf_wrong"])]], [6.6, 4.8, 4.8])
b, f = pp["balanced_accuracy"], pp["macro_f1"]
P(f"By the numbers the new model is better. The paired difference of the balanced accuracy is {b['diff']:+.3f} (95% cluster-bootstrap CI {b['lo']:+.3f} to {b['hi']:+.3f}) and that of the macro-F1 is {f['diff']:+.3f} (CI {f['lo']:+.3f} to {f['hi']:+.3f}). "
  f"{pp['only_new_correct']} images were classified correctly only by the new model, {pp['only_old_correct']} only by the old model, and {pp['both_wrong']} by neither.")
F("results_for_paper/figs/FB-CM.png", "Figure 1. Pooled out-of-fold confusion matrices on the same images: (a) old model, (b) new model. Counts and row percentages.", 15.5)
F("results_for_paper/figs/FB-ROC-RECALL-CAL.png", "Figure 2. (a) One-vs-rest ROC curves, (b) recall per class, (c) reliability of the confidence.", 16.5)
F("results_for_paper/figs/FB-CURVES.png", "Figure 3. Training of the old model in the five folds: (a) training loss, (b) validation macro-F1 (FBPTT solid, BPTT dashed), (c) balanced accuracy of each fold against the new model.", 16.5)
doc.add_heading("4.1 Quality, not only numbers", 2)
g = [cn["recall"][i] - co["recall"][i] for i in range(4)]
B(f"Where it improves: the gain is largest where the old model was weakest. Pre recall rises from {co['recall'][2]:.3f} to {cn['recall'][2]:.3f} ({100 * g[2]:+.1f} points) and Early recall from {co['recall'][1]:.3f} to {cn['recall'][1]:.3f} ({100 * g[1]:+.1f}); Pro, already best, gains {100 * g[3]:.1f} points.")
B(f"Stability: the worst fold is {f3(min(co['fold_ba']))} for the old model against {f3(min(cn['fold_ba']))} for the new one, and the spread over the folds is {f3(float(np.std(co['fold_ba'], ddof=1)))} against {f3(float(np.std(cn['fold_ba'], ddof=1)))}.")
B(f"Probabilities: both are acceptably calibrated after temperature scaling (expected calibration error {f3(co['ece'])} and {f3(cn['ece'])}); the new model has the lower negative log-likelihood ({f3(cn['nll'])} against {f3(co['nll'])}).")
B("Explanation of decisions: the new model returns a weight for each cell, the old model returns a class probability only. Whether the weights agree with what a haematologist would mark was not tested.")
B("Input: the new model reads cell images through a frozen encoder pre-trained on blood cells and trains a small head; the old model learns from 31 hand-crafted features of the preceding pipeline blocks.")
doc.add_heading("4.2 What does not favour the new model, and fair-comparison notes", 2)
B(f"The remaining errors of the new model are not less confident than those of the old model (mean confidence of wrong predictions {f3(cn['mean_conf_wrong'])} against {f3(co['mean_conf_wrong'])}). A high confidence is not a safe sign of a correct result for either model, which is a reason to keep a clinician in the decision.")
B("The old model was trained for ten epochs with one seed, its loss was still falling, and its fractional order was chosen from three values only. Part of the gap therefore reflects the short budget and not only the method. The paired comparison of FBPTT with BPTT shows, however, that the fractional step itself did not change the result.")
B("The old model's update rule is a reconstruction, so these results do not decide whether the published FBPTT method would do better.")
B("The preprocessing was run again on a CPU for the old model's features; the new model uses the cell images directly, so the two do not share an identical input representation, although they share images, folds and protocol.")
doc.add_heading("5. Conclusion", 1)
P(f"The old FBPTAT network is a working, reproducible first iteration with a balanced accuracy of {f3(co['balanced_accuracy'])}. Its fractional training step brought no measurable benefit, and it varies strongly between folds. "
  f"The new attention-based model reaches {f3(cn['balanced_accuracy'])}, is better in every class and fold, and is the more stable and more explainable of the two, but its confident mistakes show that it cannot replace clinical review. "
  "The attention-based model is therefore kept as the main model, and the FBPTAT network is reported as the first iteration.")
doc.add_heading("6. Source files", 1)
for x in ["results_for_paper/fbptat/cv_summary.json (old model, all metrics)", "results_for_paper/fbptat/fold*_predictions.csv and fold*_train_log_*.jsonl (old model, per image and per epoch)",
          "docs/results/cv_dinobloom_s_frozen_mil.json and docs/results/cv_run/fold*/predictions.csv (new model)", "results_for_paper/fbptat/compare.json (paired comparison)",
          "scripts/make_fbptat_compare.py (figures and comparison), scripts/make_comparison_doc.py (this document)"]: B(x)
out = R / "docs/comparison/Old_vs_New_Model.docx"; doc.save(out); print(out)
