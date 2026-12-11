"""Chapter 7: attention-based classification of frozen foundation-model features and session-aware detection (blocks 5 and 6)."""
from core import CITATION_NEEDED as CN, chapter
import json
import math

import numpy as np

from data import MODELCARD, GUIDEMO, load, ABL, CELLS, CL, CURVE, CV, CVCFG, DS, EMB, FB, FOLD, G01, G01CFG, LEAK, TEST, XAI, ci, f1, f2, f3, pct

FIG = "paper/figures/"
THS = "thesis/figures/"
RES = "results_for_paper/figs/"


@chapter(7, "Attention-Based Classification and Session-Aware Detection")
def ch7(d):
    pool, pci = CV["pooled"], CV["pooled_ci"]
    cm = pool["confusion"]
    pf = CV["per_fold"]
    n_img = CV["n_images"]
    errors = sum(cm[i][j] for i in range(4) for j in range(4) if i != j)
    recall = pool["per_class_recall"]
    prec = [cm[c][c] / sum(cm[r][c] for r in range(4)) for c in range(4)]
    A, B, C = LEAK["A_schemes"], LEAK["B_random_block_purge"], LEAK["C_contiguous_gap"]
    ab = {x["variant"][0]: x for x in ABL["rows"]}
    secs = sum(p["seconds"] for p in pf)
    g_pool = G01["pooled"]
    g_fold = [p["test"]["balanced_accuracy"] for p in G01["per_fold"]]
    f_fold = [p["test"]["balanced_accuracy"] for p in pf]
    cal_mean = sum(f["test_calibrated"]["ece"] for f in FOLD) / 5
    temps = [f["temperature"] for f in FOLD]
    per_fold_min = ", ".join("%.1f" % (p["seconds"] / 60) for p in pf)
    final_loss = sum(f["history"][-1]["train_loss"] for f in FOLD) / 5
    eps = 0.1
    floor = -((1 - eps + eps / 4) * math.log(1 - eps + eps / 4) + 3 * (eps / 4) * math.log(eps / 4))

    # ------------------------------------------------------------------ 7.1
    d.sec("Overview and related work")
    d.p("The final blocks of the system turn the isolated cell crops into a decision for the image. Training a deep network from scratch on a few thousand images is unreliable, so transfer learning "
        "from a source task is the usual way to obtain good features [@pan2010]. How well features transfer depends on the architecture and on the source data [@kornblith2019]. Vision transformers "
        "[@dosovitskiy2021] trained by self-supervision [@caron2021; @oquab2024] provide general features without labels, and DinoBloom continues such training on a large collection of "
        "single-cell images from hematology [@koch2024]. The simplest reproducible use of such a model is to keep it frozen, compute one embedding per cell and train a small head on top.")
    d.p("An image of a smear contains several cells but has only one label, which is a multiple-instance problem. Attention-based pooling weights the instances and forms an image-level representation "
        "whose size does not depend on the number of instances [@ilse2018]. Low-rank adaptation (LoRA) allows the encoder itself to be adapted with few additional parameters [@hu2022]. "
        "The proposal of this project names a recurrent network trained by fractional-order back-propagation through time (FBPTAT) as the classifier. "
        "Elman recurrent networks [@elman1990] are trained by back-propagation through time [@werbos1990], and a fractional gradient-based learning algorithm for such networks was proposed in [@khan2018].")
    d.p("The reliability of the reported accuracy depends as much on the evaluation as on the model. Data leakage is a documented cause of overoptimistic results in machine-learning-based science "
        "[@kapoor2023], and failures of evaluation are common in medical imaging [@varoquaux2022; @roberts2021]. Classifiers can rely on shortcuts that correlate with the label in a dataset but have no "
        "relation to the disease [@geirhos2020; @degrave2021]. Blocked cross-validation is the recognised remedy where observations are dependent [@roberts2017], and a leakage-aware benchmark has "
        "been reported for leukemia detection [@albzour2026]. For the dataset used here, no patient identifiers are available, so the group structure has to be inferred.")
    d.p("In this chapter, we report an attention-based classifier on frozen DinoBloom-S features of isolated cells, evaluated with contiguous session-aware folds that carry an embargo, together with a shortcut audit, "
        "a calibration of the output probabilities and a comparison with an adapted encoder. A recurrent network of the FBPTAT type is reported as the first iteration of the classifier: it was trained on a CPU with a short budget on hand-made cell features, and its images, results and desktop application are given in separate sections and compared with the main model. The attention-based classifier is the current iteration and the main model of the work.")

    # ------------------------------------------------------------------ 7.2
    d.sub("Iterations of the classification block")
    d.p("The classification block of Figure {F:blocks} was realised in two forms, and both are reported with their own results. The first iteration is the recurrent network of the project proposal, trained with Fractional Back-Propagation Through Time (FBPTT) on a CPU with a short budget, on 31 hand-made features of every cell. "
        "It works, but it has measurable weaknesses, which are described with its images and tables in the section on the first-iteration recurrent model: a weak Pre class, a large spread between the folds, a result that does not depend on the fractional step, and no explanation of its decisions. "
        "The current iteration, the main model of this work, replaces the hand-made features by the embeddings of a frozen encoder that was pre-trained on blood-cell images, and replaces the sequence of cells by attention over the cells. Table {T:iterations} places the models side by side under the same folds. "
        "The order of the table is the order of presentation, from the simpler model to the current one; the table does not state when each model was trained.")
    d.tab("iterations", "Iterations of the classification block under the same five contiguous folds (embargo 37); out-of-fold predictions of every image, 95% cluster-bootstrap confidence intervals over groups.",
          ["Iteration", "Input", "Training", "Balanced accuracy", "95% confidence interval", "Macro-F1", "Area under the ROC curve"],
          [["First: recurrent network (FBPTT)", "31 hand-made features per cell", f"CPU, {FB['fit_config']['epochs']} epochs, one seed, {FB['seconds']:.0f} s in total", f3(FB["pooled"]["balanced_accuracy"]), ci(FB["pooled_ci"]["balanced_accuracy"]), f3(FB["pooled"]["macro_f1"]), f3(FB["pooled"]["auroc_ovr"])],
           ["Current (main): frozen DinoBloom-S, attention head", "cell crops, frozen 384-dimensional embeddings", f"CPU, up to 30 epochs per fold, {secs / 60:.0f} min in total", f3(pool["balanced_accuracy"]), ci(pci["balanced_accuracy"]), f3(pool["macro_f1"]), f3(pool["auroc_ovr"])],
           ["Variant: low-rank adaptation of the encoder (g01)", "cell crops, adapted encoder", f"GPU, {sum(q['seconds'] for q in G01['per_fold']) / 60:.0f} min in total", f3(g_pool["balanced_accuracy"]), ci(G01["pooled_ci"]["balanced_accuracy"]), f3(g_pool["macro_f1"]), f3(g_pool["auroc_ovr"])]],
          widths=[3.3, 2.7, 2.7, 1.8, 2.1, 1.5, 2.1], align=["left", "left", "left"] + ["center"] * 4,
          src=["results_for_paper/fbptat/cv_summary.json", "docs/results/cv_dinobloom_s_frozen_mil.json", "results_for_paper/g01_lora_dinobloom_s/cv_summary.json"])

    d.sec("Design and operation")
    d.sub("Session groups and folds")
    d.p("The images of each class are numbered in the order of capture. Images with adjacent numbers have more similar backgrounds than random pairs of the same class (Chapter 3), so they probably originate from the same slide "
        "or session. The images of each class are sorted by number and cut into five consecutive stretches. Fold *k* uses the *k*-th stretch of every class as the test set and the stretch two positions later as the validation set. "
        "Training images that are too close to a held-out image are removed, as given in Equation {E:embargo}.")
    d.eq("embargo", r"\text{remove training image } i \iff \exists\, j\in\mathcal{H}_c:\ |n_i-n_j|\le \delta,\qquad \delta=37")
    d.p("where *n*~i~ is the capture number of image *i*, 𝓗~c~ is the set of test and validation images of the same class *c* and δ is the embargo. Duplicate files are kept in the same group. "
        f"Blocks of 37 consecutive numbers form {CV['n_groups']} groups, which serve as the units of the bootstrap. The sizes of the sets are given in Table {{T:folds}}.")
    d.tab("folds", "Number of images in the training, validation and test sets of each fold of the headline model.",
          ["Fold", "Training", "Validation", "Test"],
          [[str(p["fold"] + 1), str(p["split"]["n_train_images"]), str(p["split"]["n_val_images"]), str(p["split"]["n_test_images"])] for p in pf],
          widths=[1, 1.4, 1.4, 1.4], align=["center"] * 4, src=["docs/results/cv_dinobloom_s_frozen_mil.json"])
    d.sub("Classifier")
    d.p("Each cell crop of 112 × 112 pixels is normalised with the ImageNet mean and standard deviation inside the encoder and converted by the frozen DinoBloom-S encoder, a vision transformer with a patch size of 14 pixels, "
        "into an embedding **h**~k~ of 384 numbers. The embeddings are computed once and stored. The head projects each embedding to 256 hidden units and weights the cells by gated attention, as given in Equation {E:attn}.")
    d.eq("attn", r"\begin{aligned}z_k&=\mathrm{GELU}(Wh_k+b),\\ a_k&=\frac{\exp\{\mathbf{w}^{\top}[\tanh(Vz_k)\odot\sigma(Uz_k)]\}}{\sum_{j=1}^{K}\exp\{\mathbf{w}^{\top}[\tanh(Vz_j)\odot\sigma(Uz_j)]\}}\end{aligned}")
    d.p("where *K* is the number of cells of the image, *W*, *V*, *U*, **w** and *b* are learned parameters, σ is the logistic function and ⊙ is the element-wise product. The weights *a*~k~ add up to 1 over the valid "
        "cells of the image. The image representation and the class probabilities follow from Equation {E:bag}.", noindent=True)
    d.eq("bag", r"\mathbf{b}=\sum_{k=1}^{K}a_k\,z_k,\qquad \hat{\mathbf{p}}=\operatorname{softmax}(C\,\mathbf{b})")
    d.p("where *C* is the linear classification layer with four outputs. Because the weights sum to 1, the representation does not grow with the number of cells, which differs strongly between the classes. "
        "The head has 165,509 trainable parameters, and the encoder is not changed. The settings of the training are listed in Table {T:train_par}.", noindent=True)
    tr = CVCFG["train"]
    d.tab("train_par", "Parameters of the headline model.",
          ["Parameter", "Value", "Unit"],
          [["Input size of the encoder", "112 × 112", "pixels"], ["Embedding dimension", "384", "-"], ["Hidden units of the head", "256", "-"], ["Attention dimension", "128", "-"],
           ["Dropout", "0.2", "-"], ["Trainable parameters", f"{FOLD[0]['trainable_params']:,}", "-"],
           ["Optimiser", "AdamW", "-"], ["Learning rate of the head", f"{tr['lr_head']:g}", "-"], ["Weight decay", "0.05", "-"], ["Batch size", f"{tr['batch_size']}", "images"],
           ["Warm-up", "10", "% of the steps"], ["Maximum number of epochs", f"{tr['epochs']}", "epochs"], ["Patience of early stopping", f"{tr['patience']}", "epochs"],
           ["Label smoothing", "0.1", "-"], ["Gradient clipping", "1.0", "norm"], ["Cells per image during training", "at most 24", "cells"], ["Cells per image during evaluation", "at most 64", "cells"],
           ["Random seed", f"{tr['seed']}", "-"], ["Device", f"{tr['device'].upper()}", "-"]],
          widths=[4, 1.6, 1.6], align=["left", "center", "left"], src=["docs/results/cv_dinobloom_s_frozen_mil_config.json", "src/leukemia_ml/config.py"])
    d.sub("Training objective")
    d.p("The loss is the cross-entropy with label smoothing and class weights, as given in Equation {E:loss}.")
    d.eq("loss", r"\mathcal{L}=-\sum_{c=1}^{4}w_c\,\tilde y_c\log\hat p_c,\qquad \tilde y_c=(1-\varepsilon)\,y_c+\frac{\varepsilon}{4},\quad w_c\propto\sqrt{\frac{N}{4\,n_c}}")
    d.p("where *y*~c~ is the one-hot label, ε = 0.1 is the smoothing, *n*~c~ is the number of training images of class *c*, *N* is their total and the weights are normalised to a mean of 1. The inverse-square-root weighting compensates "
        "for the unequal class sizes without over-weighting the smallest class. The learning rate rises linearly during the warm-up and then decays along a cosine, as given in Equation {E:lr}.", noindent=True)
    d.eq("lr", r"\eta(t)=\begin{cases}\eta_0\,\dfrac{t+1}{t_w}, & t<t_w\\[6pt] \dfrac{\eta_0}{2}\Bigl[1+\cos\Bigl(\pi\,\dfrac{t-t_w}{t_{\mathrm{tot}}-t_w}\Bigr)\Bigr], & t\ge t_w\end{cases}")
    d.p("where *t* is the step, *t*~w~ is the number of warm-up steps, *t*~tot~ is the total number of steps of the 30-epoch budget and η~0~ is the peak learning rate. Training stops when the validation macro-F1 has not improved for eight epochs, "
        "and the weights of the best epoch are kept.", noindent=True)
    d.sub("Calibration")
    d.p("The probabilities are calibrated by temperature scaling [@guo2017], in which the logits **z** are divided by a single temperature *T* that is fitted on the validation stretch by minimising the negative log-likelihood, "
        "as given in Equation {E:temp}. The calibration quality is measured by the expected calibration error (ECE) of Equation {E:ece}.")
    d.eq("temp", r"\hat{\mathbf{p}}=\operatorname{softmax}(\mathbf{z}/T)")
    d.eq("ece", r"\mathrm{ECE}=\sum_{b=1}^{15}\frac{n_b}{N}\,\bigl|\mathrm{acc}_b-\mathrm{conf}_b\bigr|")
    d.p("where the predictions are grouped into 15 equal-width bins of confidence, *n*~b~ is the number of predictions in bin *b*, and acc~b~ and conf~b~ are their accuracy and mean confidence.", noindent=True)
    d.sub("Statistical evaluation")
    d.p("Balanced accuracy is the mean of the per-class recalls and is the primary measure, because the classes are unequal [@sokolova2009]. Macro-F1 is the mean over the classes of the harmonic mean of "
        "precision and recall. The one-vs-rest area under the receiver operating characteristic curve (AUROC), the sensitivity and the specificity of the benign-versus-malignant decision, in which the "
        "Early, Pre and Pro classes count as positive, and the calibration error are also reported. All measures are computed from the out-of-fold predictions of the five folds pooled. "
        "A 95% confidence interval (CI) comes from a cluster bootstrap that resamples whole groups [@efron1979; @field2007] with 1000 resamples, and paired comparisons use the same resampling for both variants "
        "with Holm's correction [@holm1979].")
    d.sub("Adaptation of the encoder")
    d.p("To test whether adapting the encoder improves the result, low-rank adapters [@hu2022] were inserted into the query-key-value and output projections of every attention block of the encoder, as given in Equation {E:lora}.")
    d.eq("lora", r"W'=W+\frac{\alpha}{r}\,B\,A,\qquad A\in\mathbb{R}^{r\times d_{\mathrm{in}}},\ \ B\in\mathbb{R}^{d_{\mathrm{out}}\times r}")
    d.p(f"where *W* is the frozen weight matrix, *A* and *B* are the trained matrices, *r* = 8 is the rank and α = 16 the scale. *B* is initialised with zeros, so that the adapted model equals the pretrained one at the start. "
        f"The head, the adapters and the encoder were trained with the learning rates {G01CFG['train']['lr_head']:g}, {G01CFG['train']['lr_lora']:g} and {G01CFG['train']['lr_encoder']:g}, "
        f"for at most {G01CFG['train']['epochs']} epochs with a patience of {G01CFG['train']['patience']}, with augmentation by flips, rotations, scale jitter, stain-colour jitter and grey-scale conversion, on a GPU.", noindent=True)

    # ------------------------------------------------------------------ 7.3
    d.sec("Results")
    d.sub("Headline result")
    d.p(f"The headline result for the {n_img} images, with every image tested once by a model that did not train on it, is listed in Table {{T:headline}}.")
    d.tab("headline", "Headline result of the frozen DinoBloom-S encoder with the attention head on isolated, neutralised cell crops. Out-of-fold predictions of the five contiguous folds (embargo 37) are pooled; the interval is a 95% cluster-bootstrap interval over groups.",
          ["Metric", "Pooled", "95% CI", "Per-fold mean ± SD"],
          [["Balanced accuracy", f3(pool["balanced_accuracy"]), ci(pci["balanced_accuracy"]), f"{f3(CV['per_fold_mean']['balanced_accuracy'])} ± {f3(CV['per_fold_sd']['balanced_accuracy'])}"],
           ["Macro-F1", f3(pool["macro_f1"]), ci(pci["macro_f1"]), f"{f3(CV['per_fold_mean']['macro_f1'])} ± {f3(CV['per_fold_sd']['macro_f1'])}"],
           ["AUROC (one-vs-rest)", f3(pool["auroc_ovr"]), "-", f"{f3(CV['per_fold_mean']['auroc_ovr'])} ± {f3(CV['per_fold_sd']['auroc_ovr'])}"],
           ["Sensitivity (malignant versus benign)", f3(pool["sensitivity"]), "-", "-"],
           ["Specificity (malignant versus benign)", f3(pool["specificity"]), "-", "-"],
           ["ECE before calibration (per-fold mean)", "-", "-", f"{f3(CV['per_fold_mean']['ece'])} ± {f3(CV['per_fold_sd']['ece'])}"],
           ["ECE after temperature scaling (pooled)", f3(pool["ece"]), "-", "-"]],
          widths=[4, 1.3, 2, 2.4], align=["left", "center", "center", "center"], src=["docs/results/cv_dinobloom_s_frozen_mil.json"])
    d.p(f"The pooled confusion matrix and the balanced accuracy of each fold are shown in Figure {{F:cm}}.")
    d.fig("cm", FIG + "fig_confusion.png", "(a) Pooled out-of-fold confusion matrix of the headline model (counts; rows are the true classes). (b) Balanced accuracy of each of the five folds.",
          13.0, src=["docs/results/cv_dinobloom_s_frozen_mil.json", "scripts/make_figures.py"])
    d.p(f"The headline model reaches a balanced accuracy of {f3(pool['balanced_accuracy'])} (95% CI {ci(pci['balanced_accuracy'])}), and {errors} of the {n_img} images ({pct(errors / n_img)}%) are misclassified (Figure {{F:cm}}a). "
        f"The balanced accuracy of the folds ranges from {f3(min(f_fold))} to {f3(max(f_fold))} (Figure {{F:cm}}b). The most frequent confusions are Pre called Early ({cm[2][1]} images), Pre called Pro ({cm[2][3]}) and Early called "
        f"Benign ({cm[1][0]}), so the errors fall mostly between neighbouring maturation stages. The per-class measures are listed in Table {{T:perclass}}.")
    d.tab("perclass", "Per-class measures of the headline model on the pooled out-of-fold predictions (one-vs-rest AUROC and average precision for the probabilities).",
          ["Class", "Images", "Recall", "Precision", "AUROC", "Average precision"],
          [[CL[c], str(sum(cm[c])), f3(recall[c]), f3(prec[c]), f3(CURVE[CL[c]]["auroc"]), f3(CURVE[CL[c]]["auprc"])] for c in range(4)],
          widths=[1.2, 1, 1.2, 1.2, 1.2, 1.6], align=["left", "center", "center", "center", "center", "center"],
          src=["docs/results/cv_dinobloom_s_frozen_mil.json", "docs/results/curve_summary.json"])
    d.p("The curves from which AUROC and average precision are computed are shown in Figure {F:roc}.")
    d.fig("roc", FIG + "fig_roc_pr.png", "Discrimination of each class from the other three on the pooled out-of-fold predictions. (a) Receiver operating characteristic curves. (b) Precision-recall curves.",
          13.0, src=["docs/results/curve_summary.json", "scripts/make_figures.py"])
    d.p(f"Figure {{F:roc}} shows that all curves hug the upper left corner. The Pre class is the weakest (AUROC {f3(CURVE['Pre']['auroc'])}) and the Pro class the strongest ({f3(CURVE['Pro']['auroc'])}), in agreement with the "
        "confusion matrix. These values describe this dataset under this protocol and are not a promise for other laboratories.")
    d.sub("Training behaviour")
    d.p("The training of the head in the five folds is shown in Figure {F:training}.")
    d.fig("training", FIG + "fig_training.png", "Training of the attention head in each of the five folds. (a) Training loss. (b) Validation balanced accuracy. (c) Learning rate by epoch.",
          14.0, src=["docs/results/cv_run/fold0/train_log.jsonl", "scripts/make_figures.py"])
    d.p(f"The loss falls within a few epochs and flattens near {final_loss:.2f} (Figure {{F:training}}a). With label smoothing of 0.1 over four classes, the smallest attainable value of the loss without class weights is {floor:.2f}, so the head has essentially converged. "
        f"Training stopped after {', '.join(str(p['epochs']) for p in pf)} epochs in the five folds, when the validation macro-F1 had not improved for eight epochs, and the validation balanced accuracy fluctuates "
        "within a band (Figure {F:training}b), which is why the weights of the best epoch are kept.")
    d.sub("Calibration")
    d.p("The calibration of the probabilities after temperature scaling is shown in Figure {F:rel}, and the values for each fold are listed in Table {T:calib}.")
    d.fig("rel", FIG + "fig_reliability.png", "Calibration of the temperature-scaled probabilities on the pooled out-of-fold predictions. (a) Reliability diagram: observed accuracy against mean confidence in ten confidence bins. (b) Histogram of the confidence of correct and incorrect predictions (logarithmic scale).",
          13.0, src=["docs/results/cv_run/predictions.csv", "scripts/make_figures.py"])
    d.tab("calib", "Temperature and expected calibration error of each fold before and after temperature scaling.",
          ["Fold", "Temperature *T*", "ECE before", "ECE after"],
          [[str(k + 1), f3(FOLD[k]["temperature"]), f3(FOLD[k]["test"]["ece"]), f3(FOLD[k]["test_calibrated"]["ece"])] for k in range(5)]
          + [["Mean", f3(sum(temps) / 5), f3(CV["per_fold_mean"]["ece"]), f3(cal_mean)]],
          widths=[1.2, 1.8, 1.6, 1.6], align=["center"] * 4, src=["docs/results/cv_run/fold0/metrics.json (and folds 1 to 4)"])
    d.p(f"The fitted temperatures range from {min(temps):.2f} to {max(temps):.2f}. A temperature below 1 means that the raw probabilities were under-confident, and scaling lowered the mean calibration error of the folds from "
        f"{f3(CV['per_fold_mean']['ece'])} to {f3(cal_mean)} (Table {{T:calib}}). The pooled error after scaling is {f3(pool['ece'])} (Figure {{F:rel}}a). Correct predictions are concentrated at confidences close to 1, whereas wrong "
        "predictions are spread over lower confidences (Figure {F:rel}b). The temperature was fitted on one dataset, and the calibration must be checked again for any new data.")
    d.sub("Dependence on the number of cells")
    d.p("Whether images with few detected cells are harder, and how concentrated the attention is, is shown in Figure {F:cells}.")
    d.fig("cells", FIG + "fig_cells.png", "(a) Accuracy of the headline model by the number of cells found in the image (n is the number of images). (b) Distribution of the largest attention weight in an image, by class.",
          13.0, src=["docs/results/cells_summary.json", "scripts/make_figures.py"])
    cs = CELLS
    d.p(f"Images in which the pipeline found one to three cells are classified correctly in {pct(cs['acc'][0])}% of the cases (n = {cs['n'][0]}), against {pct(cs['acc'][2])}% for six to eight cells (n = {cs['n'][2]}) and "
        f"{pct(cs['acc'][3])}% for nine to twelve cells (n = {cs['n'][3]}) (Figure {{F:cells}}a). The cause was not investigated: images with few cells give the model less evidence to pool, and the segmentation may have missed cells. "
        "The Pre class, which has many cells per image, has the smallest largest-attention weights (Figure {F:cells}b).")
    d.sub("Attention and saliency")
    d.p("The attention of the head for one correctly classified image of each class is shown in Figure {F:attn}.")
    d.fig("attn", FIG + "fig_attention.png", "Attention of the headline model for one correctly classified test image of each class (fold 1). Left: the most-attended cell. Right: attention weight of each cell, in descending order, with the uniform weight as a dashed line.",
          7.5, src=["docs/results/xai_summary.json", "scripts/analysis_xai.py", "scripts/crop_xai_fig.py"])
    xa = XAI["attention"]
    dl = XAI["deletion"]
    d.p(f"In the examples of Figure {{F:attn}}, a few cells carry most of the weight in images with few cells and the weight is spread more evenly in the image with many cells. Over the {xa['n_images']} test images of fold 1 with at least three cells, "
        f"the normalised entropy of the attention was {xa['normalised_entropy_mean']:.2f} on average (1 for uniform attention), the largest weight was {xa['top_attention_over_uniform_mean']:.2f} times the uniform weight, and the "
        f"correlation of the attention with the cell area was weak and inconsistent (mean Spearman correlation {xa['attention_area_spearman_mean']:.2f}, standard deviation {xa['attention_area_spearman_sd']:.2f} between images). "
        "The attention is therefore broad and mildly selective, and it does not simply favour large cells. It describes how the model weights the cells and is not evidence that these cells are causally relevant.")
    d.p(f"Gradient-weighted class activation maps [@selvaraju2017] were also computed and checked with the randomisation tests recommended in [@adebayo2018]. The maps of the frozen encoder were nearly uniform over the cell, and in the deletion test "
        f"the removal of the pixels ranked most salient lowered the mean probability of the true class from {dl['cam_mean'][0]:.2f} to {dl['cam_mean'][4]:.2f}, whereas the removal of random pixels lowered it to {dl['random_mean'][4]:.2f}; a faithful map should give the "
        "opposite order. These maps were therefore not used.")
    d.sub("Embedding map")
    d.p(f"The structure of the embeddings is visualised in Figure {{F:embed}}, in which the image embeddings are projected to two dimensions by t-distributed stochastic neighbour embedding (t-SNE) {CN}.")
    d.fig("embed", FIG + "fig_embedding.png", "Two-dimensional t-SNE projection of the image embeddings of the frozen encoder (mean over the cells of an image, after reduction to 50 principal components). (a) Coloured by class. (b) Coloured by the capture-order segment.",
          13.0, src=["docs/results/embedding_summary.json", "scripts/make_embedding_fig.py"])
    d.p(f"The Benign images form compact groups that lie apart from the others, whereas the Early, Pre and Pro images occupy neighbouring regions that overlap in places (Figure {{F:embed}}a). The silhouette coefficient of the class labels "
        f"in the space of 50 principal components is {EMB['silhouette_class_pca50']:.2f}, which is low, so the classes are not well-separated clusters. The capture-order segments are mixed over most regions (Figure {{F:embed}}b), "
        f"with a silhouette coefficient of {EMB['silhouette_segment_pca50']:.2f}. A two-dimensional projection cannot exclude session information in other directions of the embedding space.")
    d.sub("What the classifier relies on")
    d.p("Five versions of the input were compared with a faster probe, in which the embeddings of the cells of an image are averaged and a multinomial logistic regression is fitted, with three rotations of the fold boundaries. "
        f"Variant A is the isolated, neutralised cell used by the headline model, so its value ({f3(ab['A']['balanced_accuracy'])}) differs from the headline value ({f3(pool['balanced_accuracy'])}), which uses the attention head. "
        "The result is listed in Table {T:ablation} and plotted in Figure {F:ablation}.")
    d.tab("ablation", "Effect of the input representation on balanced accuracy for a frozen DinoBloom-S encoder and a logistic head (five contiguous folds, embargo 37, three rotations). Differences are paired against variant A and the p value is Holm-adjusted over the four comparisons.",
          ["Variant", "Balanced accuracy", "95% CI", "Difference from A (95% CI)", "p (Holm)"],
          [[x["variant"], f3(x["balanced_accuracy"]), ci(x["balanced_accuracy_ci"]),
            "-" if "vs_reference" not in x else f"{x['vs_reference']['diff']:+.3f} ({x['vs_reference']['lo']:+.3f}, {x['vs_reference']['hi']:+.3f})",
            "-" if "vs_reference" not in x else f3(x["vs_reference"]["p_holm"])] for x in ABL["rows"]],
          widths=[4.2, 1.2, 1.8, 2.4, 1], align=["left", "center", "center", "center", "center"], src=["docs/results/ablation_sources_contiguous.json"])
    d.fig("ablation", FIG + "fig_ablation.png", "Balanced accuracy of the five input variants A to E with 95% cluster-bootstrap intervals over session groups (contiguous folds, embargo 37).",
          10.5, src=["docs/results/ablation_sources_contiguous.json", "scripts/make_figures.py"])
    dB, dC, dD = (ab[k]["vs_reference"] for k in "BCD")
    d.p(f"Removing the stain colour (variant B) lowers the balanced accuracy by {abs(dB['diff']):.3f}, so colour contributes a measurable but small part (Table {{T:ablation}}). Letting the model see the background, after stain normalisation (C) or raw (D), "
        f"raises it by {dC['diff']:.3f} and {dD['diff']:.3f}, and both differences are statistically clear (Holm-adjusted p = {f3(dC['p_holm'])}, the smallest value possible with 1000 resamples). The hand-made shape, texture and curvature features "
        f"alone (E) reach {f3(ab['E']['balanced_accuracy'])}, well below every encoder-based variant (Figure {{F:ablation}}). The background therefore gives extra accuracy that has nothing to do with the cells, which is why the headline model is deliberately not given it.")
    d.sub("Evaluation design")
    sch = {(a["scheme"], a["features"]): a for a in A}
    rb, ct = sch[("random 37-image blocks", "DinoBloom-S")], sch[("contiguous folds, embargo 37", "DinoBloom-S")]
    d.p("If neighbouring images leak information, removing the training images near the test images must lower the accuracy more than removing the same number of training images at random. This was tested for random-block folds "
        "and for contiguous folds with an increasing gap, as listed in Tables {T:purge} and {T:gap} and shown in Figure {F:leak}.")
    d.tab("purge", "Random-block folds: training images within the purge distance of a test image are removed and compared with the removal of the same number of images at random (balanced accuracy, mean over five folds and two fold seeds).",
          ["Purge distance", "Training images", "Purged", "Random removal"],
          [[str(b["embargo"]), f"{b['train_size']:.0f}", f3(b["purged"]), f3(b["random_same_size"])] for b in B],
          widths=[1.6, 1.6, 1.4, 1.6], align=["center"] * 4, src=["docs/results/leakage_analysis.json", "scripts/analysis_leakage.py"])
    d.tab("gap", "Contiguous folds with an increasing gap between the training images and the test segment, compared with random removal of the same number of images (balanced accuracy, mean over five folds, one run per setting).",
          ["Gap", "Training images", "Encoder, gap", "Encoder, random", "Hand-made, gap", "Hand-made, random"],
          [[str(x["embargo"]), f"{x['n']:.0f}", f3(x["dino"]), f3(x["dino_rand"]), f3(x["hand"]), f3(x["hand_rand"])] for x in C],
          widths=[1, 1.4, 1.4, 1.5, 1.5, 1.6], align=["center"] * 6, src=["docs/results/leakage_analysis.json", "scripts/analysis_leakage.py"])
    d.fig("leak", FIG + "fig_leakage.png", "Dependence of accuracy on proximity in capture number. (a) Random-block folds: purging (solid) against random removal (dashed). (b) Contiguous folds: increasing gap (solid) against random removal (dashed), for DinoBloom-S features and for hand-made features.",
          14.0, src=["docs/results/leakage_analysis.json", "scripts/make_figures.py"])
    d.p(f"With random-block folds, purging the training images within a distance of {B[2]['embargo']} capture numbers gives {f3(B[2]['purged'])}, whereas removing the same number at random gives {f3(B[2]['random_same_size'])}; at a distance of "
        f"{B[3]['embargo']}, the values are {f3(B[3]['purged'])} and {f3(B[3]['random_same_size'])} (Table {{T:purge}}). With contiguous folds, a gap of {C[4]['embargo']} gives {f3(C[4]['dino'])} against {f3(C[4]['dino_rand'])} for the encoder features and {f3(C[4]['hand'])} against "
        f"{f3(C[4]['hand_rand'])} for the hand-made features (Table {{T:gap}}). At a gap of {C[5]['embargo']}, the training sets are small, and even random removal lowers the accuracy ({f3(C[5]['dino_rand'])}), so this setting does not isolate "
        f"proximity. Under the same classifier, random blocks give {f3(rb['balanced_accuracy'])} and contiguous folds with the embargo of 37 give {f3(ct['balanced_accuracy'])}. Nearby images thus carry class-relevant information, and the hand-made features depend on "
        "proximity more than the encoder features do. The analyses are single runs without confidence intervals, so they show a consistent pattern and not precise estimates.")
    d.sub("Adaptation of the encoder")
    d.p("The low-rank adaptation of the encoder (run g01) was trained on a GPU with the same five folds. The comparison with the frozen encoder is listed in Table {T:ft} and shown in Figure {F:ft_models}.")
    d.tab("ft", "Frozen encoder against low-rank adaptation under the same five contiguous folds (embargo 37).",
          ["Model", "Balanced accuracy", "95% CI", "Macro-F1", "AUROC", "Sensitivity", "Specificity"],
          [["Frozen DinoBloom-S with attention head (headline)", f3(pool["balanced_accuracy"]), ci(pci["balanced_accuracy"]), f3(pool["macro_f1"]), f3(pool["auroc_ovr"]), f3(pool["sensitivity"]), f3(pool["specificity"])],
           ["DinoBloom-S with low-rank adaptation (g01)", f3(g_pool["balanced_accuracy"]), ci(G01["pooled_ci"]["balanced_accuracy"]), f3(g_pool["macro_f1"]), f3(g_pool["auroc_ovr"]), f3(g_pool["sensitivity"]), f3(g_pool["specificity"])]],
          widths=[3.6, 1.2, 1.7, 1.1, 1.1, 1.2, 1.2], align=["left"] + ["center"] * 6, src=["results_for_paper/g01_lora_dinobloom_s/cv_summary.json", "docs/results/cv_dinobloom_s_frozen_mil.json"])
    d.fig("ft_models", THS + "c_models.png", "Frozen encoder (headline) against low-rank adaptation (g01). (a) Recall per class. (b) Balanced accuracy of each fold.",
          13.0, src=["results_for_paper/g01_lora_dinobloom_s/cv_summary.json", "docs/results/cv_dinobloom_s_frozen_mil.json", "thesis/scripts/make_charts.py"])
    d.p("The training curves of the adapted model in the five folds and its pooled confusion matrix are shown in Figures {F:ft_curves} and {F:ft_cm}.")
    d.fig("ft_curves", RES + "FT-CURVES.png", "Training curves of the low-rank adaptation in the five folds: training loss, validation macro-F1 (star: best epoch) and learning rate.",
          14.0, src=["results_for_paper/g01_lora_dinobloom_s/fold0_train_log.jsonl (folds 0 to 4)", "scripts/make_ft_figures.py"])
    d.fig("ft_cm", RES + "FT-CM.png", "Pooled out-of-fold confusion matrix of the low-rank adaptation (g01).",
          8.0, src=["results_for_paper/g01_lora_dinobloom_s/cv_summary.json", "scripts/make_ft_figures.py"])
    gcm = g_pool["confusion"]
    d.p(f"The adapted model is lower in every fold, by {100 * min(a - b for a, b in zip(f_fold, g_fold)):.1f} to {100 * max(a - b for a, b in zip(f_fold, g_fold)):.1f} percentage points, and {100 * (pool['balanced_accuracy'] - g_pool['balanced_accuracy']):.1f} percentage points lower when pooled (Figure {{F:ft_models}}b). "
        f"The recall of the Benign and Pro classes is almost unchanged ({g_pool['per_class_recall'][0]:.3f} and {g_pool['per_class_recall'][3]:.3f}), whereas it falls from {recall[1]:.3f} to {g_pool['per_class_recall'][1]:.3f} for the Early class and from "
        f"{recall[2]:.3f} to {g_pool['per_class_recall'][2]:.3f} for the Pre class (Figure {{F:ft_models}}a). The additional errors are mostly Early and Pre images called Pro ({gcm[1][3]} and {gcm[2][3]}) and Pre images called Benign ({gcm[2][0]}) (Figure {{F:ft_cm}}). "
        "The training curves (Figure {F:ft_curves}) show normal learning in all folds, so the lower accuracy is not caused by a failed run.")
    d.p("Two explanations are possible, and neither was tested: the frozen encoder already contains the information that is needed, or the adapters learned cues that are specific to a session and do not hold across the embargo boundary. "
        "Only one of the eight fine-tuning configurations that were prepared was run to completion within the available compute, so the result cannot show whether the lower accuracy is caused by the adaptation method, by the encoder or by the settings.")

    # ------------------------------------------------------------------ 7.3 first-iteration recurrent model
    fb, fbp, bb, lg = FB["pooled"], FB["pooled_ci"], FB["baselines"]["BPTT"], FB["baselines"]["logistic"]
    fbf = FB["per_fold"]
    fbc = FB["candidates_by_fold"]
    fcm = fb["confusion"]
    d.sub("First-iteration recurrent model (FBPTAT)")
    d.p("The recurrent network of the project proposal was implemented as a first-iteration model, in order to report a result for it under the same protocol as the main model. It is not the main model of this work, which remains the attention-based classifier on frozen DinoBloom-S features. "
        f"The network is an Elman recurrent network [@elman1990] with {FB['fit_config']['hidden']} hidden units. It reads the cells of one image as a sequence, ordered by decreasing area, and each step is a vector of {FB['n_features']} per-cell features of blocks 2 to 4 "
        "(shape, texture, APC, Laplacian of Gaussian, HDS edge, pure-IMF and IMF energies). The image is classified from the last hidden state. The gradient is the exact back-propagation-through-time gradient [@werbos1990], and the weight update is the first-order truncation "
        "of the Caputo fractional derivative of order nu, w <- w - lr g - frac_lr g |w|^(1-nu) / Gamma(2-nu), where g is the gradient. For frac_lr equal to 0 it reduces to plain gradient descent, and for nu equal to 1 it equals gradient descent with the learning rate lr + frac_lr.")
    d.p("The update rule is a reconstruction. It was written from a third-party summary of the fractional back-propagation-through-time algorithm of [@khan2018] and from the standard truncation of the Caputo derivative, because the full text of the paper was not available. "
        "It implements the same idea but is not verified to be identical to the published algorithm, and the results below are results of this reconstruction and not of the published method. The method was also not checked against the original authors' reported experiments. "
        "In this document, the abbreviation FBPTAT follows the project proposal, and the code of the project calls the training method Fractional Back-Propagation Through Time (FBPTT).")
    d.p(f"The model was trained on a CPU, with the same five contiguous folds and the embargo of 37 image numbers as the main model, with {FB['n_images']} images in {FB['n_groups']} groups. In each fold, the order nu in {{{', '.join(str(n) for n in FB['fit_config']['nus'])}}} was chosen by the validation macro-F1 only, "
        f"and the test images were scored once. The training budget was short: {FB['fit_config']['epochs']} epochs with a batch size of {FB['fit_config']['batch']}, a learning rate of {FB['fit_config']['lr']}, a fractional learning rate of {FB['fit_config']['frac_lr']}, one random seed, and a patience of {FB['fit_config']['patience']} epochs, which equals the number of epochs, so that early stopping could not act. "
        "All candidates ran the full number of epochs, and the training loss of the FBPTT runs was still decreasing in the last epoch in all five folds, so the networks were not trained to convergence, and the numbers below are those of an under-trained first iteration. "
        f"Two reference models were trained with the same folds: Back-Propagation Through Time (BPTT) without the fractional term and a logistic head on the image-mean features. The probabilities of the two recurrent models were temperature-scaled. The complete run, including the training of all candidates in the five folds, took {FB['seconds']:.0f} seconds of training on the CPU.")
    d.p("The pooled results are listed in Table {T:fbptat}, and the results of the folds in Table {T:fbptat_folds}.")
    d.tab("fbptat", "First-iteration recurrent model (FBPTT) against back-propagation through time (BPTT) and a logistic head on image-mean features, pooled over the five folds, with 95% cluster-bootstrap confidence intervals over groups.",
          ["Model", "Balanced accuracy", "95% CI", "Macro-F1", "AUROC", "Sensitivity", "Specificity", "ECE"],
          [["FBPTT (selected nu)", f3(fb["balanced_accuracy"]), ci(fbp["balanced_accuracy"]), f3(fb["macro_f1"]), f3(fb["auroc_ovr"]), f3(fb["sensitivity"]), f3(fb["specificity"]), f3(fb["ece"])],
           ["BPTT (selected lr)", f3(bb["pooled"]["balanced_accuracy"]), ci(bb["pooled_ci"]["balanced_accuracy"]), f3(bb["pooled"]["macro_f1"]), f3(bb["pooled"]["auroc_ovr"]), f3(bb["pooled"]["sensitivity"]), f3(bb["pooled"]["specificity"]), f3(bb["pooled"]["ece"])],
           ["Logistic, image-mean features", f3(lg["pooled"]["balanced_accuracy"]), ci(lg["pooled_ci"]["balanced_accuracy"]), f3(lg["pooled"]["macro_f1"]), f3(lg["pooled"]["auroc_ovr"]), f3(lg["pooled"]["sensitivity"]), f3(lg["pooled"]["specificity"]), f3(lg["pooled"]["ece"])],
           ["Frozen DinoBloom-S with attention head (main model)", f3(pool["balanced_accuracy"]), ci(pci["balanced_accuracy"]), f3(pool["macro_f1"]), f3(pool["auroc_ovr"]), f3(pool["sensitivity"]), f3(pool["specificity"]), f3(pool["ece"])]],
          widths=[3.4, 1.2, 1.6, 1.0, 1.0, 1.1, 1.1, 0.9], align=["left"] + ["center"] * 7,
          src=["results_for_paper/fbptat/cv_summary.json", "docs/results/cv_dinobloom_s_frozen_mil.json"])
    pd = FB["paired_fbptt_minus_bptt_balanced_accuracy"]
    d.p(f"The FBPTT network reaches a balanced accuracy of {f3(fb['balanced_accuracy'])} (95% CI {ci(fbp['balanced_accuracy'])}) and an area under the ROC curve of {f3(fb['auroc_ovr'])} (Table {{T:fbptat}}). "
        f"This is {100 * (pool['balanced_accuracy'] - fb['balanced_accuracy']):.1f} percentage points lower than the main model, and the interval of the FBPTT network ({ci(fbp['balanced_accuracy'])}) does not overlap the interval of the main model ({ci(pci['balanced_accuracy'])}). "
        f"The fractional step gave no measurable gain over ordinary back-propagation through time: the balanced accuracy is {f3(fb['balanced_accuracy'])} for FBPTT and {f3(bb['pooled']['balanced_accuracy'])} for BPTT, and the paired difference is {pd['diff']:+.3f} (95% CI {pd['lo']:+.3f} to {pd['hi']:+.3f}, p = {pd['p']:.3f}). "
        f"The logistic head on the image-mean features reaches {f3(lg['pooled']['balanced_accuracy'])} and is therefore only {100 * (fb['balanced_accuracy'] - lg['pooled']['balanced_accuracy']):.1f} percentage points below the recurrent networks, with a sensitivity of {f3(lg['pooled']['sensitivity'])} against {f3(fb['sensitivity'])}. "
        "The sequence structure and the fractional update therefore add little over a linear model of the mean features in this first iteration, and the differences between the three models were not tested for significance except for the pair FBPTT and BPTT.")
    d.tab("fbptat_folds", "Per-fold results of the FBPTT network. The validation macro-F1 is that of the selected order nu, and the other values are those of the test stretch of the fold (temperature-scaled).",
          ["Fold", "Selected order", "Validation macro-F1", "Test balanced accuracy", "Test macro-F1", "Test AUROC", "Test ECE"],
          [[str(f["fold"]), f["selected"].replace("FBPTT ", ""), f3(f["val_macro_f1"]), f3(f["test"]["balanced_accuracy"]), f3(f["test"]["macro_f1"]), f3(f["test"]["auroc_ovr"]), f3(f["test"]["ece"])] for f in fbf],
          widths=[1.0, 2.4, 2.4, 2.6, 2.0, 1.8, 1.6], align=["center"] * 7, src=["results_for_paper/fbptat/cv_summary.json"])
    f0 = fbf[0]["test"]
    d.p(f"The variation between the folds is large. The balanced accuracy of the folds ranges from {f3(min(f['test']['balanced_accuracy'] for f in fbf))} to {f3(max(f['test']['balanced_accuracy'] for f in fbf))} with a standard deviation of {f3(FB['per_fold_sd']['balanced_accuracy'])} "
        f"and fold 0 is the weak one: the recall of the Pre class is {f0['per_class_recall'][2]:.3f} there, since {f0['confusion'][2][1]} of {sum(f0['confusion'][2])} Pre images were called Early, although its validation macro-F1 ({f3(fbf[0]['val_macro_f1'])}) was the highest of the folds. "
        f"The validation macro-F1 of the selected configuration therefore did not predict the test result well. The order nu = 0.9 was selected in four folds and nu = 0.5 in fold 0; "
        f"the validation macro-F1 of the three orders differs by at most {max(max(x['val_macro_f1'] for x in f['candidates'] if x['family'] == 'fbptt') - min(x['val_macro_f1'] for x in f['candidates'] if x['family'] == 'fbptt') for f in fbc):.3f} within a fold, so the selection of nu rests on small differences. "
        f"The pooled recall per class is {fb['per_class_recall'][0]:.3f} (Benign), {fb['per_class_recall'][1]:.3f} (Early), {fb['per_class_recall'][2]:.3f} (Pre) and {fb['per_class_recall'][3]:.3f} (Pro). "
        f"The Pre class is the hardest, with {fcm[2][1]} images called Early and {fcm[2][3]} called Pro out of {sum(fcm[2])}, and {fcm[1][0]} Early images are called Benign. "
        f"The pooled calibration error after temperature scaling is {f3(fb['ece'])}, but the mean of the per-fold values is {f3(FB['per_fold_mean']['ece'])}, so the calibration is not stable between folds.")
    CMP = load("results_for_paper/fbptat/compare.json")
    co_, cn_, pp_ = CMP["old"], CMP["new"], CMP["paired"]
    d.sec("Comparison of the first iteration with the main model")
    d.p(f"The two models were scored on the same {CMP['n']} images in the same five folds, so that they can be compared image by image. All quantities in this section were recomputed from the stored out-of-fold predictions of both models (the expected calibration error uses 15 equal-width bins here, so it can differ slightly from the values in Table {{T:fbptat}}). "
        f"The comparison covers the accuracy, the stability, the calibration and the kind of errors, which are quality aspects in addition to the numbers. The results are listed in Table {{T:fbptat_vs_main}} and shown in Figures {{F:fb_cm}}, {{F:fb_roc}} and {{F:fb_curves}}.")
    d.tab("fbptat_vs_main", "First-iteration FBPTT network against the main attention model on the same images and folds.",
          ["Quantity", "FBPTT (first iteration)", "Attention model (main)"],
          [["Balanced accuracy", f3(co_["balanced_accuracy"]), f3(cn_["balanced_accuracy"])],
           ["Macro-F1", f3(co_["macro_f1"]), f3(cn_["macro_f1"])],
           ["AUROC (one-vs-rest)", f3(co_["auroc_ovr"]), f3(cn_["auroc_ovr"])],
           ["Recall Benign / Early / Pre / Pro", " / ".join(f3(v) for v in co_["recall"]), " / ".join(f3(v) for v in cn_["recall"])],
           ["Balanced accuracy of the worst fold", f3(min(co_["fold_ba"])), f3(min(cn_["fold_ba"]))],
           ["Standard deviation over the folds", f3(float(np.std(co_["fold_ba"], ddof=1))), f3(float(np.std(cn_["fold_ba"], ddof=1)))],
           ["Negative log-likelihood", f3(co_["nll"]), f3(cn_["nll"])],
           ["Expected calibration error", f3(co_["ece"]), f3(cn_["ece"])],
           ["Misclassified images", str(co_["n_wrong"]), str(cn_["n_wrong"])],
           ["Mean confidence of the wrong predictions", f3(co_["mean_conf_wrong"]), f3(cn_["mean_conf_wrong"])]],
          widths=[5.4, 3.6, 3.6], align=["left", "center", "center"], src=["results_for_paper/fbptat/compare.json", "scripts/make_fbptat_compare.py"])
    pb, pf = pp_["balanced_accuracy"], pp_["macro_f1"]
    d.p(f"In accuracy the main model is better. The paired difference of the balanced accuracy is {pb['diff']:+.3f} (95% cluster-bootstrap CI {pb['lo']:+.3f} to {pb['hi']:+.3f}) and that of the macro-F1 is {pf['diff']:+.3f} (CI {pf['lo']:+.3f} to {pf['hi']:+.3f}), so the difference is not a matter of chance within this data. "
        f"Of the {CMP['n']} images, {pp_['only_new_correct']} were classified correctly only by the main model, {pp_['only_old_correct']} only by the first-iteration network, and {pp_['both_wrong']} by neither (Figure {{F:fb_cm}}).")
    d.fig("fb_cm", RES + "FB-CM.png", "Pooled out-of-fold confusion matrices on the same images: (a) first-iteration FBPTT network, (b) main attention model. Counts and row percentages.", 14.0,
          src=["results_for_paper/fbptat/fold0_predictions.csv (folds 0 to 4)", "docs/results/cv_run/fold0/predictions.csv (folds 0 to 4)", "scripts/make_fbptat_compare.py"])
    d.fig("fb_roc", RES + "FB-ROC-RECALL-CAL.png", "(a) One-vs-rest ROC curves per class, (b) recall per class and (c) reliability of the confidence, for the first-iteration network and the main model.", 15.0,
          src=["results_for_paper/fbptat/*_predictions.csv", "docs/results/cv_run/*/predictions.csv", "scripts/make_fbptat_compare.py"])
    d.fig("fb_curves", RES + "FB-CURVES.png", "Training of the first-iteration network in the five folds: (a) training loss and (b) validation macro-F1 of FBPTT (solid) and BPTT (dashed), and (c) balanced accuracy of each fold against the main model.", 15.0,
          src=["results_for_paper/fbptat/fold*_train_log_*.jsonl", "scripts/make_fbptat_compare.py"])
    gain = [cn_["recall"][i] - co_["recall"][i] for i in range(4)]
    d.p(f"The gain is largest where the first iteration was weakest. The recall of the Pre class rises from {co_['recall'][2]:.3f} to {cn_['recall'][2]:.3f} ({100 * gain[2]:+.1f} percentage points) and that of the Early class from {co_['recall'][1]:.3f} to {cn_['recall'][1]:.3f} ({100 * gain[1]:+.1f}), whereas the Pro class, which the first iteration already recognised best, gains only {100 * gain[3]:.1f} points (Figure {{F:fb_roc}}b). "
        f"In stability, the worst fold of the first iteration reaches {f3(min(co_['fold_ba']))} against {f3(min(cn_['fold_ba']))} for the main model, and the spread over the folds is {f3(float(np.std(co_['fold_ba'], ddof=1)))} against {f3(float(np.std(cn_['fold_ba'], ddof=1)))} (Figure {{F:fb_curves}}c).")
    d.p(f"Three observations qualify the numbers. First, the calibration of both models is acceptable after temperature scaling (expected calibration error {f3(co_['ece'])} and {f3(cn_['ece'])}), and the main model has a lower negative log-likelihood ({f3(cn_['nll'])} against {f3(co_['nll'])}), but the reliability curves of both are irregular in the middle range of confidence (Figure {{F:fb_roc}}c), where few images fall. "
        f"Second, the errors that remain in the main model are not less confident than those of the first iteration: the mean confidence of the wrong predictions is {f3(cn_['mean_conf_wrong'])} for the main model and {f3(co_['mean_conf_wrong'])} for the first iteration, so a high confidence is not a safe sign of a correct result for either model, and this is a reason to keep a clinician in the decision. "
        f"Third, the first iteration was trained for ten epochs with a loss that was still falling (Figure {{F:fb_curves}}a), and the order nu was chosen from only three values with one seed and an update rule that is a reconstruction, so the size of the gap partly reflects the short budget and not only the method; the paired comparison of FBPTT and BPTT shows, however, that the fractional step itself did not change the result.")
    d.p("In design, the main model also differs in properties that are not numbers. It reads the cell embeddings of a frozen encoder that was pre-trained on blood-cell images and trains only a small head, whereas the first iteration is trained from the hand-crafted features of the preceding blocks. "
        "The main model returns an attention weight for each cell, so that the cells that carried the decision can be inspected, and the first iteration returns a class probability only. Whether the attention weights agree with what a haematologist would mark was not tested and is not claimed.")
    d.p("In summary, the first-iteration FBPTAT network is a working and reproducible baseline for the recurrent model of the proposal, and it is clearly below the main model in accuracy. "
        "Whether a longer training, more seeds, a wider range of nu, or the exact published update rule would change this was not tested. The folds, the features and the image set are those of the main model, but the preprocessing was run again for this experiment on a CPU, and the features are those of that run.")

    mc_all, mc_ho, gd = MODELCARD["fbptat_fbptt"], MODELCARD["fbptat_fbptt_holdout_fold0"], GUIDEMO
    d.sec("Model file and desktop application of the first iteration")
    d.p("The first-iteration network was exported as a model file and wrapped in a small desktop program, so that images can be classified and evaluated without the training environment. "
        "A model file is a single file of about 90 kilobytes that holds the weights of the network, the feature scaler, the names and the order of the 31 features, the temperature, the configuration and the stain reference of the preprocessing run, "
        "the lists of the images that were used for training, validation and test, and the cross-validated results of the method. With it, a raw image is processed by the complete chain, from the stain normalisation, the HDS edge response and the segmentation to the features of the cells, and is then classified. "
        f"Two files were exported (Table {{T:modelfiles}}). The first is trained on all images except one validation stretch and is the one to use. The second is trained exactly like fold 0 of the cross-validation, so that its {mc_ho['n_test_images']} test images were never used and the program can evaluate it fairly.")
    d.tab("modelfiles", "Exported model files of the first iteration. The validation stretch is used to select the order nu and to fit the temperature; the held-out test images were scored once.",
          ["Model file", "Selected order", "Images (train / validation / test)", "Validation balanced accuracy", "Held-out test balanced accuracy", "Held-out macro-F1", "Held-out area under the ROC curve"],
          [["fbptat_fbptt.pt (all images but one validation stretch)", f"nu = {mc_all['nu']}", f"{mc_all['n_train_images']} / {mc_all['n_val_images']} / {mc_all['n_test_images']}", f3(mc_all["val_metrics"]["balanced_accuracy"]), "none", "none", "none"],
           ["fbptat_fbptt_holdout_fold0.pt (protocol of fold 0)", f"nu = {mc_ho['nu']}", f"{mc_ho['n_train_images']} / {mc_ho['n_val_images']} / {mc_ho['n_test_images']}", f3(mc_ho["val_metrics"]["balanced_accuracy"]), f3(mc_ho["heldout_metrics"]["balanced_accuracy"]), f3(mc_ho["heldout_metrics"]["macro_f1"]), f3(mc_ho["heldout_metrics"]["auroc_ovr"])]],
          widths=[3.9, 1.6, 2.3, 2.0, 2.1, 1.6, 2.1], align=["left"] + ["center"] * 6, src=["results_for_paper/fbptat/model_files.json", "models/fbptat_fbptt.pt", "models/fbptat_fbptt_holdout_fold0.pt"])
    d.p(f"The held-out model reproduces fold 0 of the cross-validation exactly (balanced accuracy {f3(mc_ho['heldout_metrics']['balanced_accuracy'])}, as in Table {{T:fbptat_folds}}). Fold 0 is the weakest fold, so the held-out score of this file is lower than the pooled score of the cross-validation, and the validation stretch, on which the order nu was selected, gave {f3(mc_ho['val_metrics']['balanced_accuracy'])} for this file, which shows again that the validation score is not a reliable guide to the test score. "
        f"The file of all images has no test images, and the pooled cross-validated result in Table {{T:fbptat}} is the estimate to use for it. The classification of {gd['raw_image_check']['n']} raw images of fold 0 through the model file gave the same class as the stored cross-validation predictions in {gd['raw_image_check']['same_class']} cases, with a largest difference of the probabilities of {gd['raw_image_check']['max_prob_difference']:.0e}, which verifies that the chain of the program reproduces the chain of the experiment.")
    d.p("The program has three tabs. On the first (Figure {F:gui_single}), an image is opened and shown with the outlines of the cells that were found; the program gives the class, the probability of each class, the number of cells, and the subset of the image: whether it was in the training set of the loaded model, in the validation stretch, a held-out test image, or not in the dataset. "
        "On the second (Figure {F:gui_eval}), a folder of images is evaluated; the class is read from the sub-folder name, the program lists every prediction and reports accuracy, balanced accuracy, macro-F1, the recall of each class and the confusion matrix, separately for training images, which are optimistic, and for held-out images, and it exports the table as a file and the confusion matrix as an image. "
        "The third (Figure {F:gui_info}) lists the setup of the model and the cross-validated results of the method.")
    d.fig("gui_single", "docs/gui_screens/1_single_image.png", "Single-image tab of the desktop application of the first iteration, with the held-out fold-0 model: cell outlines, predicted class, probabilities of the four classes and the subset of the image.", 11.0,
          src=["docs/gui_screens/1_single_image.png", "fbptat_gui.py"])
    d.fig("gui_eval", "docs/gui_screens/2_evaluate_folder.png", "Folder-evaluation tab: the table of predictions with the subset of every image, and the metrics below it, which are reported separately for training and held-out images.", 12.5,
          src=["docs/gui_screens/2_evaluate_folder.png", "results_for_paper/fbptat/gui_demo.json"])
    d.fig("gui_info", "docs/gui_screens/3_model_information.png", "Model-information tab: network, training setup, validation and held-out scores, and the cross-validated results of FBPTT, BPTT and the logistic head.", 12.5,
          src=["docs/gui_screens/3_model_information.png", "results_for_paper/fbptat/model_files.json"])
    gt, gr = gd["test"], gd["train"]
    d.p(f"The demonstration in Figure {{F:gui_eval}} used {gd['n']} images, {gt['n']} held-out test images and {gr['n']} training images of the fold-0 model that were drawn with a fixed random seed. The balanced accuracy is {f3(gt['balanced_accuracy'])} on the held-out images and {f3(gr['balanced_accuracy'])} on the training images. "
        "With 24 images per subset, these numbers have a wide uncertainty and are not a result of the work; they show why the program reports the subsets separately, since a score on images that the model has seen overstates its performance. "
        "The installation and the use of the program are described in Appendix D. The program is a research prototype and not a medical device, and the main model of the project and its separately developed interface are not affected by it.")

    # ------------------------------------------------------------------ 7.4
    d.sec("Implementation and measurement")
    d.p("The classifier is implemented in Python with PyTorch [@paszke2019] and the model library timm [@wightman2019]; the optimiser is AdamW [@loshchilov2019], which decouples the weight decay from the gradient update of Adam [@kingma2015], "
        "and the audit and the logistic probes use scikit-learn [@pedregosa2011]. The weights of DinoBloom-S are loaded from the openly released checkpoint [@koch2024]. Training with a frozen encoder runs on a CPU, because the embeddings of the cells are "
        f"computed once: the five folds together took {secs / 60:.0f} minutes ({per_fold_min} minutes per fold). The low-rank adaptation ran on a GPU session of the Kaggle platform with mixed precision "
        f"and took {sum(p['seconds'] for p in G01['per_fold']) / 60:.0f} minutes for the five folds. The software is covered by {TEST['passed']} automated tests, which passed with {TEST['failed']} failures; they include a test that an interrupted and resumed training of the frozen model is identical to an uninterrupted one.")
    d.p("Single images can be classified through a command-line interface that runs the complete chain, from the raw image to the class, the probability of each class, the probability of a malignant class and the attention weight of each cell. "
        "It requires the stored weights of the head and the weight file of DinoBloom-S. The graphical user interface of the project (block 7 of Figure {F:blocks}) was developed separately and is not described here (the desktop application of the first-iteration model is described in the preceding section); it presents "
        "the result of the same chain to the user, and this document describes the quantities that the chain provides. The system is a research prototype and not a medical device.")
    d.p(f"The measured behaviour agrees with the design in two respects. The calibration error falls as expected after temperature scaling ({f3(CV['per_fold_mean']['ece'])} to {f3(cal_mean)}), and the isolation of the cells removes the background shortcut that the audit "
        "of Chapter 5 detected. The measured accuracy cannot be compared with a simulation, because there is none; it is bounded by the limits of the evaluation, which are stated in Section 7.5.")

    # ------------------------------------------------------------------ 7.5
    d.sec("Comparison with existing work")
    d.p("Table {T:cmp} places the measured results next to the classification approaches that are listed in the project proposal. The accuracies of the cited approaches are quoted from the proposal, their sources could not be "
        "identified, and their datasets and evaluation protocols are not known. They are therefore not comparable with the values of this work, which are balanced accuracies under a session-aware protocol with an embargo.")
    d.tab("cmp", "Classification approaches: values listed in the project proposal and measured results of this work.",
          ["Reference", "Method", "Reported or measured value", "Dataset and protocol"],
          [[CN, "Artificial neural network", "Accuracy 95.2%", "Not known"],
           [CN, "K-means and fuzzy c-means clustering", "Accuracy 96% to 98%", "Not known"],
           [CN, "k-nearest neighbours", "Accuracy 95.87%", "Not known"],
           [CN, "Deep neural network", "Accuracy 98.21%", "Not known"],
           [CN, "Convolutional network with data augmentation (VGG16, VGG19, Xception)", "Accuracy 92.48%", "Not known"],
           [CN, "Denoising auto-encoder network", "Accuracy 95%", "Not known"],
           ["This work", "Hand-made features (shape, texture, APC, LoG, HDS edge, BEEMD) with a logistic head", "Balanced accuracy 0.875", "Four classes, contiguous folds, embargo 37"],
           ["This work", "DinoBloom-S with low-rank adaptation", f"Balanced accuracy {f3(g_pool['balanced_accuracy'])}", "Four classes, contiguous folds, embargo 37"],
           ["This work", "Frozen DinoBloom-S with attention head", f"Balanced accuracy {f3(pool['balanced_accuracy'])}", "Four classes, contiguous folds, embargo 37"]],
          widths=[1.6, 4.4, 2.4, 2.6], align=["left"] * 4, src=["docs/results/stage_ablation.json", "docs/results/cv_dinobloom_s_frozen_mil.json", "results_for_paper/g01_lora_dinobloom_s/cv_summary.json"])
    d.p("The classifier of this work is the best of the three configurations that were measured with the same folds and embargo. The hand-made features of blocks 2 to 4, which are the natural input of a feature-based classifier "
        "such as the proposed FBPTAT network, reach a balanced accuracy of 0.875 with a logistic head, which is lower than that of the frozen encoder but far above the chance level of 0.25. The first-iteration FBPTAT network of this chapter, which reads the same hand-made features cell by cell, reaches a balanced accuracy of " + f3(FB["pooled"]["balanced_accuracy"]) + ", which is also lower than that of the frozen encoder. "
        "Studies on public leukemia datasets frequently report evaluation on random image-level splits (the literature was not audited systematically), and the protocol of this work differs, so its numbers should not be ranked against theirs. "
        "The evaluation of this chapter has five limits. There are no patient identifiers, and the groups are a proxy. All classes appear to come from different sessions, so classification cannot be separated from the identification of the session. "
        "There is one dataset and no external test set. The pretraining collection of DinoBloom may include related data, which could not be verified. The calibration was fitted and tested on the same dataset.")

    # ------------------------------------------------------------------ 7.6
    d.sec("Summary")
    d.p(f"An attention-based classifier on frozen DinoBloom-S features of isolated cells reaches a balanced accuracy of {f3(pool['balanced_accuracy'])} (95% CI {ci(pci['balanced_accuracy'])}) under session-aware folds with an embargo, "
        f"with a sensitivity of {f3(pool['sensitivity'])} and a specificity of {f3(pool['specificity'])} for the malignant classes, and a calibration error of {f3(pool['ece'])}. Adapting the encoder lowered the balanced accuracy to {f3(g_pool['balanced_accuracy'])}, "
        "the background alone gives a higher accuracy than the isolated cells, and removing near neighbours of the test images lowers the accuracy markedly. The result is an in-dataset measurement and not an estimate for patients in general.")
