"""Chapter 5: APC structure response, colour-based cell segmentation and shortcut neutralisation (block 3)."""
from core import CITATION_NEEDED as CN, chapter
from data import AUD, CL, DS, FS, SA, SE, TEST, f1, f2, f3, pct

FIG = "paper/figures/"
THS = "thesis/figures/"


@chapter(5, "Adaptive Principal Curvature Structure Detection and Cell Segmentation")
def ch5(d):
    per = DS["per_class"]
    audit = {a["probe"]: a for a in AUD["results"]}
    bg_raw = audit["background colour, raw image (3 numbers)"]["balanced_accuracy"]
    bg_norm = audit["background colour, after stain normalisation (3 numbers)"]["balanced_accuracy"]
    corner_raw = audit["scale-bar corner patch, raw image"]["balanced_accuracy"]
    bg_clean = audit["background colour of rgb_clean (sanity: constant)"]["balanced_accuracy"]
    corner_clean = audit["corner patch of rgb_clean (sanity: constant)"]["balanced_accuracy"]
    cell_norm = audit["mean cell colour, stain-normalised (3 numbers)"]["balanced_accuracy"]
    cell_wb = audit["mean cell colour, white-balanced rgb_clean (3 numbers)"]["balanced_accuracy"]
    rows_sa = {r["variant"]: r for r in SA["rows"]}

    # ------------------------------------------------------------------ 5.1
    d.sec("Overview and related work")
    d.p("Peripheral blood smears contain red cells, platelets, background and the white cells that are to be classified. Reliable detection of the white cells "
        "is therefore required before any cell can be examined individually. Hessian-based multiscale filters enhance line-like and tubular structures by "
        "combining the eigenvalues of the second-derivative matrix of the image, as in the vesselness measure of [@frangi1998]. The Adaptive Principal "
        f"Curvature (APC) method of the project proposal combines the largest and the smallest principal curvature of the image in a similar way {CN}. "
        "Classical cell segmentation relies on a global threshold [@otsu1979] followed by a watershed transform that separates touching objects [@meyer1990], "
        "and more recent methods learn the segmentation from annotated masks, for example with encoder-decoder networks [@ronneberger2015], star-convex polygons "
        "[@schmidt2018] or generalist models [@stringer2021].")
    d.p("Two properties of blood smears limit these approaches. First, vessel-enhancement filters were developed for vessels, which a smear does not contain, "
        "so the response of such a filter in a smear describes cell boundaries and thin structures instead. Second, an earlier version of the pipeline that thresholded "
        "the inverted grey image merged the red cells with the white cells, because both are darker than the background (documented in the technical report of that version). A further difficulty is specific to the dataset: "
        f"the colour of the background alone predicts the class with a balanced accuracy of {f3(bg_raw)}, whereas chance is 0.25, because the classes were imaged under different conditions.")
    d.p("In this chapter, we report a structure and segmentation stage with three parts. An APC response layer, together with Laplacian-of-Gaussian (LoG) and Canny layers, "
        "describes the local structure of the image. A colour-based segmentation isolates every white cell, and a shortcut neutralisation replaces everything outside the cells by a "
        "constant colour, so that a classifier receives only cell pixels.")

    # ------------------------------------------------------------------ 5.2
    d.sec("Design and operation")
    d.sub("APC response layer")
    d.p("The response is computed from the denoised grey image *I* scaled to [0, 1]. At every pixel, the Hessian matrix of the Gaussian-smoothed image of scale σ is "
        "formed, and its two eigenvalues are the principal curvatures κ~1~ ≥ κ~2~, as given in Equation {E:hessian}.")
    d.eq("hessian", r"H=\begin{pmatrix}I_{xx}&I_{xy}\\ I_{xy}&I_{yy}\end{pmatrix}_{\sigma},\qquad \kappa_1\ge\kappa_2\ \text{are the eigenvalues of }H")
    d.p("The APC response of Equation {E:apc} combines the absolute values of the two curvatures with the weight α.")
    d.eq("apc", r"\mathrm{APC}=\operatorname{clip}\Bigl(\sigma^{2}\,g_{A}\,\bigl[\alpha\,|\kappa_{2}|+(1-\alpha)\,|\kappa_{1}|\bigr],\;0,\;1\Bigr)")
    d.p("where *g*~A~ is a fixed gain. The factor σ^2^ normalises the response across scales. The gain is a constant of the configuration and not a function of the image, "
        "because a per-image rescaling would stretch the noise of an empty field to the same level as a real cell edge. The LoG layer is the scale-normalised absolute "
        "Laplacian of the Gaussian-smoothed image, as given in Equation {E:log}.", noindent=True)
    d.eq("log", r"\mathrm{LoG}=\operatorname{clip}\Bigl(\sigma_L^{2}\,g_{L}\,\bigl|\nabla^{2}\bigl(G_{\sigma_L}*I\bigr)\bigr|,\;0,\;1\Bigr)")
    d.p("The Canny edge map [@bradski2000] uses a high threshold computed from the Otsu threshold of the grey image and a low threshold equal to half of it. "
        "The values of the parameters of the three layers are listed in Table {T:apc_par}.", noindent=True)
    d.tab("apc_par", "Parameters of the response layers.",
          ["Layer", "Parameter", "Value", "Unit"],
          [["APC", "Scale σ", "2.5", "pixels"], ["APC", "Weight α", "0.6", "dimensionless"], ["APC", "Gain *g*~A~", "12", "dimensionless"],
           ["LoG", "Scale σ~L~", "4.0", "pixels"], ["LoG", "Gain *g*~L~", "5", "dimensionless"],
           ["Canny", "Ratio of low to high threshold", "0.5", "dimensionless"]],
          widths=[1.2, 3, 1.2, 1.8], align=["left", "left", "center", "left"], src=["src/leukemia_pp/config.py (ResponseConfig)"])
    d.sub("Cell and nucleus segmentation")
    d.p("The segmentation uses colour instead of darkness. White cells, and blasts in particular, are strongly magenta or purple, whereas red cells and the background are pale "
        "and grey-blue, so the a^*^ axis of the CIE Lab colour space separates them with a large margin. The a^*^ channel is smoothed with a Gaussian of 1 pixel, and the foreground "
        "is the set of pixels above the threshold of Equation {E:thr}.")
    d.eq("thr", r"T=\max\bigl(T_{\mathrm{Otsu}}(a_s),\,T_{\min}\bigr),\qquad \text{foreground}=\{a_s>T\}")
    d.p("where *a*~s~ is the smoothed a^*^ channel, *T*~Otsu~ is the threshold of Otsu's method and *T*~min~ = 8 is an absolute floor, below which a pixel is never a white cell. "
        "The foreground is opened with a disc of radius 1 pixel, objects smaller than 120 pixels are removed and holes are filled. Each connected component is split by a "
        "marker-controlled watershed on the negative distance transform, with the maxima of the distance transform of depth 1.5 pixels as markers. A split is accepted "
        "only if every resulting piece contains at least 120 pixels, which prevents the over-segmentation of a single cell. Cells that touch the image border are kept and flagged.", noindent=True)
    d.p("Within each cell, the nucleus is searched only in the interior, that is, the cell eroded by 2 pixels, because the smoothing of the rim makes it brighter and every cell would otherwise "
        "appear to have two intensity classes. Otsu's threshold is computed on the smoothed L^*^ channel of the interior. A nucleus is accepted only if the mean L^*^ of the two classes differs by at least "
        "8 units, if it contains at least 30 pixels and if it covers at least 5% of the cell. When any condition fails, no nucleus is reported for the cell. The parameters are listed in Table {T:seg_par}.")
    d.tab("seg_par", "Parameters of the segmentation stage.",
          ["Parameter", "Value", "Unit"],
          [["Smoothing scale of the a^*^ channel", "1", "pixels"], ["Absolute threshold floor *T*~min~", "8", "a^*^ units"],
           ["Opening radius", "1", "pixels"], ["Minimum cell area", "120", "pixels"], ["Depth of the distance-transform maxima", "1.5", "pixels"],
           ["Erosion of the cell before the nucleus search", "2", "pixels"], ["Minimum L^*^ contrast between nucleus and cytoplasm", "8", "L^*^ units"],
           ["Minimum nucleus area", "30", "pixels"], ["Minimum nucleus share of the cell area", "0.05", "dimensionless"]],
          widths=[5, 1.2, 1.8], align=["left", "center", "left"], src=["src/leukemia_pp/config.py (SegmentationConfig)"])
    d.sub("Shortcut neutralisation and cell isolation")
    d.p("The neutralisation removes the information that identifies the acquisition and not the cell. The cell mask is dilated by 2 pixels to give the keep mask *K*. "
        "The background colour **b** is the median Lab value of the brighter half of the pixels outside *K*, which excludes the rims of red cells and debris. If at least 200 such pixels exist, "
        "the L^*^ channel is multiplied by a gain that brings the background to the neutral lightness *L*~0~ = 92, and the a^*^ and b^*^ channels are shifted so that the background becomes neutral, "
        "as given in Equation {E:wb}.")
    d.eq("wb", r"\begin{aligned}L'&=\operatorname{clip}\bigl(g\,L,\,0,\,100\bigr),\qquad a'=a-a_b,\qquad b'=b-b_b,\\ g&=\operatorname{clip}\!\Bigl(\frac{L_0}{L_b},\,0.7,\,1.3\Bigr)\end{aligned}")
    d.p("All pixels outside *K* are then set to the colour (*L*~0~, 0, 0). A grey version that keeps only L^*^/100 is also produced. Finally, a square window is cut around the bounding box of each cell, "
        "with the side given by Equation {E:crop}.")
    d.eq("crop", r"s=\operatorname{round}\bigl[(1+2m)\,\max(\Delta y,\Delta x)\bigr]")
    d.p("where Δ*y* and Δ*x* are the height and the width of the bounding box and *m* = 0.25 is the margin. Where the window leaves the image, it is padded with the neutral colour. "
        "All pixels except those of the cell itself, dilated by 2 pixels, are replaced by the neutral colour, so that neighbouring cells do not appear in the crop. "
        "The window is stored at 128 × 128 pixels and resized to 112 × 112 pixels for the encoder, a multiple of the 14-pixel patch size of the vision transformer used in Chapter 7.", noindent=True)

    # ------------------------------------------------------------------ 5.3
    d.sec("Results")
    d.p("The response layers of one image are shown in Figure {F:layers}, in which the denoised grey image is followed by the APC response, the LoG response and the Canny edges.")
    d.fig("layers", FIG + "stage_4_layers.png", "Response layers of one image of the Early class. From left to right: denoised grey image, adaptive principal curvature, Laplacian of Gaussian and Canny edges.",
          14.0, src=["scripts/make_stage_figures.py"])
    d.p("The APC response is high along cell outlines and thin structures and low inside flat regions (Figure {F:layers}), which agrees with the role of a boundary-sensitive map. "
        "Its use is limited to per-cell statistics, as described in Chapter 6. The segmentation of three images with touching cells is shown in Figure {F:seg_ex}.")
    d.fig("seg_ex", FIG + "fig_examples.png", "Cell segmentation. Left column: stain-normalised input. Right column: detected cell boundaries (green). Touching cells are split by the watershed step (middle row). Border-touching cells are retained and flagged.",
          9.5, src=["scripts/make_figures.py"])
    d.p("Figure {F:seg_ex} shows that, in these examples, the red cells are not detected and touching white cells are separated. The intermediate results for one image of each class are shown in Figure {F:seg_stage}, "
        "from the smoothed a^*^ score to the cell instances and the cell and nucleus outlines.")
    d.fig("seg_stage", FIG + "stage_6_segmentation.png", "Segmentation for one image of each class. Top: smoothed a^*^ score. Middle: cell instances after watershed splitting (random colours; border-touching cells included). Bottom: cell (green) and nucleus (yellow) outlines on the denoised image.",
          13.0, src=["scripts/make_stage_figures.py"])
    d.p(f"The outcome of the segmentation on the complete dataset is summarised in Table {{T:cells}}, in which the number of cells per image is given as the mean and the standard deviation (SD). The stage processed all {DS['n_images']} images with {DS['n_failed']} failures and found {DS['n_cells']} cells.")
    d.tab("cells", "Segmentation outcome by class: cells found, cells per image, median cell area, share of cells touching the image border and share of cells for which a nucleus mask was returned.",
          ["Class", "Images", "Cells", "Cells per image (mean ± SD)", "Median cell area (px)", "Border-touching cells (%)", "Nucleus found (%)"],
          [[c, str(per[c]["images"]), str(per[c]["cells"]), f"{per[c]['cells_per_image_mean']:.1f} ± {per[c]['cells_per_image_sd']:.1f}", f"{per[c]['cell_area_median']:.0f}",
            pct(per[c]["border_cell_frac"]), pct(per[c]["nucleus_found_frac"])] for c in CL]
          + [["All", str(DS["n_images"]), str(DS["n_cells"]), f"{DS['n_cells'] / DS['n_images']:.1f}", f"{DS['cell_area_median']:.0f}", "-", pct(DS["nucleus_found_frac"])]],
          widths=[1.1, 1, 1, 2, 1.4, 1.6, 1.4], align=["left", "right", "right", "center", "right", "right", "right"],
          src=["docs/results/dataset_stats.json"])
    d.p(f"The Pre class contains about {per['Pre']['cells_per_image_mean'] / per['Pro']['cells_per_image_mean']:.1f} times as many cells per image as the Pro class ({per['Pre']['cells_per_image_mean']:.1f} against {per['Pro']['cells_per_image_mean']:.1f}). "
        f"A nucleus was returned for only {pct(DS['nucleus_found_frac'])}% of all cells, and the quality control flagged {DS['qc_flag_counts']['no_nuclei_resolved']} images in which no nucleus was resolved and "
        f"{DS['qc_flag_counts']['mostly_border_cells']} images in which most cells touch the border. Because of this high failure rate, nuclear measurements, for example the nucleus-to-cell area ratio, "
        "are not used for classification, and no values were imputed.")
    d.p("The cleaned image, in which everything outside the dilated cells is replaced by the neutral colour and the cells are white-balanced, is shown in Figure {F:clean}.")
    d.fig("clean", FIG + "stage_7_neutralise.png", "Shortcut neutralisation. Top: stain-normalised images. Bottom: the same images with everything outside the cells replaced by a neutral fill and the cells white-balanced.",
          14.0, src=["scripts/make_stage_figures.py"])
    d.p("The isolated crops that are passed to the encoder are shown in Figure {F:crops} for one image of the Early class.")
    d.fig("crops", FIG + "stage_7b_crops.png", "Outputs for one image of the Early class: the neutralised image, its grey version and the isolated 112 × 112 pixel crops of the first four cells.",
          14.0, src=["scripts/make_stage_figures.py"])
    d.p("The effect of the neutralisation was measured with a shortcut audit. A random-forest classifier received only a single quantity, for example the mean background colour or a patch of "
        "the image corner that contains the scale bar, and its balanced accuracy was determined under five-fold cross-validation over blocks of 37 consecutive capture numbers (three seeds). "
        "The result is shown in Figure {F:audit}, and the complete list is given in Appendix B.")
    d.fig("audit", THS + "c_audit.png", "Shortcut audit: balanced accuracy of a random-forest classifier that sees only the named quantity (chance level 0.25).",
          14.0, src=["docs/results/audit_full_dataset.json", "thesis/scripts/make_charts.py"])
    d.p(f"Figure {{F:audit}} shows that the background colour alone predicts the class with a balanced accuracy of {f3(bg_raw)} for the raw images and {f3(bg_norm)} after stain normalisation, and that the scale-bar "
        f"corner patch reaches {f3(corner_raw)}. After neutralisation, the background colour is constant and the probe returns exactly the chance level ({f3(bg_clean)}), and the corner patch "
        f"drops to {f3(corner_clean)}. The mean colour of the cells, however, still predicts the class with {f3(cell_norm)} before and {f3(cell_wb)} after white balancing. "
        "The neutralisation therefore removes the background cues, but the cell colour can still reflect the staining and the session in addition to the disease.")
    d.p("The per-cell measurements of the cells that do not touch the border are summarised in Table {T:feat}.")
    fe = FS["features"]
    names = [("cell_area", "Cell area (px)", 0), ("cell_eq_diameter", "Equivalent diameter (px)", 1), ("cell_aspect_ratio", "Aspect ratio", 2), ("cell_solidity", "Solidity", 2),
             ("cell_circularity", "Circularity", 2), ("cell_L_mean", "Mean L^*^", 1), ("cell_a_mean", "Mean a^*^", 1), ("cell_b_mean", "Mean b^*^", 1),
             ("cell_glcm_contrast", "GLCM contrast", 2), ("cell_glcm_homogeneity", "GLCM homogeneity", 2), ("cell_entropy", "Entropy", 2),
             ("cell_apc_mean", "Mean APC response", 2), ("cell_log_mean", "Mean LoG response", 2)]
    q = lambda v, k: f"{v['median']:.{k}f} ({v['q25']:.{k}f} to {v['q75']:.{k}f})"  # noqa: E731
    d.tab("feat", "Per-cell features by class (median and interquartile range, in parentheses) for cells that do not touch the image border. GLCM: grey-level co-occurrence matrix.",
          ["Feature"] + [f"{c} (n = {FS['per_class_n'][c]})" for c in CL],
          [[lab] + [q(fe[key][c], k) for c in CL] for key, lab, k in names],
          widths=[2.2, 2, 2, 2, 2], align=["left", "center", "center", "center", "center"], src=["docs/results/feature_stats.json"])
    area = {c: fe["cell_area"][c]["median"] for c in CL}
    a_med = {c: fe["cell_a_mean"][c]["median"] for c in CL}
    d.p(f"The median cell area is smallest in the Benign class ({area['Benign']:.0f} px) and largest in the Early class ({area['Early']:.0f} px). The outline measures aspect ratio, solidity and circularity are nearly identical in the four classes. "
        f"The colour differs more: the median a^*^ value is {a_med['Pre']:.1f} in the Pre class, {a_med['Benign']:.1f} in the Benign class, {a_med['Early']:.1f} in the Early class and {a_med['Pro']:.1f} in the Pro class. "
        "The statistics are descriptive; cells of the same image are not independent, so no significance tests are given.")

    # ------------------------------------------------------------------ 5.4
    d.sec("Implementation and measurement")
    d.p("The stage is implemented in Python with the libraries scikit-image [@vanderwalt2014] and OpenCV [@bradski2000]. All parameters belong to a frozen configuration object whose hash is stored with every output, "
        f"and the preprocessing of the {DS['n_images']} images took {DS['run_seconds'] / 60:.1f} minutes. The measured time of the segmentation, the feature extraction and the three response layers together is "
        f"{1000 * SE['seconds_per_image']['segment+features+layers']:.1f} ms per image on a CPU. Automated tests with synthetic fields of known geometry cover the segmentation, the neutralisation and the response layers, "
        f"and the complete test suite of {TEST['passed']} tests passed with {TEST['failed']} failures.")
    d.p("The dataset contains no ground-truth masks, so the segmentation could not be scored by overlap measures such as the Sørensen-Dice score or the Jaccard score, and no claim is made about "
        "its accuracy. It was checked on example images (Figures {F:seg_ex} and {F:seg_stage}) and by consistency tests, and the quality-control counts of Table {T:cells} document where it fails, "
        "above all in the nucleus step. The audit of Figure {F:audit} is the measurement of the neutralisation: the intended removal of the background cue is confirmed by the chance-level result, "
        "and the remaining cell-colour cue is quantified instead of being assumed away.")

    # ------------------------------------------------------------------ 5.5
    d.sec("Comparison with existing work")
    d.p("Table {T:seg_cmp} places the segmentation of this chapter next to the approaches mentioned in Section 5.1. Only the properties that follow from the method descriptions are compared, "
        "because no common ground truth is available to compare accuracy.")
    d.tab("seg_cmp", "Segmentation approaches: principle and need for annotated masks.",
          ["Approach [reference]", "Principle", "Annotated masks needed to train", "Used in this work"],
          [["Global threshold on the grey image [@otsu1979]", "Single intensity threshold", "No", "No: merged red and white cells in an earlier version"],
           ["Watershed transform [@meyer1990]", "Flooding of the distance transform from markers", "No", "Yes, to split touching cells"],
           ["U-Net [@ronneberger2015]", "Encoder-decoder network", "Yes", "No"],
           ["Star-convex polygons [@schmidt2018]", "Learned polygon prediction for each object", "Yes", "No"],
           ["Cellpose [@stringer2021]", "Generalist network trained on many cell types", "Yes, for training of the model", "No"],
           ["Colour threshold on a^*^ with watershed (this work)", "Threshold of the a^*^ channel, then watershed", "No", "Yes"]],
          widths=[3.2, 3, 2, 2.8], align=["left"] * 4, src=["src/leukemia_pp/segmentation.py"])
    d.p("The proposed combination needs no annotation, which suits a dataset without masks. Its disadvantage is that its accuracy is unmeasured, whereas the learned methods could be "
        "evaluated if masks were available.")
    d.p(f"Within this work, the usefulness of the structure layers can be compared through the balanced accuracy of a logistic classifier on image-mean features of each group, "
        f"under contiguous folds with an embargo of 37 capture numbers (Table {{T:layer_cmp}}). The chance level is 0.25.")
    d.tab("layer_cmp", "Balanced accuracy of a logistic classifier that receives only one group of hand-made per-cell features (image mean).",
          ["Feature group", "Number of features", "Balanced accuracy"],
          [[lab, str(rows_sa[key]["n_features"]), f3(rows_sa[key]["balanced_accuracy"])] for key, lab in
           [("shape (morphological)", "Shape"), ("texture (GLCM, entropy)", "Texture (GLCM, entropy)"), ("APC response layer", "APC response layer"), ("LoG response layer", "LoG response layer")]],
          widths=[4, 2, 2], align=["left", "center", "center"], src=["docs/results/stage_ablation.json"])
    d.p(f"The APC layer ({f3(rows_sa['APC response layer']['balanced_accuracy'])}) is more informative than the LoG layer ({f3(rows_sa['LoG response layer']['balanced_accuracy'])}) and than the shape measures "
        f"({f3(rows_sa['shape (morphological)']['balanced_accuracy'])}), with the texture features ({f3(rows_sa['texture (GLCM, entropy)']['balanced_accuracy'])}) the highest of the four, each from only three to ten numbers.")

    # ------------------------------------------------------------------ 5.6
    d.sec("Summary")
    d.p(f"An APC structure layer, a colour-based cell segmentation and a shortcut neutralisation were designed and run on all {DS['n_images']} images, producing {DS['n_cells']} isolated cell crops. "
        f"The neutralisation reduces the background cue from a balanced accuracy of {f3(bg_raw)} to the chance level, but the cell colour still predicts the class with {f3(cell_wb)}. "
        "Nucleus segmentation succeeded for only a minority of cells, and the accuracy of the segmentation could not be scored because no masks exist.")
