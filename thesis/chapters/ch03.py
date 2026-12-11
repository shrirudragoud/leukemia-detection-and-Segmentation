"""Chapter 3: theory and basic design (principles of each block, dataset, baseline)."""
from core import chapter
from data import AUD, CL, DS, SA, SES, f1, f2, f3, pct

FIG = "paper/figures/"
THS = "thesis/figures/"


@chapter(3, "Theory and Basic Design")
def ch3(d):
    per = DS["per_class"]
    rows = {r["variant"]: r for r in SA["rows"]}
    acq = {a["probe"]: a for a in AUD["results"]}

    # ------------------------------------------------------------------ 3.1
    d.sec("Overview")
    d.p("This chapter establishes the principles on which the stages of Figure {F:blocks} are built and describes the dataset and the baseline that the contributions of Chapters 4 to 7 are measured against. "
        "Section 3.2 presents the governing principles: colour normalisation, edge-preserving diffusion, second-order structure, empirical mode decomposition, attention-based multiple-instance pooling "
        "and the measures used to evaluate a classifier. Section 3.3 describes the dataset, the processing chain, the structure of the data with respect to the order of capture, and the accuracy of "
        "simple hand-made features, which serves as the baseline.")

    # ------------------------------------------------------------------ 3.2
    d.sec("Governing principles")
    d.sub("Colour space and stain normalisation")
    d.p("The staining of a smear depends on the stain batch, the staining time, the thickness of the smear and the light source and camera, so the same cell can have different colours on different slides. "
        "Colour is therefore represented in the colour space Lab of the Commission Internationale de l’Éclairage (CIE), in which L^*^ is the lightness from 0 to 100 and a^*^ and b^*^ are the green-red and the blue-yellow axes. "
        "The method of [@reinhard2001] maps the colour distribution of an image to that of a reference by matching the mean and the standard deviation of every channel, as given in Equation {E:reinhard}.")
    d.eq("reinhard", r"\begin{aligned}\mathrm{ch}'&=\bigl(\mathrm{ch}-m_{\mathrm{ch}}(I)\bigr)\,g_{\mathrm{ch}}+m^{\ast}_{\mathrm{ch}},\\ g_{\mathrm{ch}}&=\operatorname{clip}\!\Bigl(\frac{s^{\ast}_{\mathrm{ch}}}{\max\bigl(s_{\mathrm{ch}}(I),\,10^{-3}\bigr)},\,0.25,\,4\Bigr)\end{aligned}")
    d.p("where ch is one of the three Lab channels, *m*~ch~(*I*) and *s*~ch~(*I*) are its mean and standard deviation over the cell pixels of the image *I*, and *m*^∗^~ch~ and *s*^∗^~ch~ are the reference values, "
        "which were fitted once on 20 images. Two details differ from the textbook form. The statistics are computed over the foreground, the pixels darker than the Otsu threshold of the lightness [@otsu1979], "
        "excluding near-black pixels with L^*^ below 8, which belong to scale bars and labels, so the amount of empty background in a field does not change how strongly the cells are rescaled. The gain is clipped to the interval from 0.25 to 4, "
        "and images with too little foreground are left unchanged and flagged. Methods based on the separation of stain vectors are an alternative [@macenko2009; @vahadane2016], and colour augmentation can matter more than "
        "normalisation for the robustness of classifiers [@tellez2019].", noindent=True)
    d.sub("Edge-preserving diffusion")
    d.p("Diffusion filtering treats the image *u* as a concentration that spreads over time. Equation {E:diff} gives the general form, in which the conduction coefficient *g* controls how freely brightness flows.")
    d.eq("diff", r"\frac{\partial u}{\partial t}=\operatorname{div}\bigl(g(|\nabla u|)\,\nabla u\bigr)")
    d.p("If *g* is constant, the equation describes Gaussian smoothing, which blurs edges. [@perona1990] chose a coefficient that decreases with the gradient magnitude, as given in Equation {E:pm}, so that smoothing is inhibited across edges.", noindent=True)
    d.eq("pm", r"g(s)=\frac{1}{1+(s/K)^{2}}")
    d.p("where *K* is a contrast scale. The bilateral filter [@tomasi1998] reaches a similar effect without iteration, by averaging the neighbours of a pixel with weights that decrease with both the spatial distance and the "
        "difference in intensity, as given in Equation {E:bilat}.", noindent=True)
    d.eq("bilat", r"I_f(p)=\frac{1}{W_p}\sum_{q\in\Omega}G_{s}\bigl(\|p-q\|\bigr)\,G_{r}\bigl(|I_p-I_q|\bigr)\,I_q")
    d.p("where Ω is the neighbourhood of the pixel *p*, *G*~s~ and *G*~r~ are Gaussian kernels in space and in intensity and *W*~p~ normalises the weights. Chapter 4 derives the stabilised hybrid scheme from Equations {E:diff} and {E:pm}.", noindent=True)
    d.sub("Second-order structure")
    d.p("The local shape of the intensity surface is described by the matrix of the second derivatives of the Gaussian-smoothed image (the Hessian). Its eigenvalues are the principal curvatures, "
        "which have the closed form of Equation {E:eig}.")
    d.eq("eig", r"\kappa_{1,2}=\frac{I_{xx}+I_{yy}}{2}\pm\sqrt{\Bigl(\frac{I_{xx}-I_{yy}}{2}\Bigr)^{2}+I_{xy}^{2}}")
    d.p("A flat region has two small curvatures, a thin line has one large and one small curvature, and a blob has two large curvatures of the same sign. Multiscale filters that combine the eigenvalues were developed "
        "to enhance vessels [@frangi1998]. The Adaptive Principal Curvature response of Chapter 5 uses the same eigenvalues.", noindent=True)
    d.sub("Empirical mode decomposition")
    d.p("Empirical mode decomposition [@huang1998] splits an image into a finite number of intrinsic mode functions and a residue, as given in Equation {E:emd}.")
    d.eq("emd", r"I(x,y)=\sum_{k=1}^{K}\mathrm{IMF}_k(x,y)+r_K(x,y)")
    d.p("An intrinsic mode function oscillates around zero, with local envelopes that are symmetric around the mean. The first function captures the fastest oscillation and the later functions slower ones, "
        "so the decomposition separates structures by their spatial scale without a predefined basis. Chapter 6 gives the construction that is used in this work.", noindent=True)
    d.sub("Multiple-instance pooling with attention")
    d.p("In a multiple-instance problem, a label belongs to a bag of instances, here the cells of one image, and not to the individual instances. A permutation-invariant pooling combines the instances into one representation, "
        "and a gated attention mechanism learns a weight for each instance [@ilse2018], as given in Equation {E:mil}.")
    d.eq("mil", r"\mathbf{b}=\sum_{k=1}^{K}a_k\,z_k,\qquad a_k\ge 0,\quad \sum_{k=1}^{K}a_k=1")
    d.p("where *z*~k~ is the representation of instance *k*, *a*~k~ is its attention weight and **b** is the representation of the bag, which does not grow with the number of instances. "
        "Chapter 7 specifies the attention function.", noindent=True)
    d.sub("Evaluation measures")
    d.p("Because the classes are unequal in size, the primary measure is the balanced accuracy, the mean of the per-class recalls [@sokolova2009], as given in Equation {E:bacc}.")
    d.eq("bacc", r"\text{balanced accuracy}=\frac1K\sum_{c=1}^{K}\frac{TP_c}{TP_c+FN_c}")
    d.p("where *K* = 4 is the number of classes and *TP*~c~ and *FN*~c~ are the true positives and the false negatives of class *c*. The macro-F1 is the mean over the classes of the harmonic mean of the precision "
        "*P*~c~ and the recall *R*~c~, as given in Equation {E:f1}.", noindent=True)
    d.eq("f1", r"\text{macro-F1}=\frac1K\sum_{c=1}^{K}\frac{2P_cR_c}{P_c+R_c}")
    d.p("For the decision between benign and malignant, the three malignant classes are pooled into the positive class, and the sensitivity and the specificity are given in Equation {E:sens}.", noindent=True)
    d.eq("sens", r"\text{sensitivity}=\frac{TP}{TP+FN},\qquad \text{specificity}=\frac{TN}{TN+FP}")
    d.sub("Independence of training and test data")
    d.p("A measured accuracy estimates the performance on new data only if the test images are independent of the training images. For smears, images of the same slide, patient or session are not independent, "
        "and when a dataset carries no identifier, a random split of images can place such images on both sides of the split. Leakage of this kind is a documented cause of overoptimistic results [@kapoor2023], and blocked "
        "cross-validation is the recognised remedy where observations are dependent [@roberts2017]. Chapter 7 applies it to the order of capture.")

    # ------------------------------------------------------------------ 3.3
    d.sec("Baseline design and results")
    d.sub("Dataset")
    d.p(f"The dataset was released by [@aria2021] and described by [@ghaderzadeh2022]. It contains {DS['n_images']} colour images of peripheral blood smears of {DS['image_width'][0]} × {DS['image_height'][0]} pixels in four classes: "
        "benign hematogones, which are normal immature lymphocyte precursors that resemble lymphoblasts, and three stages of malignant B-cell lymphoblasts, called Early, Pre and Pro. According to the dataset documentation, the images "
        "were labelled by experts with flow cytometry as the reference; this could not be verified here. The composition of the dataset is given in Table {T:dataset}, and example images are shown in Figure {F:classes}.")
    d.tab("dataset", "Composition of the dataset by class.",
          ["Class", "Meaning", "Images", "Share of images (%)"],
          [["Benign", "Hematogones (normal precursors)", str(per["Benign"]["images"]), pct(per["Benign"]["images"] / DS["n_images"])],
           ["Early", "Early pre-B lymphoblasts", str(per["Early"]["images"]), pct(per["Early"]["images"] / DS["n_images"])],
           ["Pre", "Pre-B lymphoblasts", str(per["Pre"]["images"]), pct(per["Pre"]["images"] / DS["n_images"])],
           ["Pro", "Pro-B lymphoblasts", str(per["Pro"]["images"]), pct(per["Pro"]["images"] / DS["n_images"])],
           ["All", "-", str(DS["n_images"]), "100.0"]],
          widths=[1.2, 4, 1.2, 1.8], align=["left", "left", "center", "center"], src=["docs/results/dataset_stats.json"])
    d.fig("classes", FIG + "fig_classes.png", "Example images of the four classes of the dataset, 224 × 224 pixels as supplied. Columns: Benign, Early, Pre, Pro. Differences in background colour and illumination between the classes are visible, as are scale bars of different styles in the image corners.",
          12.5, src=["scripts/make_figures.py"])
    d.p(f"Figure {{F:classes}} shows that the classes differ in the background and the scale bar in addition to the cells. The classes are also unequal in size (Table {{T:dataset}}), and Chapter 5 shows that the number of cells per image differs strongly between them. "
        f"The median sharpness of the images, measured as the variance of the Laplacian of the grey image, is {DS['sharpness_median']:.0f}. Comparison of SHA-256 hashes found {DS['duplicate_groups']} groups of byte-identical images ({DS['images_in_duplicate_groups']} images), "
        "and the images of a group are always kept together.")
    d.sub("Processing chain")
    d.p("The processing chain that connects the stages of the following chapters is shown in Figure {F:pipeline}. The solid path leads to the headline classifier, and the dotted branch produces the hand-made features used for the baseline and for the feature analysis.")
    d.fig("pipeline", FIG + "fig_pipeline.png", "Processing pipeline. Solid arrows show the path used for the headline model; the dotted branch produces the hand-made (tabular) features used in the ablations.",
          14.0, src=["scripts/make_figures.py"])
    d.p("The first stage is the stain normalisation of Equation {E:reinhard}, whose effect is shown in Figure {F:stain}.")
    d.fig("stain", FIG + "stage_1_stain.png", "Stain normalisation of one image of each class. Top: input images. Bottom: the same images after normalisation in the Lab colour space with foreground statistics.",
          14.0, src=["scripts/make_stage_figures.py"])
    bg_raw = acq["background colour, raw image (3 numbers)"]["balanced_accuracy"]
    bg_norm = acq["background colour, after stain normalisation (3 numbers)"]["balanced_accuracy"]
    d.p(f"Figure {{F:stain}} shows that the images of different classes have different background tints before normalisation and that the normalisation reduces but does not remove them. The balanced accuracy with which the background colour alone "
        f"predicts the class changes from {f3(bg_raw)} to {f3(bg_norm)}, whereas chance is 0.25 (Chapter 5).")
    d.sub("Structure of the data in the order of capture")
    d.p("The image files are numbered in the order of capture within each class. If consecutive images originate from the same slide or session, they should be more alike than random images of the same class. "
        "This was measured as the median distance between the background colours of images with adjacent numbers and of random pairs of the same class, as listed in Table {T:session} and shown in Figure {F:session}.")
    d.tab("session", "Median distance between the background colours (Lab, brightest 30% of the pixels) of images with adjacent capture numbers and of random pairs of the same class.",
          ["Class", "Images", "Adjacent numbers", "Random pairs", "Ratio"],
          [[c, str(SES[c]["n"]), f2(SES[c]["median_adjacent"]), f2(SES[c]["median_random"]), f2(SES[c]["ratio"])] for c in CL],
          widths=[1.2, 1, 1.6, 1.6, 1], align=["left", "center", "center", "center", "center"], src=["docs/results/session_structure.json", "scripts/analysis_session.py"])
    d.fig("session", FIG + "fig_session.png", "Capture-order structure of the dataset: median colour distance of the image backgrounds for adjacent capture numbers (dark bars) and for random pairs of the same class (hatched bars).",
          10.0, src=["docs/results/session_structure.json", "scripts/make_figures.py"])
    d.p(f"In the Early, Pre and Pro classes, images with adjacent numbers are clearly more alike than random pairs: the ratio is {SES['Early']['ratio']:.2f}, {SES['Pre']['ratio']:.2f} and {SES['Pro']['ratio']:.2f} (Table {{T:session}}, Figure {{F:session}}), and the Benign class shows no such structure "
        f"(ratio {SES['Benign']['ratio']:.2f}). The numbering therefore follows the order of capture, and neighbouring numbers probably belong to the same slide or session. This is a statement about the order of capture, and not about patients, because no patient identifiers exist.")
    d.sub("Baseline")
    d.p("The baseline is the classification with hand-made measurements of the cells, in the manner of classical analysis of blood smears: shape measures, texture measures from the grey-level co-occurrence matrix (GLCM) [@haralick1973] "
        "and the entropy. A logistic classifier received the image-mean values of the groups, and it was evaluated with five contiguous folds with an embargo of 37 capture numbers (Chapter 7) and three rotations of the fold boundaries. "
        "The results are listed in Table {T:baseline}.")
    d.tab("baseline", "Baseline: balanced accuracy of a logistic classifier on hand-made per-cell features (image mean). The chance level is 0.25.",
          ["Feature group", "Number of features", "Balanced accuracy"],
          [[lab, str(rows[key]["n_features"]), f3(rows[key]["balanced_accuracy"])] for key, lab in
           [("shape (morphological)", "Shape"), ("texture (GLCM, entropy)", "Texture (GLCM, entropy)"), ("shape + texture", "Shape and texture")]],
          widths=[4, 2, 2], align=["left", "center", "center"], src=["docs/results/stage_ablation.json"])
    d.p(f"Shape alone reaches {f3(rows['shape (morphological)']['balanced_accuracy'])} and texture alone {f3(rows['texture (GLCM, entropy)']['balanced_accuracy'])}; their combination reaches {f3(rows['shape + texture']['balanced_accuracy'])}, "
        "well above the chance level but far from a reliable classification. This value is the starting point for the additional measurements of Chapters 4 to 6, and it shows the accuracy that hand-made morphological features alone can reach on this dataset.")
