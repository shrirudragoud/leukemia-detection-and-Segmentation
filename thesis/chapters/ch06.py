"""Chapter 6: bidimensional ensemble empirical mode decomposition and pure-IMF selection (block 4)."""
from core import CITATION_NEEDED as CN, chapter
from data import CL, DS, SA, SE, SL, TEST, f1, f2, f3

FIG = "paper/figures/"
THS = "thesis/figures/"


@chapter(6, "Bidimensional Ensemble Empirical Mode Decomposition and Pure-IMF Selection")
def ch6(d):
    be = SE["beemd_example"]
    sel = SA["imf_selection"]
    rows = SA["rows"]
    r = {x["variant"]: x for x in rows}
    secs = SE["seconds_per_image"]
    total_ms = 1000 * sum(secs.values())

    # ------------------------------------------------------------------ 6.1
    d.sec("Overview and related work")
    d.p("Cells in a smear appear at several spatial scales: the fine granularity of the chromatin, the outline of the nucleus and the extent of the whole cell, on top of a slowly varying "
        "illumination. Empirical Mode Decomposition (EMD) splits a signal into Intrinsic Mode Functions (IMFs), ordered from fast to slow oscillation, and a residue, without a predefined basis [@huang1998]. "
        "The Ensemble Empirical Mode Decomposition (EEMD) averages the decompositions of several noise-perturbed copies of the signal to reduce the mixing of scales between modes [@wu2009]. For images, a fast "
        "bidimensional method builds the envelopes with order-statistic filters whose window follows the spacing of the extrema, instead of interpolating scattered points [@bhuiyan2008].")
    d.p("The project proposal names a Fast Bidimensional Empirical Mode Decomposition (FBEMD), the bidimensional ensemble variant (BEEMD) and the selection of pure IMFs as the feature source of the classifier "
        f"{CN}. The cited methods do not define when a mode is pure, so the criterion used here is a design choice of this work.")
    d.p("In this chapter, we report a BEEMD with order-statistic envelopes and an interpretable selection rule for pure IMFs, which is based on the characteristic spatial scale and the energy of each mode. "
        "The implementation combines the fast envelope construction with the ensemble averaging, so that both aspects named in the proposal are covered, and the decomposition is deterministic because the noise is seeded.")

    # ------------------------------------------------------------------ 6.2
    d.sec("Design and operation")
    d.sub("Decomposition")
    d.p("The input is the luminance of the stain-normalised image, L^*^ divided by 100, without denoising. The decomposition into *K* modes is given in Equation {E:emd_sum}.")
    d.eq("emd_sum", r"I(x,y)=\sum_{k=1}^{K}\mathrm{IMF}_k(x,y)+r_K(x,y)")
    d.p("where *r*~K~ is the residue, which contains the illumination and the slowest structures. The residue is defined as the difference between the image and the sum of the modes, so that the reconstruction is exact "
        "whatever the number of modes that were found. Each mode is extracted by sifting. The local maxima and minima of the current function *h* are detected in a 3 × 3 neighbourhood, and the upper and lower "
        "envelopes are formed by a maximum or minimum filter followed by a mean filter of the same window, as given in Equation {E:sift}.")
    d.eq("sift", r"\begin{aligned}h_{j+1}&=h_j-\tfrac12\bigl(e^{\max}_j+e^{\min}_j\bigr),\\ e^{\max}_j&=\mathcal{U}_w\bigl(\mathcal{M}^{\max}_w h_j\bigr),\qquad e^{\min}_j=\mathcal{U}_w\bigl(\mathcal{M}^{\min}_w h_j\bigr)\end{aligned}")
    d.p("where 𝓜^max^~w~ and 𝓜^min^~w~ are the maximum and the minimum filter of window *w* and 𝓤~w~ is the mean filter. The window follows the spacing of the extrema, as given in Equation {E:win}.", noindent=True)
    d.eq("win", r"w=\max\bigl(3,\ \operatorname{odd}(\operatorname{round}(d))\bigr),\qquad d=\min\bigl(d_{\max},\,d_{\min}\bigr)")
    d.p("where *d*~max~ and *d*~min~ are the median distances from each maximum or minimum to its nearest neighbour of the same kind, and odd(·) leaves an odd integer unchanged and maps an even integer to the next odd integer. "
        "The sifting stops when the normalised squared change of Equation {E:sd} falls below a tolerance or after a maximum number of sifts.", noindent=True)
    d.eq("sd", r"\mathrm{SD}_j=\frac{\sum_{x,y}\bigl(h_j-h_{j+1}\bigr)^{2}}{\sum_{x,y}h_j^{2}}<\varepsilon_{\mathrm{SD}}")
    d.sub("Ensemble averaging")
    d.p("The decomposition is repeated for *N* copies of the image to which noise is added in cancelling pairs, and the *k*-th modes are averaged, as given in Equation {E:ens}.")
    d.eq("ens", r"\mathrm{IMF}_k=\frac1N\sum_{i=1}^{N}\mathrm{IMF}_k^{(i)},\qquad I^{(i)}=I\pm\eta,\quad \eta=a\,\mathrm{std}(I)\,\mathcal{N}(0,1)")
    d.p("where *a* is the noise amplitude as a fraction of the standard deviation of the image. The signs of the added noise alternate between consecutive realisations so that the injected noise cancels in the mean, "
        "and a mode that is missing in a realisation contributes zero. The random generator is seeded, which makes the result reproducible.", noindent=True)
    d.sub("Selection of pure modes")
    d.p("A mode is regarded as pure detail if it describes structure at the scale of cells and not pixel noise or illumination drift. The characteristic spatial period of mode *k* is the inverse of the radial "
        "centroid of its power spectrum, as given in Equation {E:period}.")
    d.eq("period", r"P_k=\frac{1}{\bar f_k},\qquad \bar f_k=\frac{\sum_{\mathbf f}\|\mathbf f\|\,\bigl|F_k(\mathbf f)\bigr|^{2}}{\sum_{\mathbf f}\bigl|F_k(\mathbf f)\bigr|^{2}}")
    d.p("where *F*~k~ is the Fourier transform of the mode after removal of its mean and multiplication by a Hann window, which avoids the leakage that a slow ramp would otherwise produce, and "
        "‖**f**‖ is the radial frequency in cycles per pixel. The selection rule of Equation {E:rule} keeps a mode if its period lies in a plausible band and if it carries a minimum share of the detail energy.")
    d.eq("rule", r"\begin{aligned}\text{keep IMF}_k&\iff P_{\min}\le P_k\le P_{\max}\ \ \text{and}\ \ \frac{E_k}{\sum_j E_j}\ge \theta,\\ E_k&=\sum_{x,y}\mathrm{IMF}_k(x,y)^{2}\end{aligned}")
    d.p("The kept modes are summed into the pure-IMF image. The parameters of the stage are listed in Table {T:beemd_par}.", noindent=True)
    d.tab("beemd_par", "Parameters of the BEEMD stage and of the pure-IMF selection.",
          ["Parameter", "Symbol", "Value", "Unit"],
          [["Number of modes", "*K*", "4", "modes"], ["Ensemble size", "*N*", "8", "realisations"], ["Noise amplitude", "*a*", "0.2", "fraction of the image standard deviation"],
           ["Maximum number of sifts", "-", "8", "sifts"], ["Sifting tolerance", "ε~SD~", "0.2", "dimensionless"], ["Minimum period", "*P*~min~", "3", "pixels"],
           ["Maximum period", "*P*~max~", "48", "pixels"], ["Minimum energy share", "θ", "0.01", "dimensionless"], ["Random seed", "-", "0", "-"]],
          widths=[3.2, 1.1, 1, 3], align=["left", "center", "center", "left"], src=["src/leukemia_pp/config.py (BEEMDConfig)", "src/leukemia_pp/emd.py"])
    d.sub("Features")
    d.p("For every cell, the mean, the standard deviation and the mean over the outer rim of 2 pixels of the pure-IMF image are computed, together with the energy of each of the four modes inside the cell, "
        "defined as the mean of the squared mode over the cell. This gives seven numbers per cell, three for the pure-IMF layer and four for the mode energies.")

    # ------------------------------------------------------------------ 6.3
    d.sec("Results")
    d.p("The decomposition of one image of the Early class into four modes and a residue is shown in Figure {F:beemd}. The title of each mode gives its characteristic period, its share of the "
        "detail energy and whether the selection rule keeps it.")
    d.fig("beemd", FIG + "stage_5_beemd.png", "BEEMD and pure-IMF selection for the luminance of an image of the Early class. The four IMFs are ordered from fine to coarse. Also shown are the residue, the sum of the selected (pure) modes and the difference between the input and the sum of all modes and the residue, which is zero up to rounding.",
          14.0, src=["docs/results/stage_examples.json", "scripts/make_stage_figures.py"])
    d.p("The numerical values for this image are listed in Table {T:beemd_ex}.")
    d.tab("beemd_ex", "Decomposition of the example image of Figure {F:beemd}.",
          ["Quantity", "IMF 1", "IMF 2", "IMF 3", "IMF 4"],
          [["Characteristic period (pixels)"] + [f1(x) for x in be["period_px"]],
           ["Share of the detail energy (%)"] + [f1(100 * x) for x in be["energy_frac"]],
           ["Kept as pure"] + ["yes" if x else "no" for x in be["selected"]]],
          widths=[3.4, 1, 1, 1, 1], align=["left", "center", "center", "center", "center"], foot=f"Largest reconstruction error: {be['max_reconstruction_error']:.2e}.",
          src=["docs/results/stage_examples.json"])
    d.p(f"Figure {{F:beemd}} and Table {{T:beemd_ex}} show that the periods increase from {be['period_px'][0]:.1f} to {be['period_px'][3]:.1f} pixels from the first to the fourth mode, and that the reconstruction "
        f"error is {be['max_reconstruction_error']:.1e}, which is zero up to rounding. Over the complete dataset of {sel['n_images']} images, the first mode was kept in {100 * sel['selected_fraction_per_mode'][0]:.2f}% of the images and each of the "
        f"other three modes in {100 * sel['selected_fraction_per_mode'][1]:.0f}% of the images, and there was no image in which no mode was kept. With the chosen thresholds, the rule therefore removes almost "
        "no mode and acts nearly as a pass-through on this dataset.")
    d.p("The cell-level energies of the modes differ between the classes (Table {T:imf_cls}). The statistics are computed for the cells that do not touch the image border.")
    med = SL["medians"]
    d.tab("imf_cls", "Per-cell BEEMD features by class (median over cells).",
          ["Feature"] + CL,
          [["Mean of the pure-IMF image"] + [f"{med['cell_imf_pure_mean'][c]['median']:.3f}" for c in CL]]
          + [[f"Energy of IMF {k}"] + [f"{med[f'cell_imf{k}_energy'][c]['median']:.4f}" for c in CL] for k in (1, 2, 3, 4)],
          widths=[3, 1.2, 1.2, 1.2, 1.2], align=["left", "center", "center", "center", "center"], src=["docs/results/stage_layer_stats.json"])
    d.p("The class differences are small compared with the spread within each class, so no single mode separates the classes. Their joint contribution was measured with a classifier on hand-made features. "
        "A logistic classifier received the image-mean features of one group or of a combination of groups, and was evaluated with five contiguous folds with an embargo of 37 capture numbers and three rotations "
        "of the fold boundaries. The result is shown in Figure {F:stage_abl} and Table {T:stage_abl}.")
    d.fig("stage_abl", THS + "c_stage_ablation.png", "Balanced accuracy of a logistic classifier on hand-made features (chance level 0.25). (a) Each feature group alone. (b) Groups added step by step.",
          14.0, src=["docs/results/stage_ablation.json", "thesis/scripts/make_charts.py"])
    d.tab("stage_abl", "Balanced accuracy of the hand-made feature groups, alone and in combination (mean over three rotations of the fold boundaries).",
          ["Feature group", "Number of features", "Balanced accuracy", "SD over rotations"],
          [[x["variant"], str(x["n_features"]), f3(x["balanced_accuracy"]), f3(x["sd_rotations"])] for x in rows],
          widths=[5, 1.3, 1.4, 1.4], align=["left", "center", "center", "center"], src=["docs/results/stage_ablation.json", "scripts/analysis_stage_ablation.py"])
    base, with_apc = r["shape + texture"]["balanced_accuracy"], r["shape + texture + APC + LoG"]["balanced_accuracy"]
    with_hds, with_imf = r["shape + texture + APC + LoG + HDS edge"]["balanced_accuracy"], r["... + pure-IMF layer and IMF energies"]["balanced_accuracy"]
    d.p(f"Each group alone is above the chance level of 0.25 (Figure {{F:stage_abl}}), the pure-IMF layer with {f3(r['pure-IMF layer (BEEMD)']['balanced_accuracy'])} and the mode energies with "
        f"{f3(r['IMF energies (BEEMD)']['balanced_accuracy'])}. Added to the other groups, the features raise the balanced accuracy step by step from {f3(base)} (shape and texture) to {f3(with_apc)} with the APC and LoG layers, "
        f"{f3(with_hds)} with the HDS edge indicator and {f3(with_imf)} with the BEEMD features. The gain of the BEEMD features is {100 * (with_imf - with_hds):.1f} percentage points, and the gain of the HDS edge indicator "
        f"is {100 * (with_hds - with_apc):.1f} percentage points. The standard deviation over the rotations is at most {max(x['sd_rotations'] for x in rows):.3f}, so the steps are larger than the variation caused by the fold boundaries; "
        "no interval over the session groups was computed for these values.")

    # ------------------------------------------------------------------ 6.4
    d.sec("Implementation and measurement")
    d.p("The stage is implemented in Python with the filters of SciPy, and a nearest-neighbour search is used to find the spacing of the extrema. It is covered by automated tests, and the complete test suite of "
        f"{TEST['passed']} tests passed with {TEST['failed']} failures. Like the HDS stage, it is disabled in the standard run and enabled in a separate pass that processed all {DS['n_images']} images.")
    d.p(f"The measured time of the stage is {1000 * secs['beemd']:.1f} ms per image on a CPU, which is {100 * secs['beemd'] / sum(secs.values()):.0f}% of the {total_ms:.0f} ms of the complete chain (Figure {{F:timing}}). "
        f"For the {DS['n_images']} images, this corresponds to about {secs['beemd'] * DS['n_images'] / 60:.0f} minutes, computed from the per-image time. The ensemble of 8 realisations multiplies the cost of a single decomposition by 8.")
    d.fig("timing", THS + "c_timing.png", "Processing time of each stage for one image of 224 × 224 pixels on a CPU.",
          13.0, src=["docs/results/stage_examples.json", "thesis/scripts/make_charts.py"])
    d.p("The exactness of the reconstruction is verified numerically (Table {T:beemd_ex}). The decomposition has no ground truth against which the modes could be scored, so the selection rule is "
        "validated only indirectly, through the contribution of its output to classification in Figure {F:stage_abl}.")

    # ------------------------------------------------------------------ 6.5
    d.sec("Comparison with existing work")
    d.p("Table {T:emd_cmp} compares the decomposition used here with the methods on which it builds. The comparison concerns the construction of the method, because the original publications "
        "report their own tests on other signals.")
    d.tab("emd_cmp", "Empirical mode decomposition methods: construction and properties.",
          ["Method [reference]", "Envelope construction", "Noise assistance", "Selection of modes"],
          [["EMD [@huang1998]", "Interpolation through local extrema", "None", "Not specified"],
           ["EEMD [@wu2009]", "Interpolation through local extrema", "Ensemble of noise-added copies", "Not specified"],
           ["Fast and adaptive bidimensional EMD [@bhuiyan2008]", "Order-statistic filters with window from extrema spacing", "None", "Not specified"],
           ["BEEMD with pure-IMF selection (this work)", "Order-statistic filters with window from extrema spacing", "Seeded ensemble with alternating signs", "Scale and energy rule (Equation {E:rule})"]],
          widths=[3.2, 3, 2.4, 2.4], align=["left"] * 4, src=["src/leukemia_pp/emd.py"])
    d.p("The proposed combination keeps the speed of the order-statistic envelopes and adds the noise assistance of the ensemble method, with a rule for the selection whose thresholds are explicit "
        "parameters. The effectiveness of the rule is limited on this dataset, as shown in Section 6.3.")

    # ------------------------------------------------------------------ 6.6
    d.sec("Summary")
    d.p(f"A BEEMD stage with order-statistic envelopes and a pure-IMF selection based on the spatial period and the energy of each mode was designed and run on all {DS['n_images']} images, with an exact reconstruction "
        f"({be['max_reconstruction_error']:.1e}). The selection rule keeps nearly every mode on this dataset, and the BEEMD features raise the balanced accuracy of the hand-made classifier from {f3(with_hds)} to {f3(with_imf)}, "
        f"at {1000 * secs['beemd']:.0f} ms per image, which is the largest share of the processing time.")
