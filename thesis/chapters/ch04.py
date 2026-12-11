"""Chapter 4: stabilised Hybrid Diffusion-Steered (HDS) edge detection (block 2 of the block diagram)."""
from core import CITATION_NEEDED as CN, chapter
from data import CL, DS, HDSB, SE, SL, TEST, f1, f2, f3

FIG = "paper/figures/"


@chapter(4, "Stabilised Hybrid Diffusion-Steered Edge Detection")
def ch4(d):
    cfg = HDSB["hds_config"]
    gain = HDSB["mean_gain_db"]
    rows = HDSB["rows"]

    # ------------------------------------------------------------------ 4.1
    d.sec("Overview and related work")
    d.p("Noise suppression that does not blur cell boundaries is the first image-processing step after colour normalisation, because the "
        "segmentation, the structure detection and the decomposition of the following chapters all depend on clean boundaries. Anisotropic diffusion "
        "[@perona1990] reduces the smoothing where the local intensity change is large, so that edges survive while flat regions are smoothed. "
        "Bilateral filtering [@tomasi1998] reaches a similar effect with a non-iterative weighted average over neighbouring pixels. Total variation "
        f"(TV) regularisation also preserves edges and is widely used for denoising {CN}.")
    d.p("The Hybrid Diffusion-Steered (HDS) scheme named in the project proposal combines the Perona-Malik rule with a TV term, so that one "
        f"conduction coefficient has the advantages of both {CN}. It was proposed for speckle noise in ultrasound images {CN}, whereas the noise "
        "in microscope images of blood smears is approximately additive. In the prototype implementation of the scheme, the TV term of the conduction "
        "coefficient contains a quantity of order 10^8^ in flat regions. This violates the stability limit of the explicit update by orders of magnitude, "
        f"and on additive noise the prototype lowered the image quality by {abs(gain['legacy_hds']):.1f} dB on average instead of raising it (Table {{T:hds_cmp}}).")
    d.p("In this chapter, we report a stabilised HDS edge detector for peripheral blood smear images. Both diffusivities are normalised to the interval "
        "(0, 1], an additive-noise fidelity term replaces the multiplicative-noise term of the prototype, and the iteration is bounded by construction. "
        "The by-product of the iteration is an edge indicator on a fixed scale, which is used later as a per-cell feature.")

    # ------------------------------------------------------------------ 4.2
    d.sec("Design and operation")
    d.sub("Principle of operation")
    d.p("The input of the stage is the luminance of the stain-normalised image, L* divided by 100, which lies in the interval [0, 1] and is denoted *f*. "
        "The iterate *u* starts at *f*. At every iteration, the brightness differences *d*~k~ between a pixel and its four neighbours (north, south, west and "
        "east, with replicated borders) are computed, and each difference is weighted by a conduction coefficient that depends on its magnitude. "
        "The conduction coefficient is a convex combination of the Perona-Malik rule and a Charbonnier form of the TV rule, as given in Equation {E:hds_c}.")
    d.eq("hds_c", r"c(s)=\frac{w}{1+(s/h)^{2}}+(1-w)\,\frac{\beta}{\sqrt{s^{2}+\beta^{2}}},\qquad 0<c(s)\le 1")
    d.p("where *s* is the magnitude of a brightness difference (in intensity units), *w* is the share of the Perona-Malik term, *h* is the contrast scale of "
        "that term and β is the smoothing scale of the TV term. At *s* = 0 both rules equal 1, so that *c*(0) = 1, and both decrease monotonically with *s*, so that *c* never exceeds 1. "
        "The update of the iterate is given in Equation {E:hds_u}.", noindent=True)
    d.eq("hds_u", r"u_{t+1}=u_t+\Delta t\left[\sum_{k\in\{N,S,W,E\}} c\bigl(|d_k|\bigr)\,d_k-\lambda\,(u_t-f)\right]")
    d.p("where *d*~k~ = *u*~t~^(k)^ − *u*~t~ is the difference between the neighbour in direction *k* and the pixel, Δ*t* is the time step and λ is the weight of the fidelity term that pulls "
        "the iterate towards the observed image. The iteration stops when the mean absolute update falls below a tolerance τ or after a maximum number of iterations. "
        "The parameters of the stage are listed in Table {T:hds_par}.", noindent=True)
    d.tab("hds_par", "Parameters of the stabilised HDS stage.",
          ["Symbol", "Meaning", "Value", "Unit"],
          [["*w*", "Share of the Perona-Malik term", f"{cfg['hybrid_weight']}", "dimensionless"],
           ["*h*", "Contrast scale of the Perona-Malik term", f"{cfg['h']}", "intensity, 0 to 1"],
           ["β", "Smoothing scale of the TV term", f"{cfg['beta']}", "intensity, 0 to 1"],
           ["λ", "Weight of the fidelity term", f"{cfg['lam']}", "dimensionless"],
           ["Δ*t*", "Time step", f"{cfg['dt']}", "dimensionless"],
           ["*T*~max~", "Maximum number of iterations", f"{cfg['iterations']}", "iterations"],
           ["τ", "Stopping tolerance on the mean absolute update", f"{cfg['tol']:g}", "intensity, 0 to 1"]],
          widths=[1, 4, 1.2, 2.2], align=["center", "left", "center", "left"], src=["docs/results/hds_benchmark.json (hds_config)"])
    d.sub("Stability")
    d.p("The update of Equation {E:hds_u} can be rewritten as a weighted average of the current pixel, its four neighbours and the observed image, "
        "as shown in Equation {E:hds_avg}.")
    d.eq("hds_avg", r"u_{t+1}=\Bigl[1-\Delta t\Bigl(\sum_{k}c_k+\lambda\Bigr)\Bigr]u_t+\Delta t\sum_{k}c_k\,u_t^{(k)}+\Delta t\,\lambda f")
    d.p("Because every *c*~k~ is at most 1 and the sum runs over four neighbours, all weights are non-negative as long as the condition of "
        "Equation {E:hds_dt} holds.", noindent=True)
    d.eq("hds_dt", r"\Delta t\,(4+\lambda)\le 1")
    d.p(f"For the values of Table {{T:hds_par}}, Δ*t*(4 + λ) = {cfg['dt'] * (4 + cfg['lam']):.2f}, so the condition is satisfied. Each update is then a convex combination "
        "of values that already lie in the range of the observed image, and the iterate cannot leave that range (a discrete maximum principle). "
        "The prototype has no such bound, because its conduction coefficient is unbounded.")
    d.sub("Edge indicator")
    d.p("After the iteration, the mean of the conduction coefficient over the four neighbours of the denoised image measures how much smoothing a pixel "
        "would still receive. The edge indicator of Equation {E:hds_e} is one minus this mean.")
    d.eq("hds_e", r"E=\operatorname{clip}\Bigl(1-\tfrac14\sum_{k}c\bigl(|d_k|\bigr),\,0,\,1\Bigr)")
    d.p("The indicator is close to 0 in flat regions and approaches 1 across strong edges. Its scale is fixed by *h* and β and does not depend on the "
        "image, so values of different images are comparable.", noindent=True)

    # ------------------------------------------------------------------ 4.3
    d.sec("Results")
    d.p("The filters were first compared on a synthetic scene of 128 × 128 pixels that contains a disc and a square on a flat background, to which Gaussian "
        f"noise of standard deviation {rows[0]['sigma']}, {rows[1]['sigma']} and {rows[2]['sigma']} was added. Table {{T:hds_bench}} lists the peak signal-to-noise ratio "
        "(PSNR) of each filter, and Figure {F:hds_psnr} plots the same values. The bilateral filter used a neighbourhood diameter of 9 pixels, an intensity sigma of 0.2 and a spatial sigma of 5 pixels, "
        "the Gaussian filter a standard deviation of 2 pixels, and the prototype scheme 200 iterations with λ = 0.05, Δ*t* = 0.15 and ε = 10^-8^.")
    d.tab("hds_bench", "Peak signal-to-noise ratio in dB (higher is better) of the denoising filters on the synthetic scene, for three noise levels.",
          ["Noise standard deviation", "Noisy input", "Gaussian", "Bilateral", "Original HDS", "Stabilised HDS", "Iterations of stabilised HDS"],
          [[f2(r["sigma"]), f1(r["noisy"]), f1(r["gaussian"]), f1(r["bilateral"]), f1(r["legacy_hds"]), f1(r["stabilised_hds"]), str(r["stabilised_iterations"])] for r in rows],
          widths=[1.2, 1, 1, 1, 1, 1.1, 1.3], align=["center"] * 7,
          foot=(f"Mean gain over the noisy input: original HDS {gain['legacy_hds']:+.1f} dB, stabilised HDS {gain['stabilised_hds']:+.1f} dB, bilateral "
                f"{gain['bilateral']:+.1f} dB, Gaussian {gain['gaussian']:+.1f} dB."),
          src=["docs/results/hds_benchmark.json", "scripts/benchmark_hds.py"])
    d.fig("hds_psnr", FIG + "fig_hds.png", "Peak signal-to-noise ratio of the denoising filters as a function of the noise level, for the synthetic scene.",
          10.5, src=["docs/results/hds_benchmark.json", "scripts/make_figures.py"])
    d.p(f"Figure {{F:hds_psnr}} shows that stabilised HDS improves on the noisy input at every noise level, by {rows[0]['stabilised_hds'] - rows[0]['noisy']:.1f} dB at the lowest "
        f"and {rows[2]['stabilised_hds'] - rows[2]['noisy']:.1f} dB at the highest noise. The bilateral filter is marginally better at the lowest noise level "
        f"({rows[0]['bilateral']:.1f} dB against {rows[0]['stabilised_hds']:.1f} dB) and clearly worse at the highest ({rows[2]['bilateral']:.1f} dB against {rows[2]['stabilised_hds']:.1f} dB). "
        f"Gaussian smoothing stays near {rows[0]['gaussian']:.0f} dB. The original scheme stays near {rows[0]['legacy_hds']:.0f} dB, below the noisy input, because it diverges. "
        f"A further test with {HDSB['boundedness']['iterations']} iterations on a scene with noise of standard deviation 0.3 gave a finite output within the range of the input image, "
        "as predicted by Equation {E:hds_dt}.")
    d.p("The behaviour on a real image is shown in Figure {F:denoise}, in which the luminance of one image of the Early class is processed by the bilateral filter and by stabilised HDS.")
    d.fig("denoise", FIG + "stage_2_denoise.png", "Denoising of the luminance of an image of the Early class. Top: full image; bottom: zoom on the central region. "
          "From left to right: input, bilateral filter, stabilised HDS (30 iterations) and the absolute difference between input and HDS output, amplified four times.",
          14.0, src=["docs/results/stage_examples.json", "scripts/make_stage_figures.py"])
    d.p("Both filters remove fine noise and keep the cell outlines (Figure {F:denoise}). The difference image shows that the diffusion changes mainly the interior of cells "
        "and the flat background and leaves the boundaries nearly unchanged. The edge indicator computed from the denoised images of one image per class is shown in Figure {F:hds_edge}.")
    d.fig("hds_edge", FIG + "stage_3_hds_edge.png", "Edge indicator of stabilised HDS. Top: luminance of one image of each class. Bottom: edge indicator, which is dark in flat regions and bright across strong edges.",
          14.0, src=["scripts/make_stage_figures.py"])
    d.p("The statistics of the edge indicator inside the segmented cells are summarised in Table {T:hds_cells}. Cells touching the image border are excluded.")
    med = SL["medians"]["cell_hds_edge_mean"]
    rim = SL["medians"]["cell_hds_edge_rim_mean"]
    n = SL["n_cells"]
    d.tab("hds_cells", "Edge indicator of stabilised HDS inside the cells of each class: median and interquartile range of the mean over the whole cell and of the mean over the cell rim.",
          ["Class", "Cells", "Mean over the cell", "Mean over the rim"],
          [[c, str(n[c]), f"{med[c]['median']:.3f} ({med[c]['q25']:.3f} to {med[c]['q75']:.3f})", f"{rim[c]['median']:.3f} ({rim[c]['q25']:.3f} to {rim[c]['q75']:.3f})"] for c in CL],
          widths=[1.2, 1, 2.6, 2.6], align=["left", "right", "center", "center"], src=["docs/results/stage_layer_stats.json"])
    d.p(f"The rim value is higher than the whole-cell value in every class, as expected for an edge indicator, and the class medians differ by at most "
        f"{max(med[c]['median'] for c in CL) - min(med[c]['median'] for c in CL):.3f}. The class differences are small, and the contribution of this feature to classification is "
        "evaluated in Chapter 6.")

    # ------------------------------------------------------------------ 4.4
    d.sec("Implementation and measurement")
    d.p("The stage is implemented in Python with NumPy as a module of the preprocessing package, and the parameters are part of the configuration object whose hash is stored with every output. "
        f"The module is covered by automated tests, and the complete test suite of {TEST['passed']} tests passed with {TEST['failed']} failures. The stage is disabled by default in the standard run, in which a "
        "bilateral filter is used, and is enabled in a separate pass that processed all "
        f"{DS['n_images']} images in order to compute the edge-indicator features used in Chapter 6.")
    d.p(f"The measured processing time of the stage is {1000 * SE['seconds_per_image']['hds']:.1f} ms per image of 224 × 224 pixels on a CPU, which is about {SE['seconds_per_image']['hds'] / SE['seconds_per_image']['bilateral']:.0f} times the time of the bilateral "
        f"filter ({1000 * SE['seconds_per_image']['bilateral']:.1f} ms) and {100 * SE['seconds_per_image']['hds'] / sum(SE['seconds_per_image'].values()):.0f}% of the processing time of the complete chain (Figure {{F:timing}} in Chapter 6). "
        "The synthetic benchmark has a known clean image, which real images do not have, so no PSNR can be reported for the dataset images, and their evaluation in Figure {F:denoise} is qualitative. "
        "The agreement of the measured behaviour with the stability analysis, namely a bounded output for the chosen parameters and a diverging output for the prototype, "
        "is the main verification of the design.")

    # ------------------------------------------------------------------ 4.5
    d.sec("Comparison with existing work")
    d.p("Table {T:hds_cmp} compares the stabilised scheme with the methods on which it builds, using the synthetic scene of Section 4.3 and the mean gain over the noisy input. "
        "The values for the existing methods were measured in this work under the same conditions and are not taken from the cited publications.")
    d.tab("hds_cmp", "Comparison of denoising methods on the synthetic scene: PSNR in dB for three noise levels and the mean gain over the noisy input.",
          ["Method [reference]", "σ = 0.05", "σ = 0.08", "σ = 0.12", "Mean gain (dB)"],
          [["Noisy input", f1(rows[0]["noisy"]), f1(rows[1]["noisy"]), f1(rows[2]["noisy"]), "0.0"],
           ["Gaussian smoothing", f1(rows[0]["gaussian"]), f1(rows[1]["gaussian"]), f1(rows[2]["gaussian"]), f"{gain['gaussian']:+.1f}"],
           ["Bilateral filtering [@tomasi1998]", f1(rows[0]["bilateral"]), f1(rows[1]["bilateral"]), f1(rows[2]["bilateral"]), f"{gain['bilateral']:+.1f}"],
           [f"HDS, prototype form {CN}", f1(rows[0]["legacy_hds"]), f1(rows[1]["legacy_hds"]), f1(rows[2]["legacy_hds"]), f"{gain['legacy_hds']:+.1f}"],
           ["Stabilised HDS (this work)", f1(rows[0]["stabilised_hds"]), f1(rows[1]["stabilised_hds"]), f1(rows[2]["stabilised_hds"]), f"{gain['stabilised_hds']:+.1f}"]],
          widths=[3.6, 1, 1, 1, 1.3], align=["left", "center", "center", "center", "center"], src=["docs/results/hds_benchmark.json"])
    d.p(f"On this benchmark, stabilised HDS has the largest mean gain ({gain['stabilised_hds']:+.1f} dB), followed by the bilateral filter ({gain['bilateral']:+.1f} dB). "
        "A texture test, in which a chromatin-like pattern is added inside a disc, gave a correlation of "
        f"{HDSB['texture_correlation']['stabilised_hds']:.2f} between the filtered detail and the true pattern for stabilised HDS and {HDSB['texture_correlation']['bilateral']:.2f} for the bilateral filter "
        f"({HDSB['texture_correlation']['noisy']:.2f} for the noisy image), so the diffusion retains more of the fine structure than the bilateral filter.")

    # ------------------------------------------------------------------ 4.6
    d.sec("Summary")
    d.p(f"A stabilised HDS edge detector was designed, with a conduction coefficient bounded by 1 and a time step below 1/(4 + λ), and it produces a bounded output for every input. "
        f"On additive noise it raises the PSNR by {gain['stabilised_hds']:+.1f} dB on average, compared with {gain['legacy_hds']:+.1f} dB for the prototype form and {gain['bilateral']:+.1f} dB for bilateral filtering, "
        "and it supplies an edge indicator on a fixed scale for the feature analysis of Chapter 6.")
