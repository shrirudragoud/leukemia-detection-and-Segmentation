"""Chapter 8: conclusion and future scope (no new results, no repeated background)."""
from core import CITATION_NEEDED as CN, chapter
from data import CV, FB, G01, HDSB, SA, f3


@chapter(8, "Conclusion and Future Scope")
def ch8(d):
    pool, pci = CV["pooled"], CV["pooled_ci"]
    gain = HDSB["mean_gain_db"]
    rows = {r["variant"]: r for r in SA["rows"]}
    g = G01["pooled"]

    d.sec("Conclusion")
    d.p(f"A complete processing chain for the detection of acute lymphoblastic leukemia cells in peripheral blood smear images was designed, implemented and evaluated, from the colour normalisation of the database images to the "
        "four-class decision. The stages were built so that each can be verified separately, and the chain was evaluated with a protocol that prevents images of the same session from lying on both sides of the split.")
    d.p(f"The stabilised HDS edge detection normalises the conduction coefficient to at most 1 and keeps the time step below 1/(4 + λ), so that every update is a convex combination of values in the range of the input image. "
        f"This is why the output is bounded, and the property was confirmed by a test with 3000 iterations. On additive noise, it raised the peak signal-to-noise ratio by {gain['stabilised_hds']:+.1f} dB on average, whereas the prototype form lowered it by {abs(gain['legacy_hds']):.1f} dB (objective 1).")
    d.p("The colour-based segmentation separates the white cells from the red cells and the background because the white cells are strongly magenta, and the watershed step separates touching cells. The neutralisation replaced everything outside the "
        "cells by a constant colour, which reduced the background cue to the chance level in the audit, while the cell colour still carried class information. The accuracy of the segmentation itself could not be scored, because the dataset has "
        "no ground-truth masks (objective 2).")
    d.p(f"The BEEMD with order-statistic envelopes reconstructs the image exactly, and its features raised the balanced accuracy of the hand-made classifier from {f3(rows['shape + texture + APC + LoG + HDS edge']['balanced_accuracy'])} to "
        f"{f3(rows['... + pure-IMF layer and IMF energies']['balanced_accuracy'])}. The selection rule for pure modes kept almost every mode on this dataset and therefore had little effect (objective 3).")
    d.p(f"The attention-based classifier on frozen DinoBloom-S features reached a balanced accuracy of {f3(pool['balanced_accuracy'])} (95% confidence interval {f3(pci['balanced_accuracy']['lo'])} to {f3(pci['balanced_accuracy']['hi'])}) "
        f"with a sensitivity of {f3(pool['sensitivity'])} and a specificity of {f3(pool['specificity'])} for the malignant classes (objective 4). The result is high because the encoder was pretrained on hematology images and the head only has to weight "
        f"and combine the cell embeddings. Adapting the encoder did not help ({f3(g['balanced_accuracy'])}), the background alone gave higher accuracy than the isolated cells, and removing the near neighbours of the test images lowered the "
        "accuracy markedly. These findings were obtained by session-aware cross-validation, a shortcut audit, calibration and ablations (objective 5).")
    d.p("The results are an in-dataset measurement on one public dataset in which patient identifiers are absent and the classes appear to come from different sessions, and no external data were tested. The system is a research prototype "
        "that can support the screening of smears, and it is not a diagnostic device. The recurrent network trained with fractional-order back-propagation that was named in the project proposal was implemented as a first-iteration model on a CPU. It reached a balanced accuracy of " + f3(FB["pooled"]["balanced_accuracy"]) + " (95% confidence interval " + f3(FB["pooled_ci"]["balanced_accuracy"]["lo"]) + " to " + f3(FB["pooled_ci"]["balanced_accuracy"]["hi"]) + ") with a short training budget, it did not improve on ordinary back-propagation through time, and its update rule is a reconstruction that was not verified against the published algorithm. The attention-based classifier remains the main model.")

    d.sec("Future scope")
    d.p("The validation of the processing chain on external data holds the greatest value for the work. The images of the C-NMC 2019 challenge [@mourya2019], images from other laboratories, and finally samples of real patients "
        "would show how much of the accuracy remains when the staining and the equipment change, and whether the neutralisation and the calibration transfer.")
    d.p(f"The per-cell features of the edge detection, the structure detection and the mode decomposition are a natural input for sequence and recurrent classifiers. A first-iteration recurrent network trained with fractional-order gradient descent [@khan2018] was trained on these features in this work and reached a lower accuracy than the attention-based classifier. "
        "A longer training with more seeds and a wider range of orders, and an implementation of the update rule that is verified against the published algorithm, would show whether this gap is a property of the method or of the short first iteration.")
    d.p("The processing chain provides the quantities that a graphical user interface needs to show a screening result with the outlined cells, the class probabilities and the cells that influenced the decision. Embedded in the workflow of a laboratory, "
        "or run on images from low-cost digital microscopes, such a tool could support screening where trained hematologists are scarce.")
    d.p("The same chain, with the isolation of cells and the audit of shortcuts, could be applied to other leukemias and to other cell types in which the classes are separated by cell morphology, for example chronic and myeloid leukemias, "
        "and the audit could be used by dataset authors as a standard check before a dataset is released.")
