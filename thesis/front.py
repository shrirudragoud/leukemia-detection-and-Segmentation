"""Front matter, abbreviations and back matter. Placeholders in [square brackets] are for facts that the project files do not contain."""
import core
from data import CV, DS, FB, HDSB, LEAK, TITLE, AUD, f3

META = {"title": TITLE}
pool, pci = CV["pooled"], CV["pooled_ci"]
gain = HDSB["mean_gain_db"]
B = LEAK["B_random_block_purge"]
bg = {a["probe"]: a for a in AUD["results"]}["background colour, raw image (3 numbers)"]["balanced_accuracy"]

ABSTRACT = (
    "Acute lymphoblastic leukemia (ALL) is the most common cancer of children, and the examination of a stained blood smear is an inexpensive first step of its diagnosis "
    "that automated image analysis could support. Some studies report very high accuracy on public smear datasets, but these datasets rarely contain patient identifiers and "
    "their classes appear to have been imaged under different conditions, so it is unclear how much of the accuracy reflects the cells. "
    f"This work designs a processing chain for the four-class detection of ALL cells in {DS['n_images']} smear images, which consists of a stabilised Hybrid Diffusion-Steered (HDS) edge detector, "
    "an Adaptive Principal Curvature (APC) structure layer with a colour-based cell segmentation that replaces everything outside the cells by a neutral colour, a Bidimensional Ensemble "
    "Empirical Mode Decomposition (BEEMD) with a selection of pure modes, and an attention-based classifier on frozen foundation-model features, and it evaluates the chain with contiguous session-aware folds "
    "that carry an embargo. "
    f"The stabilised HDS raises the signal-to-noise ratio by {gain['stabilised_hds']:.1f} dB on additive noise, where the prototype form lowers it by {abs(gain['legacy_hds']):.1f} dB, the classifier reaches a balanced accuracy of {f3(pool['balanced_accuracy'])} "
    f"(95% confidence interval {f3(pci['balanced_accuracy']['lo'])} to {f3(pci['balanced_accuracy']['hi'])}), the background colour alone predicts the class with a balanced accuracy of {f3(bg)}, "
    f"and removing the training images near the test images lowers the accuracy to {f3(B[3]['purged'])}, against {f3(B[3]['random_same_size'])} for the random removal of the same number of images. "
    "The results give a verified, calibrated and reproducible basis for screening support on this dataset, and they show that session-aware evaluation and an audit of shortcuts are needed before accuracy "
    "figures on such datasets can be interpreted. "
    f"A first-iteration recurrent network trained with a reconstructed fractional back-propagation rule on hand-made cell features, trained on a central processing unit, reaches a balanced accuracy of {f3(FB['pooled']['balanced_accuracy'])} under the same folds and gives no gain over ordinary back-propagation through time."
)

FRONT = {
    "title": TITLE,
    "author": "[AUTHOR NAME]",
    "institution_line": "[INSTITUTION]",
    "submission_line": "Submitted in partial fulfilment of the requirements for [DEGREE]",
    "dept_line": "[DEPARTMENT, INSTITUTION]",
    "month_year": "[MONTH YEAR]",
    "declaration": [f"I hereby declare that the work entitled “{TITLE}”, completed and written by me, has not formed earlier the basis for the award of any degree or similar title of any university or examining body. "
                    "I undertake that this work is original and free of plagiarism."],
    "declaration_sign": "Place: [CITY]          Date: [DD/MM/YYYY]          Name: [AUTHOR NAME]          Signature: ____________",
    "certificate": [f"This is to certify that the work entitled “{TITLE}”, submitted for [DEGREE], is the result of original research completed by [AUTHOR NAME] under my supervision and guidance."],
    "certificate_sign": "Place: [CITY]          Date: [DD/MM/YYYY]          [GUIDE NAME], Research Guide          Signature: ____________",
    "abstract": [ABSTRACT],
    "abstract_blocks": [{"t": "p", "text": ABSTRACT}],
    "keywords": "acute lymphoblastic leukemia; blood smear; edge detection; empirical mode decomposition; foundation model; session-aware evaluation",
    "acknowledgements": ["I would like to express my gratitude to [SUPERVISOR] for guidance throughout this work. I also thank [INSTITUTION, FUNDERS, COLLEAGUES AND FAMILY]. "
                         "I thank the authors of the public dataset and of DinoBloom for releasing the images and the model weights, and the Kaggle platform for the GPU time that was used for the adaptation experiments."],
}

ABBR = [
    ("ALL", "Acute lymphoblastic leukemia"),
    ("APC", "Adaptive Principal Curvature"),
    ("AUROC", "Area under the receiver operating characteristic curve"),
    ("BEEMD", "Bidimensional Ensemble Empirical Mode Decomposition"),
    ("CI", "Confidence interval"),
    ("CIE", "Commission Internationale de l’Éclairage"),
    ("CPU", "Central processing unit"),
    ("ECE", "Expected calibration error"),
    ("EMD", "Empirical Mode Decomposition"),
    ("FBEMD", "Fast Bidimensional Empirical Mode Decomposition"),
    ("BPTT", "Back-Propagation Through Time"),
    ("FBPTAT", "Fractional Back-Propagation Through Adaptive Time"),
    ("FBPTT", "Fractional Back-Propagation Through Time"),
    ("GLCM", "Grey-level co-occurrence matrix"),
    ("GPU", "Graphics processing unit"),
    ("GUI", "Graphical user interface"),
    ("HDS", "Hybrid Diffusion-Steered"),
    ("IMF", "Intrinsic Mode Function"),
    ("LoG", "Laplacian-of-Gaussian"),
    ("LoRA", "Low-rank adaptation"),
    ("PBS", "Peripheral blood smear"),
    ("PSNR", "Peak signal-to-noise ratio"),
    ("SD", "Standard deviation"),
    ("t-SNE", "t-distributed stochastic neighbour embedding"),
    ("TV", "Total variation"),
    ("EEMD", "Ensemble Empirical Mode Decomposition"),
]

TAIL = [{"t": "h0", "title": "List of Publications"},
        {"t": "p", "text": "No publication that arises from this work is recorded in the project files. [TO BE COMPLETED BY THE AUTHOR]", "noindent": True}]
