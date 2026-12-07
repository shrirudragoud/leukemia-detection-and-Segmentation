"""Chapter 2: literature survey (verified references only; items from the project proposal that could not be verified are marked)."""
from core import CITATION_NEEDED as CN, chapter


@chapter(2, "Literature Survey")
def ch2(d):
    # ------------------------------------------------------------------ 2.1
    d.sec("Overview")
    d.p("Automated analysis of blood smears has been studied for several decades, and the literature that bears on this work covers six areas: leukemia and its diagnosis, public image datasets, classical image processing "
        "of leukocytes, edge-preserving filtering and multiscale decomposition, deep learning and foundation models, and the validity of the evaluation of such systems. Early work relied on thresholding and "
        "morphological segmentation with hand-designed texture descriptors [@otsu1979; @meyer1990; @haralick1973]. Public databases of leukemia images appeared next [@labati2011], followed by deep convolutional networks "
        "[@krizhevsky2012; @he2016] and, more recently, vision transformers and self-supervised foundation models [@dosovitskiy2021; @oquab2024; @koch2024]. A parallel literature documents that reported performance "
        "in medical machine learning is often inflated by weaknesses of the evaluation [@varoquaux2022; @kapoor2023].")

    # ------------------------------------------------------------------ 2.2
    d.sec("Background")
    d.sub("Acute lymphoblastic leukemia and the blood smear")
    d.p("Acute lymphoblastic leukemia is a malignancy of lymphoid progenitor cells and is the most common cancer of children [@hunger2015]. Current classification systems define leukemia by the lineage of the malignant cell "
        "and by its genetic subtype [@arber2016]. The diagnostic work-up combines a blood count, the examination of a stained smear, bone-marrow examination, flow cytometry and genetic tests, so the smear is a screening step and not "
        "a final diagnosis. Automated analysis of the smear has the following advantages and limitations.")
    d.lst(["Cost and speed: a smear is cheap to prepare and photograph, and an automated analysis returns a result within seconds.",
           "Reproducibility: an algorithm gives the same result for the same image, whereas the agreement between human observers on the morphology of single blasts is imperfect.",
           "Dependence on acquisition: the colour and the sharpness of an image depend on the stain batch, the camera and the light source, so an algorithm can fail on images that differ from its training data.",
           "Limited scope: the smear shows only cells of the peripheral blood, so a smear-based tool can support screening and cannot replace confirmatory tests."])
    d.sub("Public image datasets")
    d.p("Several public image collections are available, as listed in Table {T:datasets}. The dataset that was analysed in this work is the four-class collection of [@aria2021], which was described by [@ghaderzadeh2022].")
    d.tab("datasets", "Public image datasets of blood cells that are relevant to this work.",
          ["Dataset", "Content", "Reference", "Used in this work"],
          [["ALL-IDB", "Images for the image-processing analysis of acute lymphoblastic leukemia", "[@labati2011]", "No"],
           ["C-NMC 2019 (ISBI 2019 challenge)", "Cell images of acute lymphoblastic leukemia and normal cells; 10,661 training images of 73 subjects and test sets of 1,867 and 2,586 images, as stated in the project proposal", "[@mourya2019]", "No"],
           ["Acute lymphoblastic leukemia image dataset", "Smear images in four classes (Benign, Early, Pre, Pro)", "[@aria2021; @ghaderzadeh2022]", "Yes"],
           ["Large white blood cell dataset", "White blood cells with cell locations and types, and segmented nuclei and cytoplasm", "[@kouzehkanan2022]", "No"]],
          widths=[2.4, 4.6, 1.8, 1.2], align=["left", "left", "center", "center"])

    # ------------------------------------------------------------------ 2.3
    d.sec("Prior work by theme")
    d.sub("Classical image processing of leukocytes")
    d.p("In [@otsu1979], a threshold was selected automatically by maximising the between-class variance of the grey-level histogram. Similarly, in [@meyer1990], morphological segmentation based on the watershed transform was "
        "described, which separates touching objects. In [@haralick1973], textural features were defined from grey-level co-occurrence matrices, and these features became a standard descriptor of cell texture. "
        "The database of [@labati2011] was released so that segmentation and classification methods for acute lymphoblastic leukemia could be compared on common images.")
    d.sub("Colour normalisation")
    d.p("In [@reinhard2001], the colour of an image was transferred to that of a reference by matching the mean and the standard deviation of the channels in a decorrelated colour space. In [@macenko2009], the stain vectors of "
        "each histology slide were estimated and used for normalisation, and in [@vahadane2016], a structure-preserving variant of this idea was presented. In [@tellez2019], the effects of colour augmentation and stain normalisation on "
        "classifiers in computational pathology were quantified.")
    d.sub("Edge-preserving filtering")
    d.p("In [@perona1990], anisotropic diffusion was proposed, in which the conduction coefficient decreases with the gradient magnitude so that smoothing stops at edges. Similarly, in [@tomasi1998], the bilateral filter was "
        f"introduced, which averages neighbouring pixels with weights that depend on both distance and intensity difference. Total-variation regularisation is a further standard approach to edge-preserving denoising {CN}, "
        f"and the Hybrid Diffusion-Steered scheme of the project proposal combines the Perona-Malik rule with a total-variation term for speckle noise in ultrasound images {CN}.")
    d.sub("Multiscale structure and empirical mode decomposition")
    d.p("In [@frangi1998], vessels were enhanced by a multiscale filter that combines the eigenvalues of the Hessian matrix, and the Adaptive Principal Curvature method of the project proposal combines the largest and the smallest "
        f"principal curvature in a related way {CN}. In [@huang1998], empirical mode decomposition and the Hilbert spectrum were introduced for non-linear and non-stationary signals. Similarly, in [@wu2009], noise-assisted "
        "ensemble averaging was added to reduce the mixing of scales between modes. In [@bhuiyan2008], a fast and adaptive bidimensional variant was presented that estimates the envelopes with order-statistic filters.")
    d.sub("Deep learning for images and blood cells")
    d.p("In [@krizhevsky2012], a deep convolutional network was trained for the classification of a large image collection, and in [@he2016], residual connections allowed much deeper networks to be trained. In [@tan2019], a method "
        "for scaling the depth, width and resolution of convolutional networks was proposed. For segmentation, an encoder-decoder network was introduced in [@ronneberger2015], cells were detected as star-convex polygons in [@schmidt2018], "
        "and a generalist algorithm for cell segmentation was presented in [@stringer2021]. In [@matek2019], a convolutional network recognised blast cells in acute myeloid leukaemia at a level that was reported as human-level. "
        "In [@ghaderzadeh2022], a convolutional model was proposed for the diagnosis of B-cell acute lymphoblastic leukemia and the classification of its subtypes from smear images of the dataset that is used in this work.")
    d.p("The project proposal lists classification approaches for leukemia images with reported accuracies, as given in Table {T:survey}. Their sources could not be identified, and the datasets and protocols behind the values are not known.")
    d.tab("survey", "Classification approaches listed in the project proposal. The values are quoted from the proposal and are not verified.",
          ["Approach", "Reported accuracy", "Reference"],
          [["Artificial neural network", "95.2%", CN], ["K-means and fuzzy c-means clustering", "96% to 98%", CN], ["k-nearest neighbours", "95.87%", CN],
           ["Deep neural network", "98.21%", CN], ["Convolutional network with data augmentation (VGG16, VGG19, Xception)", "92.48%", CN], ["Denoising auto-encoder network", "95%", CN]],
          widths=[5.6, 2, 2], align=["left", "center", "center"])
    d.p(f"The proposal further names a recurrent network trained with fractional-order back-propagation through time as the classifier, for which a fractional gradient-based learning algorithm for recurrent networks was proposed in [@khan2018], "
        "and a maximum-relevance minimum-redundancy criterion for feature selection, which was proposed in [@peng2005]. Recurrent networks of the Elman type [@elman1990] are trained by back-propagation through time [@werbos1990], "
        "and the fractional variant replaces the gradient step by a fractional-order step. Chapter 7 reports a first-iteration model of this kind. The maximum-relevance minimum-redundancy selection was not implemented.")
    d.sub("Transfer learning and foundation models")
    d.p("In [@pan2010], transfer learning was surveyed, and in [@kornblith2019], it was shown that the transfer of features depends on the architecture and the source data. In [@vaswani2017], the attention mechanism that underlies "
        "transformers was introduced, and in [@dosovitskiy2021], it was applied to image patches. In [@caron2021], self-supervised training of vision transformers was shown to produce features with useful emergent properties, and "
        "in [@oquab2024], this was scaled to general-purpose features without supervision. In [@koch2024], the training was continued on a large collection of hematology cell images to obtain cell embeddings. "
        "In [@ilse2018], an attention mechanism was proposed for multiple-instance learning, and in [@hu2022], low-rank adaptation was proposed to adapt a large model with few trainable parameters.")
    d.sub("Validity of evaluation")
    d.p("In [@varoquaux2022], methodological failures of machine learning in medical imaging were reviewed, including small and biased datasets and evaluation on data that overlap with the training data. Similarly, in [@roberts2021], "
        "most machine-learning studies of COVID-19 imaging were found to be at high risk of bias. In [@kapoor2023], leakage was described as a cause of failures of reproducibility across scientific fields, with a taxonomy of leakage types. "
        "In [@geirhos2020], shortcut learning was defined as the use of features that correlate with the label in the dataset but not with the task, and in [@degrave2021], it was shown that classifiers of chest radiographs rely on such "
        "shortcuts. In [@adebayo2018], sanity checks were proposed for saliency maps, and the checks showed that some popular maps do not depend on the model. Blocked cross-validation was recommended in [@roberts2017] for dependent data, "
        "and the estimation of accuracy by cross-validation and bootstrap was studied in [@kohavi1995], and inference for the generalisation error in [@nadeau2003]. For leukemia detection, a benchmark of machine-learning, deep-learning and transformer models under a leakage-aware evaluation was "
        "reported in [@albzour2026].")

    # ------------------------------------------------------------------ 2.4
    d.sec("Research gap")
    d.p("In the literature, edge-preserving denoisers and structure detectors are designed for other image types, such as speckle noise in ultrasound images or vessels, "
        "and the cited decomposition methods leave the selection of the modes open. Classification studies of blood smears report high accuracies, but their datasets rarely contain patient identifiers, so a random split of "
        "the images cannot exclude leakage, and a classifier can learn the conditions of the acquisition instead of the cells. Among the works surveyed here, only [@albzour2026] addresses leakage in leukemia detection explicitly. "
        "This work addresses the gap by stabilising and testing the denoising and edge-detection stage, by adapting the structure detector and the mode decomposition to blood smears and measuring what each contributes, "
        "and by evaluating a foundation-model classifier with a leakage-aware protocol that includes an audit of the shortcuts in the data.")
