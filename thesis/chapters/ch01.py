"""Chapter 1: introduction (overview, motivation, problem statement, objectives, methodology, organisation)."""
from core import CITATION_NEEDED as CN, chapter
from data import AUD, CV, DS, LEAK, TITLE, f3

THS = "thesis/figures/"


@chapter(1, "Introduction")
def ch1(d):
    audit = {a["probe"]: a for a in AUD["results"]}
    bg = audit["background colour, raw image (3 numbers)"]["balanced_accuracy"]
    B = LEAK["B_random_block_purge"]

    # ------------------------------------------------------------------ 1.1
    d.sec("Overview")
    d.p("Computer-aided analysis of microscope images is a key component of modern hematology, whose reliability depends on both the image-processing methods and the way in which they are evaluated. "
        f"Acute lymphoblastic leukemia (ALL) is a cancer of lymphoid progenitor cells and is the most common cancer of children [@hunger2015], accounting for about a quarter of childhood cancers {CN}. Its symptoms appear late, so the disease "
        f"is often detected at an advanced stage, when the chance of survival is lower {CN}.")
    d.p("The examination of a stained peripheral blood smear (PBS) is an inexpensive first step of the diagnosis, which is followed by bone-marrow examination and laboratory tests [@arber2016]. "
        "Automated analysis of the smear can support this screening step, for example by flagging smears that contain suspicious cells. This work addresses the automated classification of the cells of a smear image into a benign class "
        "and three stages of malignant lymphoblasts, with a processing chain that consists of edge detection, structure detection and segmentation, mode decomposition and classification. This chapter states the problem, the objectives and the approach.")

    # ------------------------------------------------------------------ 1.2
    d.sec("Motivation")
    d.p("The dependence of smear examination on trained hematologists, and the imperfect agreement between observers on the morphology of single blasts, create a need for reliable automated screening of leukemia. Public image datasets have made research on this problem possible, "
        "and some studies report very high accuracy on them. A conventional evaluation, however, splits the images of a dataset at random, and this is not acceptable for a system that is meant to be used on new patients, "
        "because the datasets rarely carry patient identifiers and images of the same slide can lie on both sides of the split.")
    d.p(f"The data analysed in this work show how large the problem can be. The colour of the background alone predicts the class with a balanced accuracy of {f3(bg)}, whereas chance is 0.25, because the classes were imaged under different conditions. "
        f"Removing the training images that lie within {B[3]['embargo']} capture numbers of the test images lowers the balanced accuracy to {f3(B[3]['purged'])}, whereas removing the same number of training images at random leaves it at {f3(B[3]['random_same_size'])} (Chapter 7). "
        "Thus, a processing chain that neutralises the acquisition cues and is evaluated with a session-aware protocol is a promising solution, because its accuracy can be attributed to the cells with much greater confidence.")

    # ------------------------------------------------------------------ 1.3
    d.sec("Problem statement")
    d.p(TITLE + ".", noindent=True)

    # ------------------------------------------------------------------ 1.4
    d.sec("Objectives")
    d.p("The objectives of this work are as follows.", noindent=True)
    d.lst(["Design and implement a stabilised Hybrid Diffusion-Steered (HDS) denoising and edge-detection stage, and verify its boundedness and its noise reduction (Chapter 4).",
           "Design and implement an Adaptive Principal Curvature (APC) structure layer and a colour-based cell segmentation with shortcut neutralisation, which isolates every white cell for classification (Chapter 5).",
           "Develop a Bidimensional Ensemble Empirical Mode Decomposition (BEEMD) with a rule for the selection of pure modes, each of which is an Intrinsic Mode Function (IMF), and extract features of every cell from it (Chapter 6).",
           "Design and train an attention-based classifier on frozen foundation-model features of the isolated cells for the four-class detection of acute lymphoblastic leukemia (Chapter 7).",
           "Validate the complete chain with session-aware cross-validation, a shortcut audit and a calibration of the probabilities, and measure the contribution of each stage (Chapters 5 to 7)."], ordered=True)

    # ------------------------------------------------------------------ 1.5
    d.sec("Methodology")
    d.p("The processing chain follows the blocks of Figure {F:blocks}. Images of the database are first normalised in colour with the transform of Equation {E:reinhard}. The edge detection of block 2 is based on diffusion filtering "
        "(Equations {E:diff} and {E:pm}) and is stabilised so that it remains bounded (Chapter 4). The structure detection of block 3 uses the principal curvatures of the image (Equation {E:eig}) and a colour-based segmentation, "
        "and block 4 decomposes the image into modes (Equation {E:emd}). The classification of block 5 pools the cells of an image with learned attention weights (Equation {E:mil}), and the detection of block 6 is evaluated with "
        "the measures of Equations {E:bacc} to {E:sens}.")
    d.fig("blocks", THS + "c_blocks.png", "Blocks of the work. The numbers refer to the blocks of the project proposal. Block 5 is realised by an attention-based classifier of foundation-model features, and block 7, the graphical user interface (GUI), was developed separately.",
          14.0, src=["thesis/scripts/make_flowchart.py"])
    d.p("Two mechanisms were compared throughout. For classification, the features of a frozen foundation model were compared with the features of the same model adapted with low-rank adapters and with hand-made features of the cells. "
        "For evaluation, random assignment of image blocks to folds was compared with contiguous session-aware folds with an embargo, and the input of the classifier was varied between the isolated cells and the complete image.")
    d.p(f"The experimental setup includes {DS['n_images']} images of a public dataset, a processing chain written in Python with scikit-image, OpenCV and SciPy, a classifier written with PyTorch and timm, and statistical analysis with scikit-learn. "
        "The frozen-encoder experiments ran on a central processing unit (CPU), and the adaptation of the encoder ran on a graphics processing unit (GPU) session of the Kaggle platform. All numbers reported in this document were read from result files of the project, and the code is released with them. "
        "The recurrent network of the project proposal, trained with Fractional Back-Propagation Through Adaptive Time (FBPTAT), is reported in Chapter 7 as the first iteration of the classification block, a model trained on a CPU with a short budget on hand-made cell features, together with the main model, which is the current iteration, "
        "whereas block 5 of the main system is realised with the attention-based classifier on frozen foundation-model features, which remains the main model. "
        "The graphical user interface (GUI) of block 7 was developed separately and is outside the scope of this document.")

    # ------------------------------------------------------------------ 1.6
    d.sec("Organisation of the document")
    d.p("Chapter 2 reviews the literature on leukemia images, on edge-preserving filtering and mode decomposition, on foundation models and on the validity of evaluation. Chapter 3 presents the governing principles, the dataset and the baseline. "
        "Chapters 4 to 7 present the contributions: the stabilised HDS edge detection, the APC structure detection with the cell segmentation, the BEEMD with the pure-IMF selection, and the attention-based classification with the "
        "session-aware evaluation. Chapter 8 concludes and outlines future work.")
