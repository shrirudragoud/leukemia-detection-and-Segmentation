"""Appendices: A configuration of the pipeline, B shortcut audit, C misclassified images, D software and reproduction."""
from core import appendix
from data import AUD, DS, f3, misclassified


@appendix("A", "Configuration of the Preprocessing Pipeline")
def appA(d):
    d.sec("Parameters of the standard run")
    d.p("Table {T:cfg} lists every parameter of the configuration object of the preprocessing run that produced the cell crops of the headline model. The hash of the configuration is "
        f"{DS['config_hash']}, and it is stored with the outputs of the run. The HDS and BEEMD stages are disabled in this run, as stated in Chapters 4 and 6.")
    pc = DS["pipeline_config"]
    rows = []
    for sec in ["data", "split", "stain", "denoise", "response", "hds", "beemd", "neutralise", "segmentation", "features", "qc"]:
        for k, v in pc[sec].items():
            rows.append([sec, k, str(v) if not isinstance(v, (list, tuple)) else "[" + ", ".join(str(x) for x in v) + "]"])
    d.tab("cfg", "Parameters of the preprocessing configuration (section, name and value).",
          ["Section", "Parameter", "Value"], rows, widths=[1.6, 3.4, 2.2], align=["left", "left", "left"], src=["docs/results/dataset_stats.json (pipeline_config)", "src/leukemia_pp/config.py"])


@appendix("B", "Results of the Shortcut Audit")
def appB(d):
    d.sec("Audit results")
    d.p("Table {T:audit_full} lists the balanced accuracy of a random-forest classifier that sees only the named quantity, under five-fold grouped cross-validation over blocks of 37 consecutive capture numbers without embargo "
        f"(three random-forest seeds; the standard deviation reflects only the seeds; the chance level is {f3(AUD['chance_balanced'])}). The verdicts are the thresholds of the audit tool.")
    d.tab("audit_full", "Shortcut audit: balanced accuracy of a random-forest classifier that sees only the named quantity.",
          ["Group", "Information given to the classifier", "Balanced accuracy", "Standard deviation over seeds", "Verdict"],
          [[a["group"], a["probe"], f3(a["balanced_accuracy"]), f3(a["std"]), a["verdict"] or "-"] for a in AUD["results"]],
          widths=[1.7, 4, 1.3, 1.5, 1.7], align=["left", "left", "center", "center", "left"], src=["docs/results/audit_full_dataset.json"])
    d.p("The caveats of the audit tool are the following. The groups are a proxy for patients, so residual leakage is possible. Near-chance probes after the neutralisation only show that the cleaned image no longer carries the quantity; the colour of the cells can still encode the stain and the session.")


@appendix("C", "Images Misclassified by the Headline Model")
def appC(d):
    rows = misclassified()
    d.sec("List of misclassified images")
    d.p(f"Table {{T:wrong}} lists the {len(rows)} images of the {DS['n_images']} images that the headline model classified incorrectly in the out-of-fold evaluation, with the fold in which each image was tested, "
        "the true and the predicted class, the calibrated confidence of the prediction and the number of cells that were found in the image. The list is sorted by file name.")
    d.tab("wrong", "Images misclassified by the headline model.",
          ["Image", "Fold", "True class", "Predicted class", "Confidence", "Cells"], rows,
          widths=[3.1, 0.8, 1.3, 1.5, 1.6, 0.9], align=["left", "center", "left", "left", "center", "center"], src=["docs/results/cv_run/fold0/predictions.csv (folds 0 to 4)"])


@appendix("D", "Software and Reproduction")
def appD(d):
    d.sec("Code and commands")
    d.p("The code, the configurations and every result file that this document reads are in the project repository (https://github.com/shrirudragoud/leukemia-detection-and-Segmentation). "
        "The main steps are the following; the dataset and the weights of DinoBloom-S are third-party content and are not redistributed with the repository.")
    d.lst(["Preprocessing of the images: leukemia-pp run with the configuration file configs/full_dataset.json, which writes the cached tensors, the cell table and the manifest.",
           "Cross-validation of the headline model: leukemia-ml cv with the configuration file configs/ml/cv_dinobloom_s_frozen_mil.json, which trains one model per fold and writes the pooled summary.",
           "First-iteration recurrent model: leukemia-pp run with the configuration file configs/full_all_representations.json (HDS and BEEMD enabled), then leukemia-ml fbptat, which writes results_for_paper/fbptat, and leukemia-ml fbptat-export, which writes the model files in the folder models.",
           "Comparison of the first iteration with the main model, the demonstration of the application and the model card: scripts/make_fbptat_compare.py and scripts/export_model_card.py; the user guide: scripts/make_gui_guide.py.",
           "Low-rank adaptation: leukemia-ml cv with the configuration file configs/ml/gpu/g01_lora_dinobloom_s.json on a GPU.",
           "Analyses: the scripts in the folder scripts (analysis_leakage.py, analysis_session.py, analysis_stage_ablation.py, analysis_xai.py, benchmark_hds.py) write the result files in docs/results.",
           "Figures: scripts/make_figures.py, scripts/make_stage_figures.py, scripts/make_embedding_fig.py and scripts/make_ft_figures.py, and thesis/scripts/make_charts.py and thesis/scripts/make_flowchart.py for the charts that were added for this document.",
           "This document: python thesis/build_thesis.py reads the result files and writes the content, the equation images and the index files, and python thesis/paginate.py renders the Word file and sets the page numbers."])
    d.p("The test suite is run with pytest. The trained weights of the five fold models and the cached outputs of the preprocessing are not part of the repository and must be regenerated with the steps above.")

    d.sec("Installing and using the application of the first iteration")
    d.p("The application is a Python program with a window (Tkinter) that classifies images with the model files described in Chapter 7. It runs on a CPU, needs no graphics card, and takes about one second per image. "
        "A portable package for Windows (scripts/make_windows_package.py builds it) holds the program, the two model files, the code that they need and the scripts for the installation and the start.")
    d.lst(["Install Python 3.10 to 3.13 from python.org; in the installer, select the component for tcl/tk and the option that adds python.exe to the path.",
           "Unpack the package into a folder that can be written to, for example C:\\FBPTAT.",
           "Run install.bat once. It creates a private environment in the folder .venv, installs PyTorch (CPU build) and the other libraries, and runs a self test that must end with the line \"all checks passed\". The installation needs an internet connection, takes 5 to 10 minutes and about one gigabyte, and it does not change another Python environment, such as the one of the main model.",
           "Run run_gui.bat to start the program. By default, it uses half of the processor cores, and the variable FBPTAT_THREADS changes this.",
           "Single image: Open image, then choose the image. Folder: Choose folder (the sub-folders must be named Benign, Early, Pre and Pro, as in the folder Original of the dataset, not in the folder Segmented), then Run evaluation, then Export table or Save confusion matrix.",
           "For a fair evaluation, load the file fbptat_fbptt_holdout_fold0.pt with Browse and read the rows of the subset test; the other rows were used for the training of that file and are optimistic.",
           "If the installation fails, the notes file of the package lists the common causes: no Python with tcl/tk, no internet connection or a proxy that has to be set in the system variables, and a virus scanner that blocks python.exe."])
    d.p("The steps were tested in a clean private environment on Linux, with the program run on a virtual display. The Windows scripts were not run on a Windows computer, and the figures in Chapter 7 come from that test display, so that the window on Windows looks slightly different.")
