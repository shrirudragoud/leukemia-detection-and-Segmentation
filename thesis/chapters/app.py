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
           "Low-rank adaptation: leukemia-ml cv with the configuration file configs/ml/gpu/g01_lora_dinobloom_s.json on a GPU.",
           "Analyses: the scripts in the folder scripts (analysis_leakage.py, analysis_session.py, analysis_stage_ablation.py, analysis_xai.py, benchmark_hds.py) write the result files in docs/results.",
           "Figures: scripts/make_figures.py, scripts/make_stage_figures.py, scripts/make_embedding_fig.py and scripts/make_ft_figures.py, and thesis/scripts/make_charts.py and thesis/scripts/make_flowchart.py for the charts that were added for this document.",
           "This document: python thesis/build_thesis.py reads the result files and writes the content, the equation images and the index files, and python thesis/paginate.py renders the Word file and sets the page numbers."])
    d.p("The test suite is run with pytest. The trained weights of the five fold models and the cached outputs of the preprocessing are not part of the repository and must be regenerated with the steps above.")
