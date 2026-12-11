# Figure and table index

| Number | Caption | Source files |
|---|---|---|
| Figure 1.1 | Blocks of the work. The numbers refer to the blocks of the project proposal. Block 5 is realised by an attention-based classifier of foundat | thesis/scripts/make_flowchart.py |
| Table 2.1 | Public image datasets of blood cells that are relevant to this work. | - |
| Table 2.2 | Classification approaches listed in the project proposal. The values are quoted from the proposal and are not verified. | - |
| Equation 3.1 | reinhard | derived in the text |
| Equation 3.2 | diff | derived in the text |
| Equation 3.3 | pm | derived in the text |
| Equation 3.4 | bilat | derived in the text |
| Equation 3.5 | eig | derived in the text |
| Equation 3.6 | emd | derived in the text |
| Equation 3.7 | mil | derived in the text |
| Equation 3.8 | bacc | derived in the text |
| Equation 3.9 | f1 | derived in the text |
| Equation 3.10 | sens | derived in the text |
| Table 3.1 | Composition of the dataset by class. | docs/results/dataset_stats.json |
| Figure 3.1 | Example images of the four classes of the dataset, 224 × 224 pixels as supplied. Columns: Benign, Early, Pre, Pro. Differences in background | scripts/make_figures.py |
| Figure 3.2 | Processing pipeline. Solid arrows show the path used for the headline model; the dotted branch produces the hand-made (tabular) features use | scripts/make_figures.py |
| Figure 3.3 | Stain normalisation of one image of each class. Top: input images. Bottom: the same images after normalisation in the Lab colour space with  | scripts/make_stage_figures.py |
| Table 3.2 | Median distance between the background colours (Lab, brightest 30% of the pixels) of images with adjacent capture numbers and of random pair | docs/results/session_structure.json, scripts/analysis_session.py |
| Figure 3.4 | Capture-order structure of the dataset: median colour distance of the image backgrounds for adjacent capture numbers (dark bars) and for ran | docs/results/session_structure.json, scripts/make_figures.py |
| Table 3.3 | Baseline: balanced accuracy of a logistic classifier on hand-made per-cell features (image mean). The chance level is 0.25. | docs/results/stage_ablation.json |
| Equation 4.1 | hds_c | derived in the text |
| Equation 4.2 | hds_u | derived in the text |
| Table 4.1 | Parameters of the stabilised HDS stage. | docs/results/hds_benchmark.json (hds_config) |
| Equation 4.3 | hds_avg | derived in the text |
| Equation 4.4 | hds_dt | derived in the text |
| Equation 4.5 | hds_e | derived in the text |
| Table 4.2 | Peak signal-to-noise ratio in dB (higher is better) of the denoising filters on the synthetic scene, for three noise levels. | docs/results/hds_benchmark.json, scripts/benchmark_hds.py |
| Figure 4.1 | Peak signal-to-noise ratio of the denoising filters as a function of the noise level, for the synthetic scene. | docs/results/hds_benchmark.json, scripts/make_figures.py |
| Figure 4.2 | Denoising of the luminance of an image of the Early class. Top: full image; bottom: zoom on the central region. From left to right: input, b | docs/results/stage_examples.json, scripts/make_stage_figures.py |
| Figure 4.3 | Edge indicator of stabilised HDS. Top: luminance of one image of each class. Bottom: edge indicator, which is dark in flat regions and brigh | scripts/make_stage_figures.py |
| Table 4.3 | Edge indicator of stabilised HDS inside the cells of each class: median and interquartile range of the mean over the whole cell and of the m | docs/results/stage_layer_stats.json |
| Table 4.4 | Comparison of denoising methods on the synthetic scene: PSNR in dB for three noise levels and the mean gain over the noisy input. | docs/results/hds_benchmark.json |
| Equation 5.1 | hessian | derived in the text |
| Equation 5.2 | apc | derived in the text |
| Equation 5.3 | log | derived in the text |
| Table 5.1 | Parameters of the response layers. | src/leukemia_pp/config.py (ResponseConfig) |
| Equation 5.4 | thr | derived in the text |
| Table 5.2 | Parameters of the segmentation stage. | src/leukemia_pp/config.py (SegmentationConfig) |
| Equation 5.5 | wb | derived in the text |
| Equation 5.6 | crop | derived in the text |
| Figure 5.1 | Response layers of one image of the Early class. From left to right: denoised grey image, adaptive principal curvature, Laplacian of Gaussia | scripts/make_stage_figures.py |
| Figure 5.2 | Cell segmentation. Left column: stain-normalised input. Right column: detected cell boundaries (green). Touching cells are split by the wate | scripts/make_figures.py |
| Figure 5.3 | Segmentation for one image of each class. Top: smoothed a^*^ score. Middle: cell instances after watershed splitting (random colours; border | scripts/make_stage_figures.py |
| Table 5.3 | Segmentation outcome by class: cells found, cells per image, median cell area, share of cells touching the image border and share of cells f | docs/results/dataset_stats.json |
| Figure 5.4 | Shortcut neutralisation. Top: stain-normalised images. Bottom: the same images with everything outside the cells replaced by a neutral fill  | scripts/make_stage_figures.py |
| Figure 5.5 | Outputs for one image of the Early class: the neutralised image, its grey version and the isolated 112 × 112 pixel crops of the first four c | scripts/make_stage_figures.py |
| Figure 5.6 | Shortcut audit: balanced accuracy of a random-forest classifier that sees only the named quantity (chance level 0.25). | docs/results/audit_full_dataset.json, thesis/scripts/make_charts.py |
| Table 5.4 | Per-cell features by class (median and interquartile range, in parentheses) for cells that do not touch the image border. GLCM: grey-level c | docs/results/feature_stats.json |
| Table 5.5 | Segmentation approaches: principle and need for annotated masks. | src/leukemia_pp/segmentation.py |
| Table 5.6 | Balanced accuracy of a logistic classifier that receives only one group of hand-made per-cell features (image mean). | docs/results/stage_ablation.json |
| Equation 6.1 | emd_sum | derived in the text |
| Equation 6.2 | sift | derived in the text |
| Equation 6.3 | win | derived in the text |
| Equation 6.4 | sd | derived in the text |
| Equation 6.5 | ens | derived in the text |
| Equation 6.6 | period | derived in the text |
| Equation 6.7 | rule | derived in the text |
| Table 6.1 | Parameters of the BEEMD stage and of the pure-IMF selection. | src/leukemia_pp/config.py (BEEMDConfig), src/leukemia_pp/emd.py |
| Figure 6.1 | BEEMD and pure-IMF selection for the luminance of an image of the Early class. The four IMFs are ordered from fine to coarse. Also shown are | docs/results/stage_examples.json, scripts/make_stage_figures.py |
| Table 6.2 | Decomposition of the example image of Figure 6.1. | docs/results/stage_examples.json |
| Table 6.3 | Per-cell BEEMD features by class (median over cells). | docs/results/stage_layer_stats.json |
| Figure 6.2 | Balanced accuracy of a logistic classifier on hand-made features (chance level 0.25). (a) Each feature group alone. (b) Groups added step by | docs/results/stage_ablation.json, thesis/scripts/make_charts.py |
| Table 6.4 | Balanced accuracy of the hand-made feature groups, alone and in combination (mean over three rotations of the fold boundaries). | docs/results/stage_ablation.json, scripts/analysis_stage_ablation.py |
| Figure 6.3 | Processing time of each stage for one image of 224 × 224 pixels on a CPU. | docs/results/stage_examples.json, thesis/scripts/make_charts.py |
| Table 6.5 | Empirical mode decomposition methods: construction and properties. | src/leukemia_pp/emd.py |
| Table 7.1 | Iterations of the classification block under the same five contiguous folds (embargo 37); out-of-fold predictions of every image, 95% cluste | results_for_paper/fbptat/cv_summary.json, docs/results/cv_dinobloom_s_frozen_mil.json, results_for_paper/g01_lora_dinobloom_s/cv_summary.json |
| Equation 7.1 | embargo | derived in the text |
| Table 7.2 | Number of images in the training, validation and test sets of each fold of the headline model. | docs/results/cv_dinobloom_s_frozen_mil.json |
| Equation 7.2 | attn | derived in the text |
| Equation 7.3 | bag | derived in the text |
| Table 7.3 | Parameters of the headline model. | docs/results/cv_dinobloom_s_frozen_mil_config.json, src/leukemia_ml/config.py |
| Equation 7.4 | loss | derived in the text |
| Equation 7.5 | lr | derived in the text |
| Equation 7.6 | temp | derived in the text |
| Equation 7.7 | ece | derived in the text |
| Equation 7.8 | lora | derived in the text |
| Table 7.4 | Headline result of the frozen DinoBloom-S encoder with the attention head on isolated, neutralised cell crops. Out-of-fold predictions of th | docs/results/cv_dinobloom_s_frozen_mil.json |
| Figure 7.1 | (a) Pooled out-of-fold confusion matrix of the headline model (counts; rows are the true classes). (b) Balanced accuracy of each of the five | docs/results/cv_dinobloom_s_frozen_mil.json, scripts/make_figures.py |
| Table 7.5 | Per-class measures of the headline model on the pooled out-of-fold predictions (one-vs-rest AUROC and average precision for the probabilitie | docs/results/cv_dinobloom_s_frozen_mil.json, docs/results/curve_summary.json |
| Figure 7.2 | Discrimination of each class from the other three on the pooled out-of-fold predictions. (a) Receiver operating characteristic curves. (b) P | docs/results/curve_summary.json, scripts/make_figures.py |
| Figure 7.3 | Training of the attention head in each of the five folds. (a) Training loss. (b) Validation balanced accuracy. (c) Learning rate by epoch. | docs/results/cv_run/fold0/train_log.jsonl, scripts/make_figures.py |
| Figure 7.4 | Calibration of the temperature-scaled probabilities on the pooled out-of-fold predictions. (a) Reliability diagram: observed accuracy agains | docs/results/cv_run/predictions.csv, scripts/make_figures.py |
| Table 7.6 | Temperature and expected calibration error of each fold before and after temperature scaling. | docs/results/cv_run/fold0/metrics.json (and folds 1 to 4) |
| Figure 7.5 | (a) Accuracy of the headline model by the number of cells found in the image (n is the number of images). (b) Distribution of the largest at | docs/results/cells_summary.json, scripts/make_figures.py |
| Figure 7.6 | Attention of the headline model for one correctly classified test image of each class (fold 1). Left: the most-attended cell. Right: attenti | docs/results/xai_summary.json, scripts/analysis_xai.py, scripts/crop_xai_fig.py |
| Figure 7.7 | Two-dimensional t-SNE projection of the image embeddings of the frozen encoder (mean over the cells of an image, after reduction to 50 princ | docs/results/embedding_summary.json, scripts/make_embedding_fig.py |
| Table 7.7 | Effect of the input representation on balanced accuracy for a frozen DinoBloom-S encoder and a logistic head (five contiguous folds, embargo | docs/results/ablation_sources_contiguous.json |
| Figure 7.8 | Balanced accuracy of the five input variants A to E with 95% cluster-bootstrap intervals over session groups (contiguous folds, embargo 37). | docs/results/ablation_sources_contiguous.json, scripts/make_figures.py |
| Table 7.8 | Random-block folds: training images within the purge distance of a test image are removed and compared with the removal of the same number o | docs/results/leakage_analysis.json, scripts/analysis_leakage.py |
| Table 7.9 | Contiguous folds with an increasing gap between the training images and the test segment, compared with random removal of the same number of | docs/results/leakage_analysis.json, scripts/analysis_leakage.py |
| Figure 7.9 | Dependence of accuracy on proximity in capture number. (a) Random-block folds: purging (solid) against random removal (dashed). (b) Contiguo | docs/results/leakage_analysis.json, scripts/make_figures.py |
| Table 7.10 | Frozen encoder against low-rank adaptation under the same five contiguous folds (embargo 37). | results_for_paper/g01_lora_dinobloom_s/cv_summary.json, docs/results/cv_dinobloom_s_frozen_mil.json |
| Figure 7.10 | Frozen encoder (headline) against low-rank adaptation (g01). (a) Recall per class. (b) Balanced accuracy of each fold. | results_for_paper/g01_lora_dinobloom_s/cv_summary.json, docs/results/cv_dinobloom_s_frozen_mil.json, thesis/scripts/make_charts.py |
| Figure 7.11 | Training curves of the low-rank adaptation in the five folds: training loss, validation macro-F1 (star: best epoch) and learning rate. | results_for_paper/g01_lora_dinobloom_s/fold0_train_log.jsonl (folds 0 to 4), scripts/make_ft_figures.py |
| Figure 7.12 | Pooled out-of-fold confusion matrix of the low-rank adaptation (g01). | results_for_paper/g01_lora_dinobloom_s/cv_summary.json, scripts/make_ft_figures.py |
| Table 7.11 | First-iteration recurrent model (FBPTT) against back-propagation through time (BPTT) and a logistic head on image-mean features, pooled over | results_for_paper/fbptat/cv_summary.json, docs/results/cv_dinobloom_s_frozen_mil.json |
| Table 7.12 | Per-fold results of the FBPTT network. The validation macro-F1 is that of the selected order nu, and the other values are those of the test  | results_for_paper/fbptat/cv_summary.json |
| Table 7.13 | First-iteration FBPTT network against the main attention model on the same images and folds. | results_for_paper/fbptat/compare.json, scripts/make_fbptat_compare.py |
| Figure 7.13 | Pooled out-of-fold confusion matrices on the same images: (a) first-iteration FBPTT network, (b) main attention model. Counts and row percen | results_for_paper/fbptat/fold0_predictions.csv (folds 0 to 4), docs/results/cv_run/fold0/predictions.csv (folds 0 to 4), scripts/make_fbptat_compare.py |
| Figure 7.14 | (a) One-vs-rest ROC curves per class, (b) recall per class and (c) reliability of the confidence, for the first-iteration network and the ma | results_for_paper/fbptat/*_predictions.csv, docs/results/cv_run/*/predictions.csv, scripts/make_fbptat_compare.py |
| Figure 7.15 | Training of the first-iteration network in the five folds: (a) training loss and (b) validation macro-F1 of FBPTT (solid) and BPTT (dashed), | results_for_paper/fbptat/fold*_train_log_*.jsonl, scripts/make_fbptat_compare.py |
| Table 7.14 | Exported model files of the first iteration. The validation stretch is used to select the order nu and to fit the temperature; the held-out  | results_for_paper/fbptat/model_files.json, models/fbptat_fbptt.pt, models/fbptat_fbptt_holdout_fold0.pt |
| Figure 7.16 | Single-image tab of the desktop application of the first iteration, with the held-out fold-0 model: cell outlines, predicted class, probabil | docs/gui_screens/1_single_image.png, fbptat_gui.py |
| Figure 7.17 | Folder-evaluation tab: the table of predictions with the subset of every image, and the metrics below it, which are reported separately for  | docs/gui_screens/2_evaluate_folder.png, results_for_paper/fbptat/gui_demo.json |
| Figure 7.18 | Model-information tab: network, training setup, validation and held-out scores, and the cross-validated results of FBPTT, BPTT and the logis | docs/gui_screens/3_model_information.png, results_for_paper/fbptat/model_files.json |
| Table 7.15 | Classification approaches: values listed in the project proposal and measured results of this work. | docs/results/stage_ablation.json, docs/results/cv_dinobloom_s_frozen_mil.json, results_for_paper/g01_lora_dinobloom_s/cv_summary.json |
| Table A.1 | Parameters of the preprocessing configuration (section, name and value). | docs/results/dataset_stats.json (pipeline_config), src/leukemia_pp/config.py |
| Table B.1 | Shortcut audit: balanced accuracy of a random-forest classifier that sees only the named quantity. | docs/results/audit_full_dataset.json |
| Table C.1 | Images misclassified by the headline model. | docs/results/cv_run/fold0/predictions.csv (folds 0 to 4) |
