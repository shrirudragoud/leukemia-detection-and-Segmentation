# Open items for the thesis document

Document: `thesis/Leukemia_Detection_Thesis.docx` (and `.pdf`), 89 pages, built by `python thesis/build_thesis.py` then `python thesis/paginate.py`.

## 1. Missing data (placeholders in square brackets)
- Author name, degree, institution, department, month and year (title page); city, date and name (declaration); research guide's name, city and date (certificate; signatures left blank as instructed); names in the acknowledgements; list of publications.
- Plagiarism report and signed declaration (last item of the template checklist) are not part of this build.
- The attached **reference chapters (prelim pages, Chapters 1, 2, 5, 6) were not in the upload**. Only the structure analysis (which summarises them), the template (.docx, .md, .pdf) and the handoff message were available, so wording patterns follow those documents.

## 2. Unverified citations (28 `[CITATION NEEDED]` markers)
| Where | What is unverified |
|---|---|
| Ch. 1 | "about a quarter of childhood cancers" and "symptoms appear late, so detection is at an advanced stage" (from the project synopsis) |
| Ch. 2, 4 | Total-variation denoising (no verified source in the reference set) |
| Ch. 2, 4 | Origin of the Hybrid Diffusion-Steered (HDS) scheme and its use for ultrasound speckle |
| Ch. 2, 5 | Origin of Adaptive Principal Curvature (APC) |
| Ch. 2, 7, 8 | Fractional-order back-propagation (FBPTAT) and maximum-relevance minimum-redundancy feature selection (named in the synopsis) |
| Ch. 6 | Fast Bidimensional EMD (FBEMD) as named in the proposal |
| Ch. 7 | t-SNE original paper |
| Ch. 2 (Table 2.2), Ch. 7 (Table 7.10) | Six literature accuracies quoted from the synopsis (ANN 95.2%, clustering 96-98%, KNN 95.87%, DNN 98.21%, CNN 92.48%, auto-encoder 95%): sources, datasets and protocols unknown |
All other 59 numbered references are from the 62 programmatically verified entries in `paper/REFERENCE_CHECKLIST.md`.
The C-NMC 2019 counts in Table 2.1 are quoted from the synopsis; the dataset record itself is a verified reference.

## 3. Places where results are weaker than the objectives suggest
| Objective | Result | Weakness |
|---|---|---|
| 1 Stabilised HDS (Ch. 4) | +12.3 dB mean gain on synthetic noise; bounded (3000-iteration test) | Benchmark is synthetic; no ground truth for real images, so no quantitative real-tissue result. Not default in the standard run. |
| 2 APC and segmentation (Ch. 5) | 36,167 cells, 0 failed images; background cue reduced to chance | No ground-truth masks, so no Dice/Jaccard (named in the proposal); nucleus found in only 7.6% of cells; cell colour still predicts class (0.798). APC "vessel" naming does not apply to smears. |
| 3 BEEMD (Ch. 6) | exact reconstruction (1.2e-7); features lift hand-made accuracy 0.850 to 0.875 | Pure-IMF rule keeps ~100% of modes (pass-through); slowest stage (752 ms, 83% of the chain). |
| 4 Classifier (Ch. 7) | balanced accuracy 0.968 (95% CI 0.955 to 0.978) | FBPTAT network (proposal) not implemented, no FBPTAT result. Low-rank adaptation was worse (0.917); only 1 of 8 planned GPU configurations ran. |
| 5 Validation (Ch. 5-7) | session-aware folds, audit, calibration (ECE 0.010) | Groups are a capture-order proxy (no patient IDs); one dataset, no external test; background gives higher accuracy than isolated cells; purge/gap analyses are single runs without intervals; calibration fitted and tested on the same dataset; ablation reference A (0.959) differs from the headline (0.968) because it uses a faster probe. |

Proposal items not delivered: FBPTAT classifier, Dice/Jaccard/contour scores, C-NMC 2019 experiments, real patient samples, MATLAB (Python used), GUI details (built separately).

## 4. Files lost with the original container (not in git)
`runs/cv_dinobloom_s_frozen_mil_*/fold*/model.pt` (five fold models), `data/full_run_v2/` (preprocessing output), `data/dataset/` (raw images) and `data/weights/` (DinoBloom weights) were git-ignored and no longer exist. Consequences: `predict.py` and the GUI cannot run until these are regenerated (Appendix D lists the steps); the earlier `predict.py` agreement check and example predictions are not stored in any file, so they were left out of the document. The GPU model (Kaggle session) is not recorded in a tracked file, so it is not named.

## 5. Format choices to confirm
A4 page size; captions 11 pt and tables 10 pt (body is 12 pt as specified); equations are images rendered from LaTeX (KaTeX), not editable Word equations; Contents, List of Figures and List of Tables are static text with page numbers measured on a LibreOffice rendering, so Word may shift a few numbers by one page and the lists should be re-checked; references are an automatic IEEE-like conversion of the stored name-year strings; no figure from a cited study is reproduced in Chapter 2 (the template suggests one; not obtainable or licensed here).

## 6. Pre-submission checklist (template) status
- Every figure, table and equation numbered, captioned and cited before it appears: **checked by script, no findings**.
- Every abbreviation defined at first use and listed up front (24 entries): **checked by script, no findings**.
- Every [n] in the text is in References and the reverse: **checked by script** (59 references, no unresolved tokens).
- Objectives each map to a result and to the Conclusion: **table above; Conclusion paragraphs are tagged objective 1 to 5**.
- Units and values for design parameters: Tables 4.1, 5.1, 5.2, 6.1, 7.2 and Appendix A.
- Spelling, repeated sentences, figure numbering: **spell-checked (no typos found), repeated-sentence and long-paragraph checks clean**.
- Plagiarism report, signed declaration: **not done (see section 1)**.
