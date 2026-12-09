# Open items for the thesis document

Document: `thesis/Leukemia_Detection_Thesis.docx` (and `.pdf`), 103 pages, built by `python thesis/build_thesis.py` then `python thesis/paginate.py`.

## 1. Missing data (placeholders in square brackets)
- Author name, degree, institution, department, month and year (title page); city, date and name (declaration); research guide's name, city and date (certificate; signatures left blank as instructed); names in the acknowledgements; list of publications.
- Plagiarism report and signed declaration (last item of the template checklist) are not part of this build.
- The attached **reference chapters (prelim pages, Chapters 1, 2, 5, 6) were not in the upload**. Only the structure analysis (which summarises them), the template (.docx, .md, .pdf) and the handoff message were available, so wording patterns follow those documents.

## 2. Unverified citations (24 `[CITATION NEEDED]` markers remain, down from 28; the FBPTAT and mRMR items are resolved)
| Where | What is unverified |
|---|---|
| Ch. 1 | "about a quarter of childhood cancers" and "symptoms appear late, so detection is at an advanced stage" (from the project synopsis) |
| Ch. 2, 4 | Total-variation denoising (no verified source in the reference set) |
| Ch. 2, 4 | Origin of the Hybrid Diffusion-Steered (HDS) scheme and its use for ultrasound speckle |
| Ch. 2, 5 | Origin of Adaptive Principal Curvature (APC) |
| Ch. 2 | Resolved: fractional back-propagation [Khan et al. 2018, doi 10.1007/s00034-017-0572-z] and maximum-relevance minimum-redundancy selection [Peng et al. 2005] now cite verified references (Crossref). The mRMR selection itself was not implemented. |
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
| 4 Classifier (Ch. 7) | balanced accuracy 0.968 (95% CI 0.955 to 0.978) | FBPTAT network (proposal) implemented only as a first-iteration CPU model (balanced accuracy 0.879, 95% CI 0.849 to 0.906; 10 epochs, one seed, not converged; no gain over plain BPTT: difference +0.000, p = 0.882). Its fractional update rule is a reconstruction from a third-party summary and is NOT verified against the paper of Khan et al. (2018); the paper full text was not read. It is lower than the main model (0.968) and is not the main model. Low-rank adaptation was worse (0.917); only 1 of 8 planned GPU configurations ran. |
| 5 Validation (Ch. 5-7) | session-aware folds, audit, calibration (ECE 0.010) | Groups are a capture-order proxy (no patient IDs); one dataset, no external test; background gives higher accuracy than isolated cells; purge/gap analyses are single runs without intervals; calibration fitted and tested on the same dataset; ablation reference A (0.959) differs from the headline (0.968) because it uses a faster probe. |

Proposal items not delivered: verified-exact FBPTAT algorithm and a fully trained FBPTAT model (only the first-iteration reconstruction was run), maximum-relevance minimum-redundancy selection, Dice/Jaccard/contour scores, C-NMC 2019 experiments, real patient samples, MATLAB (Python used), GUI details (built separately).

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

## 4. Wording the author must confirm (first iteration vs main model)
- The thesis presents the CPU-trained FBPTAT network as the **first iteration** of the classification block and the attention-based model as the **current iteration** (Ch. 1, Ch. 7 sections 7.1.1, 7.3.10, 7.4, 7.5, Ch. 8, abstract). The text states the order of presentation and explicitly does **not** state when each model was trained or that one was developed from the other. In the actual project record the attention-based model was trained first and the FBPTAT network was run afterwards on a CPU (10 epochs, one seed). If the thesis is to say "we evolved from the recurrent model", that is a statement about the author's history that this document cannot support; the author must decide the wording and be able to defend it.
- Chapter 7 section 7.5 and Appendix D.2 describe the desktop application of the first iteration (screenshots from a Linux virtual display; the Windows scripts were not run on Windows). The separately built GUI of the main model is not described.
