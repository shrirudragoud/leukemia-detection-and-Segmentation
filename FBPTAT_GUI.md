# FBPTAT model file and desktop GUI (first-iteration model)

This is the first-iteration recurrent model (Elman network trained with fractional back-propagation through time, FBPTT),
not the main model of the project. Research prototype, not a medical device. The update rule is a reconstruction (see
`src/leukemia_ml/fbptat.py`). Cross-validated results: `results_for_paper/fbptat/cv_summary.md`.

## Files
| File | What it is |
|---|---|
| `models/fbptat_fbptt.pt` | **Deployment model**: trained on all images except one validation stretch. Self-contained (weights, scaler, feature names, temperature, preprocessing config, stain reference, which images were used for what, cross-validated results). |
| `models/fbptat_fbptt_holdout_fold0.pt` | **Evaluation model**: trained exactly like cross-validation fold 0; its test images were never used. Use it to evaluate on held-out images. |
| `fbptat_gui.py` | The desktop GUI (Tkinter). |
| `src/leukemia_ml/fbptat_infer.py` | Command line / Python use: `python -m leukemia_ml.fbptat_infer models/fbptat_fbptt.pt image.bmp` |
| `src/leukemia_ml/fbptat_deploy.py` | Training and export code (`leukemia-ml fbptat-export`). |

## Install and run (any computer with Python 3.10+ and Tkinter)
```
pip install -e ".[ml]"          # from this repository (installs torch, opencv, numpy, ...)
pip install pillow matplotlib   # GUI image display, confusion-matrix export
python fbptat_gui.py            # loads models/fbptat_fbptt.pt, or pass another model file
```
On Linux, Tkinter may need `sudo apt install python3-tk`.

## Using the GUI
* **Single image**: open an image; the program segments the cells, extracts the 31 features of each cell, runs the network and
  shows the class, the probability of every class, the number of cells and the cell outlines. It also says whether the image
  was in the training set of the model.
* **Evaluate folder**: choose a folder of images. The true class is read from the sub-folder or file name (Benign, Early, Pre,
  Pro). The program lists every prediction and reports accuracy, balanced accuracy, macro-F1, recall per class and the confusion
  matrix, separately for images the model was trained on (optimistic), held-out test images and unseen images. Export the table as CSV and the
  confusion matrix as PNG.
* **Model information**: training setup and the cross-validated results of the method.

**Images:** the dataset is Kaggle `mehradaria/leukemia` (C-NMC style). Point the GUI at the `Original` folder (sub-folders Benign, Early, Pre, Pro), **not** at `Segmented`: the model expects raw smears and finds no cells in the already-segmented copies. Image names are matched to the model's records, so the GUI labels every image as training / validation / test / unseen automatically.

**Reading evaluations honestly:** images that were in the training set give optimistic scores. For a fair test, load
`fbptat_fbptt_holdout_fold0.pt` and evaluate the images of fold 0 (listed in the file), or use images that are not in the dataset.
Speed: about 0.7 seconds per image on a 4-core CPU (HDS and BEEMD preprocessing dominate).

## What was verified
* On 80 held-out images of fold 0, classifying the RAW image through the model file gives the same class as the saved cross-validation predictions in 80 of 80 cases (largest probability difference 0.00001).
* `fbptat_fbptt_holdout_fold0.pt` reproduces cross-validation fold 0 exactly (selected nu = 0.5, balanced accuracy 0.780, macro-F1 0.743).
* The GUI was run under a virtual display (single image, folder evaluation of 48 images, model information tab).
* Held-out fold 0 is the hardest fold of the cross-validation (balanced accuracy 0.780); the pooled cross-validated balanced accuracy is 0.879.

## Re-create the model files
```
leukemia-pp run --input <Original images> --output data/full_run_all --config configs/full_all_representations.json
leukemia-ml fbptat-export --out models/fbptat_fbptt.pt
leukemia-ml fbptat-export --holdout-fold 0 --out models/fbptat_fbptt_holdout_fold0.pt
```
