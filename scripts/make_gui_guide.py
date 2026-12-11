"""PDF/DOCX user guide of the FBPTAT GUI with screenshots (numbers read from the saved result files)."""
import json
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

R = Path(__file__).resolve().parent.parent
S = json.load(open(R / "results_for_paper/fbptat/cv_summary.json")); p = S["pooled"]; ci = S["pooled_ci"]["balanced_accuracy"]
doc = Document(); sec = doc.sections[0]; sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = sec.bottom_margin = Cm(2.0)
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11); st.paragraph_format.space_after = Pt(6)
for n, sz in (("Heading 1", 16), ("Heading 2", 13)):
    h = doc.styles[n]; h.font.name = "Calibri"; h.font.size = Pt(sz); h.font.bold = True; h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)

def P(t, bold=False, italic=False, align=None, size=None):
    q = doc.add_paragraph(); r = q.add_run(t); r.bold = bold; r.italic = italic
    if size: r.font.size = Pt(size)
    if align: q.alignment = align
    return q
def B(t, style="List Bullet"):
    q = doc.add_paragraph(style=style); q.add_run(t); return q
def N(t): return B(t, "List Number")
def code(t):
    q = doc.add_paragraph(); r = q.add_run(t); r.font.name = "Consolas"; r.font.size = Pt(10)
    q.paragraph_format.left_indent = Cm(0.8); q.paragraph_format.space_after = Pt(4)
    pPr = q._p.get_or_add_pPr(); sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "EEEEEE"); pPr.append(sh)
def shot(f, cap, w=16.3):
    doc.add_picture(str(R / "docs/gui_screens" / f), width=Cm(w)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = P(cap, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=9.5)
def table(head, rows, widths):
    t = doc.add_table(rows=1, cols=len(head)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(head):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(10)
        sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "DCE6F1"); c._tc.get_or_add_tcPr().append(sh)
    for row in rows:
        cs = t.add_row().cells
        for i, v in enumerate(row):
            cs[i].text = ""; r = cs[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(10)
    for row in t.rows:
        for c, w in zip(row.cells, widths): c.width = Cm(w)
    doc.add_paragraph()

t = P("FBPTAT Model and Desktop GUI", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=22)
P("What the program does, how to install it on Windows, and how to use it", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
P("Research prototype, not a medical device. This is the first-iteration recurrent model of the project (an Elman network trained with fractional back-propagation through time). It is not the main model, and its fractional update rule is a reconstruction that was not verified against the published method.", italic=True, size=10)

doc.add_heading("1. What the program does", 1)
P("The program classifies a blood-smear image into one of four classes (Benign, Early, Pre, Pro). For every image it runs the same chain that produced the training data:")
for x in ["stain normalisation and denoising of the raw image;", "HDS edge detection and segmentation of the white blood cells (APC response, watershed);", "BEEMD pure-IMF features, so that every cell is described by 31 numbers;",
          "the recurrent network reads the cells of the image one after the other (largest cell first, at most 64 cells) and gives four class probabilities, which are calibrated with a temperature."]: B(x)
P("The window has three tabs: single image, evaluate a folder of images, and model information. It works fully offline and on a CPU, and takes about one second per image.")

doc.add_heading("2. Installation on Windows", 1)
P("You need: Windows 10 or 11, about 1 GB of free disk space, an internet connection for the first installation only, and Python 3.10 to 3.13 from python.org.")
N("Install Python from python.org/downloads/windows. In the installer tick \"tcl/tk and IDLE\" (the window needs it) and \"Add python.exe to PATH\".")
N("Unzip FBPTAT_Windows.zip to a folder you can write to, for example C:\\FBPTAT (not Program Files).")
N("Double-click install.bat. It creates a private environment in the folder .venv, installs PyTorch (CPU build, about 200 MB) and the other libraries, and runs a self test. It takes 5 to 10 minutes. The last lines must read ALL CHECKS PASSED.")
N("Double-click run_gui.bat to start the program.")
P("The installation lives only in the unzipped folder and does not change any other Python environment, so it is safe on a machine that already runs another model. The program uses only the CPU and, by default, half of the cores; set the variable FBPTAT_THREADS (for example set FBPTAT_THREADS=2) before run_gui.bat to change this. To remove everything, delete the folder.")
P("Other files in the folder:", bold=True)
table(["File", "Purpose"], [["install.bat", "one-time installation"], ["run_gui.bat", "starts the GUI"], ["self_test.bat", "checks the installation again"], ["predict_image.bat", "drag an image onto it to print the class and the probabilities"],
                            ["models\\fbptat_fbptt.pt", "the model to use (trained on all images except one validation stretch)"], ["models\\fbptat_fbptt_holdout_fold0.pt", "evaluation model: its 652 test images were never used for training"],
                            ["README_WINDOWS.txt", "short version of this guide"]], [6.5, 9.8])
P("On Linux or macOS the same package works with: python3 -m venv .venv, then pip install torch and pip install -r requirements.txt inside it, then python fbptat_gui.py (Tkinter must be installed, for example sudo apt install python3-tk).", size=10)

doc.add_heading("3. Using the program", 1)
doc.add_heading("3.1 Single image", 2)
shot("1_single_image.png", "Figure 1. Single image tab. The image shows the outlines of the cells found; the panel shows the class, the probabilities and the subset of the image.", 15.5)
for x in ["Click Open image... and choose a blood-smear image (BMP, PNG, JPG or TIF).", "The program shows the image with a yellow outline around every cell it used, the predicted class with its probability, a bar for each class, and the number of cells found.",
          "Subset tells whether this image was in the training set of the loaded model (the result is then optimistic), in the validation stretch, a held-out test image, or not in the dataset at all (both of the last two are fair).",
          "If the folder or the file name contains the class (Benign, Early, Pre, Pro), the program also says whether the prediction is correct.", "Show cell outlines switches the outlines on and off; Save result... writes the probabilities to a CSV file."]: B(x)
doc.add_heading("3.2 Evaluate a folder", 2)
shot("2_evaluate_folder.png", "Figure 2. Evaluate folder tab after a run of 48 images: the table of predictions and the metrics below it.", 15.5)
for x in ["Click Choose folder... and select a folder of images. The true class is read from the sub-folder or the file name. For the Kaggle dataset mehradaria/leukemia choose the folder Original (sub-folders Benign, Early, Pre, Pro), not Segmented.",
          "Click Run evaluation. The table fills image by image with the true class, the prediction, the confidence and the subset; Stop ends the run early.",
          "The box below the table reports accuracy, balanced accuracy, macro-F1, the recall of every class and the confusion matrix, separately for training images (optimistic), validation images, held-out test images (fair) and images outside the dataset (fair).",
          "Export CSV... saves every prediction and probability; Save confusion matrix... saves a PNG of the confusion matrix."]: B(x)
doc.add_heading("3.3 Model information", 2)
shot("3_model_information.png", "Figure 3. Model information tab of the held-out fold 0 model: setup, validation and test scores, and the cross-validated results of the method.", 15.5)
P("This tab lists the network, the training setup (10 epochs, 32 hidden units, selected fractional order, temperature), the number of images used for training, validation and test, the scores on the validation and held-out test stretches, and the cross-validated results of the method.")
doc.add_heading("3.4 Choosing the model", 2)
P("Click Browse... (top of the window) to load another model file. Use fbptat_fbptt.pt for everyday classification. Use fbptat_fbptt_holdout_fold0.pt when you want a fair evaluation: only the images marked test in the table (the 652 images of fold 0) are held out; all other dataset images were part of its training.")

doc.add_heading("4. What numbers to expect", 1)
P("The reliable estimate is the cross-validation of the method (5 session-aware folds, every image tested while held out):")
table(["Quantity", "Value"], [["Balanced accuracy", f"{p['balanced_accuracy']:.3f} (95% CI {ci['lo']:.3f} to {ci['hi']:.3f})"], ["Accuracy", f"{p['accuracy']:.3f}"], ["Macro-F1", f"{p['macro_f1']:.3f}"],
                              ["AUROC (one-vs-rest)", f"{p['auroc_ovr']:.3f}"], ["Sensitivity / specificity (malignant vs benign)", f"{p['sensitivity']:.3f} / {p['specificity']:.3f}"],
                              ["Recall Benign / Early / Pre / Pro", " / ".join(f"{v:.3f}" for v in p["per_class_recall"])],
                              ["Balanced accuracy per fold", ", ".join(f"{f['test']['balanced_accuracy']:.3f}" for f in S["per_fold"])]], [8, 8.3])
P("The held-out fold 0 model scores 0.780 balanced accuracy on its own 652 test images. This is the hardest fold, and its Pre recall is low. Expect the evaluation in the GUI to give about this value on the held-out images and clearly higher values on training images; the second number is not a measure of quality. The attention-based main model of the project scores 0.968 balanced accuracy on the same folds.")

doc.add_heading("5. Troubleshooting", 1)
table(["Message or problem", "What to do"], [["no suitable Python found", "Install Python as in section 2, with tcl/tk, and run install.bat again."],
        ["pip errors, no internet", "Check the connection. Behind a proxy set HTTPS_PROXY=http://host:port before install.bat."],
        ["a different Python is wanted", "set FBPTAT_PYTHON=C:\\Path\\to\\python.exe, delete the folder .venv, run install.bat."],
        ["the window does not open", "Run self_test.bat and read the message. If Tkinter fails, reinstall Python with tcl/tk."],
        ["antivirus blocks the installation", "Allow python.exe inside the folder .venv while installing."],
        ["\"no cells found in this image\"", "The image is not a raw smear, or it is the already segmented copy. Use the Original images."],
        ["start again from scratch", "Delete the folder .venv and run install.bat."]], [6, 10.3])

doc.add_heading("6. Limits and verification", 1)
for x in ["Research prototype, not a medical device: it must not be used for diagnosis.", "The model was trained on one dataset (Kaggle mehradaria/leukemia) and was not tested on an external site.",
          "The training budget was short (10 epochs, one seed) and the network was not fully converged; the fractional training step gave no measurable gain over ordinary back-propagation through time (difference +0.000).",
          "Verified: classifying raw images through the model file reproduces the saved cross-validation predictions on 80 of 80 held-out images; the installation steps were tested in a clean private environment and the program was run on a virtual display (Linux). The Windows batch scripts have not been run on a real Windows machine; the screenshots come from the Linux test display and the look of the window on Windows differs slightly."]: B(x)
out = R / "docs/comparison/FBPTAT_GUI_Guide.docx"; doc.save(out); print(out)
