FBPTAT first-iteration model - Windows package
==============================================
Research prototype, NOT a medical device. This is the first-iteration recurrent model (Elman network trained with
fractional back-propagation through time). It is not the main model of the project. The fractional update rule is a
reconstruction, not verified against the published method.

WHAT IS IN THIS FOLDER
  install.bat          one-time installation (private environment in the folder .venv)
  run_gui.bat          starts the program (GUI)
  predict_image.bat    drag an image onto it: prints the class and probabilities
  self_test.bat        checks the installation
  fbptat_gui.py, self_test.py, src\   the program and the code it needs (no pip install of the package needed)
  models\fbptat_fbptt.pt                 the model to use (trained on all images except one validation stretch)
  models\fbptat_fbptt_holdout_fold0.pt   evaluation model: its test images (fold 0) were never used for training
  FBPTAT_GUI.md, cv_summary.md           notes and the cross-validated results of the method

INSTALL (once, needs internet, about 5 to 10 minutes, about 1 GB of disk)
  1. Python 3.10 to 3.13 for Windows from python.org. In the installer tick "tcl/tk and IDLE" (needed for the window)
     and "Add python.exe to PATH". The Microsoft Store version of Python also works.
  2. Unzip this folder to a path you can write to, for example C:\FBPTAT (avoid Program Files).
  3. Double-click install.bat. It creates .\.venv, installs PyTorch (CPU build) and the other libraries into it,
     and runs a self test. At the end it must say "ALL CHECKS PASSED".
  The installation does not change any other Python environment, so it is safe on the machine that runs the main model.
  The program uses only CPU (no GPU needed) and, by default, half of the CPU cores, so a running main model is not slowed down.
  To use more or fewer cores set the variable FBPTAT_THREADS (for example: set FBPTAT_THREADS=2) before run_gui.bat.

RUN
  Double-click run_gui.bat. A window opens with the model loaded.
  Single image : "Open image...", choose a blood-smear image (BMP, PNG, JPG, TIF). You get the class, the probability of each
                 class, the number of cells, the cell outlines, and whether the image was in the model's training set.
  Evaluate     : "Evaluate folder": choose a folder whose sub-folders are named Benign, Early, Pre, Pro (as in the Kaggle dataset
                 mehradaria/leukemia, folder "Original"). Then "Run evaluation". You get accuracy, balanced accuracy, macro-F1,
                 recall per class and the confusion matrix; "Export CSV" and "Save confusion matrix" save the results.
  Information  : training setup and the cross-validated results of the method.

HOW TO READ AN EVALUATION
  Images that were in the training set give optimistic scores (the program lists them separately).
  For a fair test: in the program click Browse and load models\fbptat_fbptt_holdout_fold0.pt, then evaluate the Original images.
  The rows marked "test" are held-out images; only these (and images that are not in the dataset) count as fair.
  Use the folder "Original" of the dataset, NOT "Segmented": the model needs raw smears.
  The cross-validated result of the method (5 session-aware folds, held-out images) is a balanced accuracy of 0.879
  (95% confidence interval 0.849 to 0.906); this is the reliable number. See cv_summary.md.
  Speed: about 1 second per image on a normal PC.

IF SOMETHING GOES WRONG
  "no suitable Python found"   install Python as described above (with tcl/tk) and run install.bat again.
  pip errors / no internet     check the connection or the proxy (set HTTPS_PROXY=http://host:port before install.bat), run again.
  A different Python wanted    set FBPTAT_PYTHON=C:\Path\to\python.exe before running install.bat. Delete the folder .venv first.
  Window does not open         run self_test.bat and read the message; if Tk fails, reinstall Python with tcl/tk.
  Antivirus blocks pip         allow python.exe in .\.venv for the installation.
  Start again from scratch     delete the folder .venv and run install.bat.
  Show Python error details    set FBPTAT_DEBUG=1 and run self_test.bat.
Uninstall: delete this folder (the installation lives only in it).
