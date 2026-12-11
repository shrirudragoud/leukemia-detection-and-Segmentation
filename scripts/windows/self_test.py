"""Checks the installation: libraries, both model files, and a classification of a synthetic smear. Exit code 0 = all passed."""
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
ok = True


def step(name, fn):
    global ok
    try:
        msg = fn()
        print(f"[PASS] {name}" + (f": {msg}" if msg else ""))
    except Exception as e:
        ok = False
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")
        if os.environ.get("FBPTAT_DEBUG"):
            traceback.print_exc()


def libs():
    import cv2, numpy, PIL, scipy, skimage, torch
    assert sys.version_info >= (3, 10), "Python 3.10 or newer is required"
    return f"python {sys.version.split()[0]}, torch {torch.__version__}, numpy {numpy.__version__}, opencv {cv2.__version__}"


def tk_ok():
    import tkinter
    r = tkinter.Tk(); r.destroy()
    return f"Tk {tkinter.TkVersion}"


def synthetic():
    import cv2
    import numpy as np
    img = np.empty((224, 224, 3), np.uint8); img[:] = (235, 242, 238)
    for y, x, r in ((150, 110, 12), (40, 170, 12), (190, 40, 12)):
        cv2.circle(img, (x, y), r, (200, 175, 165), -1)
    for y, x, r in ((60, 50, 22), (140, 150, 26)):
        cv2.circle(img, (x, y), r, (215, 150, 185), -1); cv2.circle(img, (x, y), int(r * .65), (170, 60, 130), -1)
    return np.clip(img.astype(np.int16) + np.random.RandomState(0).randint(-3, 4, img.shape), 0, 255).astype(np.uint8)


def models():
    from leukemia_ml.fbptat_infer import FbptatPredictor
    out = []
    for f in sorted((ROOT / "models").glob("*.pt")):
        P = FbptatPredictor(f)
        r = P.predict_bgr(synthetic(), "selftest")
        assert r.ok and abs(r.probs.sum() - 1) < 1e-5, f"{f.name}: classification failed ({r.message})"
        out.append(f"{f.name} -> {r.label} ({r.used_cells} cells)")
    assert out, "no model file in the models folder"
    return "; ".join(out)


step("libraries", libs)
step("Tkinter (GUI)", tk_ok)
step("model files and a full classification of a synthetic smear", models)
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED - see the messages above and README_WINDOWS.txt")
sys.exit(0 if ok else 1)
