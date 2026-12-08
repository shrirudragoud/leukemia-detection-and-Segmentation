#!/usr/bin/env python3
"""Simple desktop GUI for the first-iteration FBPTAT (FBPTT) model.

    python fbptat_gui.py [models/fbptat_fbptt.pt]

Tabs: single image (outlines, probabilities) | evaluate a folder of labelled images (metrics, confusion matrix, CSV) |
model information (training setup and the cross-validated results of the method).
Research prototype, not a medical device. Needs: pip install torch opencv-python pillow numpy  (+ this repository: pip install -e .)
"""
from __future__ import annotations

import csv
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
if (ROOT / "src").is_dir():                      # portable folder: the code sits next to this file, no installation of the package needed
    import sys
    sys.path.insert(0, str(ROOT / "src"))
DEFAULT_MODEL = ROOT / "models" / "fbptat_fbptt.pt"
COLORS = ["#4C78A8", "#59A14F", "#E15759", "#B07AA1"]
FLAG_TEXT = {"train": "image was in the TRAINING set (result is optimistic)", "val": "image was in the validation stretch (used to stop training)",
             "test": "held-out TEST image (fair)", "unseen": "image not in the original dataset (fair)"}


class App(tk.Tk):
    def __init__(self, model_path: Path | None):
        super().__init__()
        self.title("FBPTAT first-iteration model: research prototype, not a medical device")
        self.geometry("1100x760")
        self.pred = None
        self.q: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.rows: list[dict] = []
        self.photo = None
        self._build()
        self.after(100, self._poll)
        if model_path and Path(model_path).exists():
            self.model_var.set(str(model_path))
            self.load_model()

    # ------------------------------------------------------------------ layout
    def _build(self):
        top = ttk.Frame(self, padding=6); top.pack(fill="x")
        ttk.Label(top, text="Model file:").pack(side="left")
        self.model_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.model_var, width=70).pack(side="left", padx=4)
        ttk.Button(top, text="Browse...", command=self.browse_model).pack(side="left")
        ttk.Button(top, text="Load", command=self.load_model).pack(side="left", padx=4)
        self.status = tk.StringVar(value="No model loaded.")
        ttk.Label(self, textvariable=self.status, foreground="#444", padding=(8, 0)).pack(fill="x")
        self.nb = ttk.Notebook(self); self.nb.pack(fill="both", expand=True, padx=6, pady=6)
        self.t1, self.t2, self.t3 = ttk.Frame(self.nb), ttk.Frame(self.nb), ttk.Frame(self.nb)
        self.nb.add(self.t1, text="Single image"); self.nb.add(self.t2, text="Evaluate folder"); self.nb.add(self.t3, text="Model information")
        self._build_single(); self._build_eval(); self._build_info()

    def _build_single(self):
        bar = ttk.Frame(self.t1, padding=4); bar.pack(fill="x")
        ttk.Button(bar, text="Open image...", command=self.open_image).pack(side="left")
        self.outline = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="show cell outlines", variable=self.outline, command=self._show_image).pack(side="left", padx=10)
        ttk.Button(bar, text="Save result...", command=self.save_single).pack(side="left")
        body = ttk.Frame(self.t1); body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, bg="#222", width=560, height=520); self.canvas.pack(side="left", fill="both", expand=True, padx=4)
        right = ttk.Frame(body, padding=8); right.pack(side="right", fill="y")
        self.result_var = tk.StringVar(value="Open an image to classify it.")
        ttk.Label(right, textvariable=self.result_var, font=("TkDefaultFont", 16, "bold"), wraplength=380).pack(anchor="w")
        self.info_var = tk.StringVar()
        ttk.Label(right, textvariable=self.info_var, wraplength=380, justify="left").pack(anchor="w", pady=6)
        self.bars = tk.Canvas(right, width=380, height=170, bg="white", highlightthickness=0); self.bars.pack(anchor="w", pady=6)
        self.true_var = tk.StringVar()
        ttk.Label(right, textvariable=self.true_var, wraplength=380).pack(anchor="w")

    def _build_eval(self):
        bar = ttk.Frame(self.t2, padding=4); bar.pack(fill="x")
        ttk.Button(bar, text="Choose folder...", command=self.choose_folder).pack(side="left")
        self.folder_var = tk.StringVar(value="Folder with images; the class is taken from the sub-folder or file name (Benign, Early, Pre, Pro).")
        ttk.Label(bar, textvariable=self.folder_var, wraplength=700).pack(side="left", padx=8)
        bar2 = ttk.Frame(self.t2, padding=4); bar2.pack(fill="x")
        self.run_btn = ttk.Button(bar2, text="Run evaluation", command=self.run_eval); self.run_btn.pack(side="left")
        ttk.Button(bar2, text="Stop", command=self.cancel.set).pack(side="left", padx=4)
        ttk.Button(bar2, text="Export CSV...", command=self.export_csv).pack(side="left", padx=4)
        ttk.Button(bar2, text="Save confusion matrix...", command=self.save_cm).pack(side="left")
        self.prog = ttk.Progressbar(bar2, length=260); self.prog.pack(side="left", padx=10)
        self.prog_var = tk.StringVar(); ttk.Label(bar2, textvariable=self.prog_var).pack(side="left")
        mid = ttk.Frame(self.t2); mid.pack(fill="both", expand=True)
        cols = ("image", "true", "pred", "confidence", "subset")
        self.tree = ttk.Treeview(mid, columns=cols, show="headings", height=12)
        for c, w in zip(cols, (260, 80, 80, 90, 120)):
            self.tree.heading(c, text=c); self.tree.column(c, width=w)
        self.tree.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(mid, command=self.tree.yview); sb.pack(side="left", fill="y"); self.tree.configure(yscrollcommand=sb.set)
        self.metrics_txt = tk.Text(self.t2, height=14, font=("Courier", 10)); self.metrics_txt.pack(fill="x", padx=4, pady=4)
        self.files: list[Path] = []

    def _build_info(self):
        self.info_txt = tk.Text(self.t3, font=("Courier", 10), wrap="word"); self.info_txt.pack(fill="both", expand=True, padx=4, pady=4)

    # ------------------------------------------------------------------ model
    def browse_model(self):
        p = filedialog.askopenfilename(title="Model file", filetypes=[("Model", "*.pt"), ("All", "*.*")])
        if p:
            self.model_var.set(p)
            self.load_model()

    def load_model(self):
        try:
            from leukemia_ml.fbptat_infer import FbptatPredictor
            self.pred = FbptatPredictor(self.model_var.get())
        except Exception as e:
            self.pred = None
            messagebox.showerror("Model", f"Cannot load the model file:\n{e}")
            return
        m = self.pred.meta
        kind = "held-out fold %d" % m["holdout_fold"] if m["holdout_fold"] is not None else "trained on all images except a validation stretch"
        self.status.set(f"Loaded: {Path(self.pred.path).name}  |  {kind}  |  classes: {', '.join(self.pred.classes)}")
        self._fill_info()

    def _need_model(self) -> bool:
        if self.pred is None:
            messagebox.showinfo("Model", "Load a model file first.")
            return False
        return True

    def _fill_info(self):
        m, t = self.pred.meta, self.info_txt
        t.delete("1.0", "end")
        w = lambda s="": t.insert("end", s + "\n")
        w(m["model"]); w(m["warning"]); w()
        fc = m["fit_config"]
        w(f"Selected configuration : {m['selected']} (fractional order nu = {m['nu']}; chosen by validation macro-F1)")
        w(f"Network                 : Elman RNN, {fc['hidden']} hidden units, {len(m['feature_names'])} input features per cell, cells sorted by decreasing area (max {m['max_len']})")
        w(f"Training                : {fc['epochs']} epochs, batch {fc['batch']}, lr {fc['lr']}, fractional lr {fc['frac_lr']}, seed {fc['seed']}, temperature {m['temperature']:.3f}")
        w(f"Images                  : train {m['n_train_images']}, validation {m['n_val_images']}, held-out test {m['n_test_images']}")
        v = m.get("val_metrics") or {}
        if v:
            w(f"Validation stretch      : balanced accuracy {v['balanced_accuracy']:.3f}, macro-F1 {v['macro_f1']:.3f}")
        h = m.get("heldout_metrics") or {}
        if h:
            w(f"Held-out test (once)    : balanced accuracy {h['balanced_accuracy']:.3f}, macro-F1 {h['macro_f1']:.3f}, AUROC {h['auroc_ovr']:.3f}")
        cv = m.get("cv_reference")
        w()
        if cv:
            w("Cross-validated results of this method (5 session-aware folds, held-out images, pooled):")
            p, c = cv["pooled"], cv["pooled_ci"]["balanced_accuracy"]
            w(f"  FBPTT     balanced accuracy {p['balanced_accuracy']:.3f} (95% CI {c['lo']:.3f} to {c['hi']:.3f}), macro-F1 {p['macro_f1']:.3f}, AUROC {p['auroc_ovr']:.3f}")
            for k, b in cv["baselines"].items():
                w(f"  {k:<9} balanced accuracy {b['pooled']['balanced_accuracy']:.3f}, macro-F1 {b['pooled']['macro_f1']:.3f}")
            w("  per fold (balanced accuracy): " + ", ".join(f"{f['fold']}: {f['balanced_accuracy']:.3f}" for f in cv["per_fold"]))
        w()
        w("How to read evaluations in this program: images listed as TRAINING were seen by the model, so their scores are optimistic.")
        w("Only 'test' and 'unseen' images give a fair estimate. The cross-validated numbers above are the reliable ones.")
        w("The fractional update rule is a reconstruction from a secondary description; the main model of the project is the attention-based model.")

    # ------------------------------------------------------------------ single image
    def open_image(self):
        if not self._need_model():
            return
        p = filedialog.askopenfilename(title="Image", filetypes=[("Images", "*.bmp *.png *.jpg *.jpeg *.tif *.tiff"), ("All", "*.*")])
        if not p:
            return
        self.result_var.set("Working... (segmentation, features, classification)")
        self.info_var.set(""); self.true_var.set(""); self.bars.delete("all")
        self.cur_path = Path(p)
        threading.Thread(target=lambda: self.q.put(("single", self.pred.predict_file(p))), daemon=True).start()

    def _show_image(self):
        r = getattr(self, "last", None)
        if r is None:
            return
        from leukemia_ml.fbptat_infer import read_bgr
        if self.outline.get() and r.overlay_rgb is not None:
            arr = r.overlay_rgb
        else:
            arr = read_bgr(self.cur_path)[..., ::-1]
        im = Image.fromarray(np.ascontiguousarray(arr))
        cw, ch = max(self.canvas.winfo_width(), 300), max(self.canvas.winfo_height(), 300)
        s = min(cw / im.width, ch / im.height); im = im.resize((int(im.width * s), int(im.height * s)))
        import base64, io
        buf = io.BytesIO(); im.save(buf, format="PNG")
        self.photo = tk.PhotoImage(data=base64.b64encode(buf.getvalue()))        # Tk 8.6 reads PNG itself: no ImageTk needed
        self.canvas.delete("all"); self.canvas.create_image(cw // 2, ch // 2, image=self.photo)

    def _single_done(self, r):
        self.last = r
        if not r.ok:
            self.result_var.set("Could not classify this image"); self.info_var.set(r.message); self._show_image_safe(); return
        self.result_var.set(f"{r.label}   ({100 * r.probs[r.pred]:.1f}%)")
        self.info_var.set(f"Cells found: {r.n_cells} (used {r.used_cells})\nSubset: {FLAG_TEXT[r.flag]}")
        W, h = 380, 170
        for i, (c, p) in enumerate(zip(self.pred.classes, r.probs)):
            y = 10 + i * 40
            self.bars.create_text(4, y + 12, text=c, anchor="w")
            self.bars.create_rectangle(70, y, 70 + p * 240, y + 24, fill=COLORS[i % 4], outline="")
            self.bars.create_text(70 + p * 240 + 6, y + 12, text=f"{100 * p:.1f}%", anchor="w")
        from leukemia_ml.fbptat_infer import class_from_path
        t = class_from_path(self.cur_path, self.pred.classes)
        if t >= 0:
            self.true_var.set(f"Class from folder / file name: {self.pred.classes[t]} -> " + ("correct" if t == r.pred else "WRONG"))
        self._show_image_safe()

    def _show_image_safe(self):
        try:
            self._show_image()
        except Exception as e:
            self.info_var.set(self.info_var.get() + f"\n(cannot draw image: {e})")

    def save_single(self):
        r = getattr(self, "last", None)
        if r is None or not r.ok:
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=f"{r.image_id}_result.csv")
        if p:
            with open(p, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh); w.writerow(["image", "prediction"] + [f"p_{c}" for c in self.pred.classes] + ["cells_found", "subset"])
                w.writerow([r.image_id, r.label] + [f"{x:.5f}" for x in r.probs] + [r.n_cells, r.flag])

    # ------------------------------------------------------------------ evaluation
    def choose_folder(self):
        d = filedialog.askdirectory(title="Folder of images")
        if not d:
            return
        from leukemia_ml.fbptat_infer import IMAGE_EXT
        self.files = sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in IMAGE_EXT)
        self.folder_var.set(f"{d}   ({len(self.files)} images)")

    def run_eval(self):
        if not self._need_model():
            return
        if not self.files:
            messagebox.showinfo("Evaluate", "Choose a folder with images first.")
            return
        self.cancel.clear(); self.rows = []; self.tree.delete(*self.tree.get_children()); self.metrics_txt.delete("1.0", "end")
        self.prog.configure(maximum=len(self.files), value=0); self.run_btn.state(["disabled"])
        P, files = self.pred, list(self.files)

        def work():
            from leukemia_ml.fbptat_infer import class_from_path
            for i, f in enumerate(files):
                if self.cancel.is_set():
                    break
                r = P.predict_file(f)
                self.q.put(("row", i + 1, len(files), f, class_from_path(f, P.classes), r))
            self.q.put(("done",))
        threading.Thread(target=work, daemon=True).start()

    def _row(self, i, n, f, t, r):
        row = {"image": f.name, "path": str(f), "true": self.pred.classes[t] if t >= 0 else "", "true_idx": t, "ok": r.ok, "message": r.message,
               "pred": r.label, "pred_idx": r.pred, "probs": r.probs, "subset": r.flag, "conf": float(r.probs[r.pred]) if r.ok else float("nan")}
        self.rows.append(row)
        self.tree.insert("", "end", values=(row["image"], row["true"], row["pred"] if r.ok else "FAILED", f"{row['conf']:.3f}" if r.ok else r.message, row["subset"]))
        self.prog.configure(value=i); self.prog_var.set(f"{i}/{n}")

    def _summary(self):
        from leukemia_ml.fbptat_infer import metrics
        C = len(self.pred.classes); t = self.metrics_txt; t.delete("1.0", "end")
        ok = [r for r in self.rows if r["ok"]]
        t.insert("end", f"Images: {len(self.rows)}  classified: {len(ok)}  failed: {len(self.rows) - len(ok)}\n")
        lab = [r for r in ok if r["true_idx"] >= 0]
        if not lab:
            t.insert("end", "No class could be read from the folder or file names, so no metrics can be computed.\n"); return
        t.insert("end", f"Labelled images: {len(lab)}\n")
        groups = [("ALL labelled images", lab)]
        for s, name in (("train", "images that were in TRAINING (optimistic)"), ("val", "validation stretch"), ("test", "held-out TEST images (fair)"), ("unseen", "images not in the dataset (fair)")):
            g = [r for r in lab if r["subset"] == s]
            if g:
                groups.append((name, g))
        for name, g in groups:
            m = metrics([r["true_idx"] for r in g], [r["pred_idx"] for r in g], None, C)
            t.insert("end", f"\n{name}: n={m['n']}  accuracy {m['accuracy']:.3f}  balanced accuracy {m['balanced_accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}\n")
            t.insert("end", "  recall: " + "  ".join(f"{c} {v:.3f}" if v == v else f"{c} -" for c, v in zip(self.pred.classes, m["recall"])) + "\n")
            t.insert("end", "  confusion (rows true, columns predicted)  " + "  ".join(f"{c:>6}" for c in self.pred.classes) + "\n")
            for c, rowv in zip(self.pred.classes, m["confusion"]):
                t.insert("end", f"    {c:>8}            " + "  ".join(f"{v:>6}" for v in rowv) + "\n")
        self.cm_all = metrics([r["true_idx"] for r in lab], [r["pred_idx"] for r in lab], None, C)

    def export_csv(self):
        if not self.rows:
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="fbptat_evaluation.csv")
        if p:
            with open(p, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh); w.writerow(["image", "path", "true", "pred", "confidence", "subset"] + [f"p_{c}" for c in self.pred.classes] + ["message"])
                for r in self.rows:
                    w.writerow([r["image"], r["path"], r["true"], r["pred"], f"{r['conf']:.5f}" if r["ok"] else "", r["subset"]] + ([f"{x:.5f}" for x in r["probs"]] if r["ok"] else [""] * len(self.pred.classes)) + [r["message"]])

    def save_cm(self):
        cm = getattr(self, "cm_all", None)
        if cm is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".png", initialfile="fbptat_confusion.png")
        if not p:
            return
        try:
            import matplotlib; matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            messagebox.showinfo("Confusion matrix", "matplotlib is not installed (pip install matplotlib).")
            return
        c = np.array(cm["confusion"]); r = c / np.maximum(c.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(4.5, 4)); ax.imshow(r, cmap="Blues", vmin=0, vmax=1)
        for i in range(c.shape[0]):
            for j in range(c.shape[1]):
                ax.text(j, i, f"{c[i, j]}\n{100 * r[i, j]:.0f}%", ha="center", va="center", color="white" if r[i, j] > .5 else "black", fontsize=8)
        k = len(self.pred.classes); ax.set(xticks=range(k), yticks=range(k), xticklabels=self.pred.classes, yticklabels=self.pred.classes, xlabel="predicted", ylabel="true")
        fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ queue
    def _poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "single":
                    self._single_done(m[1])
                elif m[0] == "row":
                    self._row(*m[1:])
                elif m[0] == "done":
                    self.run_btn.state(["!disabled"]); self._summary()
        except queue.Empty:
            pass
        self.after(100, self._poll)


def main():
    import sys
    if sys.platform == "win32":                  # sharp text on high-DPI screens
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    import os                                    # leave CPU for other jobs on the same machine (the main model may be running)
    n = int(os.environ.get("FBPTAT_THREADS", max(1, (os.cpu_count() or 2) // 2)))
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    try:
        import cv2, torch
        cv2.setNumThreads(n); torch.set_num_threads(n)
    except Exception:
        pass
    mp = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MODEL
    App(mp).mainloop()


if __name__ == "__main__":
    main()
