"""Builds dist/FBPTAT_Windows.zip: the GUI, the model files, the code they need and Windows scripts (CRLF line endings)."""
import shutil
import zipfile
from pathlib import Path

R = Path(__file__).resolve().parent.parent
W = R / "scripts" / "windows"
OUT = R / "dist" / "FBPTAT_Windows"
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
for f in W.iterdir():
    if f.is_file():
        shutil.copy(f, OUT / f.name)
shutil.copy(R / "fbptat_gui.py", OUT / "fbptat_gui.py")
shutil.copy(R / "FBPTAT_GUI.md", OUT / "FBPTAT_GUI.md")
shutil.copy(R / "results_for_paper/fbptat/cv_summary.md", OUT / "cv_summary.md")
(OUT / "models").mkdir()
for m in ("fbptat_fbptt.pt", "fbptat_fbptt_holdout_fold0.pt"):
    shutil.copy(R / "models" / m, OUT / "models" / m)
for pkg in ("leukemia_pp", "leukemia_ml"):
    shutil.copytree(R / "src" / pkg, OUT / "src" / pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
for f in OUT.rglob("*"):                                   # Windows text files: CRLF
    if f.is_file() and f.suffix in (".bat", ".txt", ".md", ".py"):
        f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
zp = R / "dist" / "FBPTAT_Windows.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            z.write(f, Path("FBPTAT_Windows") / f.relative_to(OUT))
print(zp, round(zp.stat().st_size / 1e6, 2), "MB", sum(1 for _ in OUT.rglob("*") if _.is_file()), "files")
