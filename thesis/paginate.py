"""Two-pass pagination: render the docx, convert to PDF with LibreOffice, measure the printed page number of every
chapter / section / figure / table, write pages.json, and repeat until the numbers (which are printed in the
Contents, List of Figures and List of Tables) no longer change.   Usage: python thesis/paginate.py"""
import json
import re
import subprocess
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
WORK = D / "_work"
WORK.mkdir(exist_ok=True)
norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[*^~]", "", t)).strip()  # noqa: E731


def render_pdf() -> Path:
    subprocess.run(["node", str(D / "render_thesis.js")], cwd=D, check=True, capture_output=True)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(WORK), str(D / "Thesis.docx")], check=True, capture_output=True)
    return WORK / "Thesis.pdf"


def page_lines(pdf: Path) -> list[list[str]]:
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout).group(1))
    return [[norm(x) for x in subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), "-layout", str(pdf), "-"], capture_output=True, text=True).stdout.split("\n") if norm(x)]
            for i in range(1, n + 1)]


def measure(pages: list[list[str]], doc: dict) -> dict:
    first = min(b["n"] for b in doc["body"] if b["t"] == "chapter" and not b.get("appendix"))
    start = next(i for i, L in enumerate(pages) if any(x == f"Chapter {first}" for x in L))   # first body page (printed page 1)
    out: dict[str, str] = {}

    def find(pred):
        for i in range(start, len(pages)):
            if any(pred(x) for x in pages[i]):
                return str(i - start + 1)
        return None

    for b in doc["body"]:
        t = b["t"]
        if t == "chapter":
            out[f"ch:{b['n']}"] = find(lambda x, lab=b["label"]: x == lab)
        elif t == "h0":
            out[f"h0:{b['title']}"] = find(lambda x, ti=norm(b["title"]): x == ti)
        elif t in ("sec", "sub") and b.get("num"):
            pre = norm(f"{b['num']} {b['title']}")[:28]
            out[f"{t}:{b['num']}"] = find(lambda x, pre=pre: x.startswith(pre))
        elif t == "fig":
            pre = norm(f"Figure {b['num']} {b['caption']}")[:26]
            out[f"fig:{b['num']}"] = find(lambda x, pre=pre: x.startswith(pre))
        elif t == "table":
            pre = norm(f"Table {b['num']}: {b['caption']}")[:26]
            out[f"tab:{b['num']}"] = find(lambda x, pre=pre: x.startswith(pre))
    return out


def main():
    doc = json.loads((D / "content.json").read_text(encoding="utf-8"))
    pj = D / "pages.json"
    prev = None
    for it in range(4):
        pdf = render_pdf()
        pages = page_lines(pdf)
        cur = measure(pages, doc)
        missing = [k for k, v in cur.items() if v is None]
        cur = {k: v for k, v in cur.items() if v}
        pj.write_text(json.dumps(cur, indent=0), encoding="utf-8")
        print(f"pass {it + 1}: {len(pages)} PDF pages, {len(cur)} entries located, missing {missing[:8]}")
        if cur == prev:
            print("page numbers stable")
            break
        prev = cur
    else:
        print("WARNING: page numbers did not stabilise")
    return 0


if __name__ == "__main__":
    sys.exit(main())
