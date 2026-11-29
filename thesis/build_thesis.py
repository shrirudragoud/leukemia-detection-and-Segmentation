"""Build thesis/content.json (-> Word via render_thesis.js).  Every number is read from tracked result files.
Usage: python thesis/build_thesis.py [--no-eq]   then   python thesis/paginate.py"""
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
import core  # noqa: E402
import data  # noqa: E402

for mod in sorted((D / "chapters").glob("*.py")):
    spec = importlib.util.spec_from_file_location("chapters_" + mod.stem, mod)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

core.CTX = "Front matter"
import front  # noqa: E402

doc = core.assemble(front.FRONT, front.TAIL, front.ABBR, front.META)
for r in doc["references"]:
    r["text"] = core.ieee(r["text"])

# ---- equation images (only new or changed equations are re-rendered)
(D / "eq").mkdir(exist_ok=True)
cache_f = D / "eq" / "hashes.json"
cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
todo = []
for b in doc["body"]:
    if b["t"] == "eq":
        h = hashlib.sha256(b["latex"].encode()).hexdigest()[:12]
        if cache.get(b["key"]) != h or not (D / "eq" / f"{b['key']}.png").exists():
            todo.append({"key": b["key"], "latex": b["latex"]}); cache[b["key"]] = h
if todo and "--no-eq" not in sys.argv:
    (D / "eq_list.json").write_text(json.dumps(todo))
    subprocess.run(["node", str(D / "make_eq_images.js")], cwd=D, check=True)
    subprocess.run([sys.executable, str(D / "crop_eq.py")], check=True)
    cache_f.write_text(json.dumps(cache))
    print("equation images rendered:", len(todo))

(D / "content.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")

# ---- checks and index files
findings = core.run_checks(doc, front.ABBR)
sizes = json.loads((D / "eq" / "sizes.json").read_text()) if (D / "eq" / "sizes.json").exists() else {}
for k, (w, h) in sizes.items():
    if w / 3 > 465:
        findings.append(f"EQUATION too wide ({w // 3}px > 465px, will be shrunk): {k}")

idx = ["# Figure and table index\n", "| Number | Caption | Source files |", "|---|---|---|"]
for b in doc["body"]:
    if b["t"] == "fig":
        idx.append(f"| Figure {b['num']} | {b['caption'].replace('|', '/')[:140]} | {', '.join(b['src']) or '-'} |")
    elif b["t"] == "table":
        idx.append(f"| Table {b['num']} | {b['caption'].replace('|', '/')[:140]} | {', '.join(b['src']) or '-'} |")
    elif b["t"] == "eq":
        idx.append(f"| Equation {b['num']} | {b['key']} | derived in the text |")
(D / "FIGURE_TABLE_INDEX.md").write_text("\n".join(idx) + "\n", encoding="utf-8")

by_file: dict[str, dict[str, set]] = {}
for ctx, fn, path in data.USED:
    by_file.setdefault(fn, {}).setdefault(ctx, set()).add(path)
tr = ["# Result files read by the text\n", "| Result file | Chapters that read it | Values read |", "|---|---|---|"]
for fn in sorted(by_file):
    chs = sorted(by_file[fn])
    tr.append(f"| {fn} | {', '.join(chs)} | {sum(len(v) for v in by_file[fn].values())} |")
(D / "RESULTS_TRACE.md").write_text("\n".join(tr) + "\n", encoding="utf-8")

print(f"blocks {len(doc['body'])}, references {len(doc['references'])}, figures {sum(b['t'] == 'fig' for b in doc['body'])}, "
      f"tables {sum(b['t'] == 'table' for b in doc['body'])}, equations {sum(b['t'] == 'eq' for b in doc['body'])}")
print("CHECK FINDINGS:" if findings else "no findings")
for f in findings:
    print("  -", f)
