"""Content model, numbering, cross-reference and citation resolution, and pre-submission checks.

Chapters are written as functions that call the builder `d` (d.sec, d.p, d.eq, d.fig, d.tab, ...). `assemble()`
orders the chapters, numbers sections / figures / tables / equations per chapter, resolves {F:key} {T:key} {E:key}
and [@ref] tokens (numbered in order of first appearance), and returns a JSON-serialisable document.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from refs import REFS  # noqa: E402  (62 programmatically verified references)

CITATION_NEEDED = "[CITATION NEEDED]"
CTX = ""                       # current chapter, read by data.py to trace which result files feed which chapter


class Builder:
    def __init__(self, n: int, title: str):
        self.n, self.title, self.blocks = n, title, []

    # ------------------------------------------------------------- structure
    def sec(self, title): self.blocks.append({"t": "sec", "title": title})
    def sub(self, title): self.blocks.append({"t": "sub", "title": title})
    def p(self, text, noindent=False): self.blocks.append({"t": "p", "text": text, "noindent": noindent})
    def lst(self, items, ordered=False): self.blocks.append({"t": "list", "items": items, "ordered": ordered})

    def eq(self, key, latex, where=None):
        self.blocks.append({"t": "eq", "key": key, "latex": latex})

    def fig(self, key, path, caption, width_cm=13.0, src=None):
        self.blocks.append({"t": "fig", "key": key, "path": str(path), "caption": caption, "width_cm": width_cm, "src": src or []})

    def tab(self, key, caption, header, rows, widths=None, align=None, foot=None, src=None):
        self.blocks.append({"t": "table", "key": key, "caption": caption, "header": header, "rows": rows,
                            "widths": widths, "align": align, "foot": foot, "src": src or []})


CHAPTERS: dict[int, Builder] = {}
APPENDICES: dict[str, Builder] = {}


def chapter(n: int, title: str):
    def deco(fn):
        global CTX
        CTX = f"Chapter {n}"
        b = Builder(n, title)
        fn(b)
        CHAPTERS[n] = b
        return fn
    return deco


def appendix(letter: str, title: str):
    def deco(fn):
        global CTX
        CTX = f"Appendix {letter}"
        b = Builder(letter, title)
        fn(b)
        APPENDICES[letter] = b
        return fn
    return deco


# ------------------------------------------------------------------ assembly
_TOKEN_F = re.compile(r"\{([FTE]):(\w+)\}")
_CITE = re.compile(r"\[@([\w@,;\s]+)\]")


def _fmt_nums(nums: list[int]) -> str:
    nums = sorted(set(nums))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            out.append(f"{nums[i]}-{nums[j]}")
        else:
            out.extend(str(x) for x in nums[i:j + 1])
        i = j + 1
    return "[" + ", ".join(out) + "]"


def _text_fields(b: dict):
    """(container, key) pairs of every text field of a block, in reading order."""
    t = b["t"]
    if t in ("sec", "sub", "chapter", "h0"):
        yield b, "title"
    elif t == "p":
        yield b, "text"
    elif t == "list":
        for i in range(len(b["items"])):
            yield b["items"], i
    elif t == "fig":
        yield b, "caption"
    elif t == "table":
        yield b, "caption"
        for i in range(len(b["header"])):
            yield b["header"], i
        for r in b["rows"]:
            for i in range(len(r)):
                yield r, i
        if b.get("foot"):
            yield b, "foot"


def assemble(front: dict, tail: list[dict], abbreviations: list[tuple[str, str]], meta: dict) -> dict:
    body: list[dict] = []
    for n in sorted(CHAPTERS):
        ch = CHAPTERS[n]
        body.append({"t": "chapter", "n": n, "title": ch.title})
        body.extend(ch.blocks)
    body.extend([{"t": "h0", "title": "References"}, {"t": "refs"}])
    for L in sorted(APPENDICES):
        body.append({"t": "chapter", "n": L, "title": APPENDICES[L].title, "appendix": True})
        body.extend(APPENDICES[L].blocks)
    body_all = body + tail

    # ---- numbering
    reg = {"F": {}, "T": {}, "E": {}}
    cur, s, sb, nf, nt, ne = 0, 0, 0, 0, 0, 0
    for b in body_all:
        t = b["t"]
        if t == "chapter":
            cur, s, sb, nf, nt, ne = b["n"], 0, 0, 0, 0, 0
            b["label"] = f"Appendix {cur}" if b.get("appendix") else f"Chapter {cur}"
        elif t == "sec":
            s += 1; sb = 0
            b["num"] = f"{cur}.{s}" if cur else None
        elif t == "sub":
            sb += 1
            b["num"] = f"{cur}.{s}.{sb}" if cur else None
        elif t == "fig":
            nf += 1; b["num"] = f"{cur}.{nf}"; reg["F"][b["key"]] = b["num"]
        elif t == "table":
            nt += 1; b["num"] = f"{cur}.{nt}"; reg["T"][b["key"]] = b["num"]
        elif t == "eq":
            ne += 1; b["num"] = f"{cur}.{ne}"; reg["E"][b["key"]] = b["num"]

    # ---- cross references and citations (citation numbers follow first appearance in document order)
    cite_no: dict[str, int] = {}
    unresolved: list[str] = []

    def sub_refs(txt: str) -> str:
        def f(m):
            kind, key = m.group(1), m.group(2)
            if key not in reg[kind]:
                unresolved.append(f"{kind}:{key}")
                return "??"
            return reg[kind][key]
        return _TOKEN_F.sub(f, txt)

    def sub_cites(txt: str) -> str:
        def f(m):
            nums = []
            for k in [x.strip().lstrip("@") for x in re.split(r"[;,]", m.group(1)) if x.strip()]:
                if k not in REFS:
                    unresolved.append(f"ref:{k}")
                    continue
                if k not in cite_no:
                    cite_no[k] = len(cite_no) + 1
                nums.append(cite_no[k])
            return _fmt_nums(nums)
        return _CITE.sub(f, txt)

    star = re.compile(r"(?<![*\w])([Lab])\*(?![*\w])")        # CIE Lab channel names: L*, a*, b* -> superscript star

    def walk(blocks):
        for b in blocks:
            for cont, key in _text_fields(b):
                if isinstance(cont[key], str):
                    cont[key] = star.sub(r"\1^*^", sub_cites(sub_refs(cont[key])))

    walk(front.get("abstract_blocks", []))
    walk(body_all)
    refs_sorted = sorted(cite_no.items(), key=lambda kv: kv[1])
    doc = {"meta": meta, "front": front, "body": body_all, "abbreviations": abbreviations,
           "references": [{"n": n, "key": k, "text": REFS[k][1]} for k, n in refs_sorted], "registry": reg,
           "unresolved": unresolved}
    return doc


# ------------------------------------------------------------------ reference formatting (IEEE-like)
def ieee(entry: str) -> str:
    """Convert 'Surname AB, Surname C. YEAR. Title. Venue vol(no):pp.' to IEEE-style text; fall back to the source text."""
    m = re.match(r"^(?P<au>.+?)\. (?P<yr>(?:19|20)\d\d)\. (?P<ti>.+?)\. (?P<rest>.+)$", entry)
    if not m:
        return entry
    authors = []
    for a in re.split(r", (?:and )?", m.group("au")):
        a = a.strip()
        mm = re.match(r"^(?P<sn>.+?) (?P<ini>[A-Z]{1,4})$", a)
        if a in ("and others",) or a.startswith("and "):
            authors.append(a if a.startswith("and ") else "et al."); continue
        if mm and mm.group("ini").isupper():
            authors.append(" ".join(c + "." for c in mm.group("ini")) + " " + mm.group("sn"))
        else:
            authors.append(a)
    au = ", ".join(authors)
    rest = m.group("rest").rstrip(".")
    mv = re.match(r"^(?P<j>.+?) (?P<vol>[A-Z]*-?\d+)(?:\((?P<no>\d+)\))?:(?P<pp>[\w\-]+)$", rest)
    mp = re.match(r"^In: (?P<j>.+?)\. p (?P<pp>[\d\-]+)$", rest)
    if mv:
        venue = f"{mv.group('j')}, vol. {mv.group('vol')}" + (f", no. {mv.group('no')}" if mv.group("no") else "") + f", pp. {mv.group('pp')}"
    elif mp:
        venue = f"in {mp.group('j')}, pp. {mp.group('pp')}"
    elif rest.startswith("In: "):
        venue = "in " + rest[4:]
    else:
        venue = rest
    venue = re.sub(r"\bp (\d+-\d+)", r"pp. \1", venue)
    return f"{au}, “{m.group('ti')},” {venue}, {m.group('yr')}."


# ------------------------------------------------------------------ pre-submission checks
def _plain(s: str) -> str:
    return re.sub(r"[*^~]", "", s)


def run_checks(doc: dict, abbr_pairs: list[tuple[str, str]]) -> list[str]:
    """Programmatic version of the template's pre-submission checklist. Returns a list of findings."""
    out: list[str] = []
    seq: list[tuple[str, str]] = []              # (kind, text) in reading order, front matter first
    for b in doc["front"].get("abstract_blocks", []):
        for cont, key in _text_fields(b):
            if isinstance(cont[key], str):
                seq.append(("front", cont[key]))
    body = doc["body"]
    first_ref: dict[str, int] = {}
    pos_def: dict[str, int] = {}
    # (1) figures / tables / equations are cited in the text before they appear
    for i, b in enumerate(body):
        if b["t"] in ("fig", "table", "eq"):
            pos_def[f"{ {'fig': 'F', 'table': 'T', 'eq': 'E'}[b['t']] }:{b['key']}"] = i
    reg = doc["registry"]
    inv = {(k, v): key for k in reg for key, v in reg[k].items()}
    for i, b in enumerate(body):
        for cont, key in _text_fields(b):
            if b["t"] in ("fig", "table") and key == "caption":
                continue
            txt = cont[key]
            if not isinstance(txt, str):
                continue
            seq.append((b["t"], txt))
    # find first textual mention of each numbered item (as 'Figure 4.2', 'Table 4.2', 'Equation 4.2')
    word = {"F": "Figure", "T": "Table", "E": "Equation"}
    texts = []
    for i, b in enumerate(body):
        parts = []
        for cont, key in _text_fields(b):
            if b["t"] in ("fig", "table") and key == "caption":
                continue
            if isinstance(cont[key], str):
                parts.append(cont[key])
        texts.append(" ".join(parts))
    for k, d in reg.items():
        for key, num in d.items():
            pos = pos_def[f"{k}:{key}"]
            pat = re.compile(rf"\b(?:{word[k]}s?|Fig\.)\s+(?:[\d.]+(?:,|\s+and)\s+)*{re.escape(num)}\b")
            hit = next((i for i, t in enumerate(texts) if pat.search(t)), None)
            if hit is None:
                out.append(f"UNCITED {word[k]} {num} ({key})")
            elif hit > pos:
                out.append(f"CITED AFTER APPEARING {word[k]} {num} ({key}): first cited in block {hit}, appears at {pos}")
    # (2) abbreviations: first use is a definition, and every defined abbreviation is listed
    full_text = " ".join(t for _, t in seq)
    for ab, full in abbr_pairs:
        m = re.search(rf"(?<![A-Za-z]){re.escape(ab)}(?![A-Za-z])", full_text)
        if not m:
            out.append(f"ABBREVIATION never used: {ab}")
            continue
        i = m.start()
        if not re.search(rf"{re.escape(full)} \({re.escape(ab)}\)\s*$", full_text[max(0, i - len(full) - 4):i + len(ab) + 1], re.I):
            out.append(f"ABBREVIATION not defined at first use: {ab} ({full}) near: ...{full_text[max(0, i - 50):i + 20]}...")
    known = {a for a, _ in abbr_pairs}
    for m in re.finditer(r"(?<![A-Za-z0-9])([A-Z]{2,6}s?)(?![A-Za-z0-9])", full_text):
        tok = m.group(1).rstrip("s") if m.group(1).endswith("s") and m.group(1)[:-1] in known else m.group(1)
        if tok not in known and tok not in IGNORE_CAPS:
            out.append(f"UPPERCASE token not in abbreviation list: {tok}")
    # (3) references both ways, and no unparsed tokens left in the text
    leftovers = [t for t in re.findall(r"\[@[^\]]*\]|\{[FTE]:\w+\}|\?\?", full_text)]
    if leftovers:
        out.append(f"UNPARSED tokens left in text: {sorted(set(leftovers))[:6]}")
    cited = {r["key"] for r in doc["references"]}
    if doc["unresolved"]:
        out.append(f"UNRESOLVED tokens: {sorted(set(doc['unresolved']))}")
    # (4) repeated sentences, long paragraphs
    seen: dict[str, int] = {}
    for i, b in enumerate(body):
        if b["t"] != "p":
            continue
        words = len(_plain(b["text"]).split())
        if words > 230:
            out.append(f"LONG paragraph ({words} words): {b['text'][:60]}...")
        sents = [re.sub(r"\W+", " ", s.lower()).strip() for s in re.split(r"(?<=[.!?])\s+", _plain(b["text"])) if len(s.split()) >= 7]
        if len(sents) != len(set(sents)):
            out.append(f"REPEATED sentence inside paragraph: {b['text'][:60]}...")
        for s in sents:
            if s in seen and seen[s] != i:
                out.append(f"REPEATED sentence across paragraphs: {s[:70]}...")
            seen[s] = i
    return list(dict.fromkeys(out))


IGNORE_CAPS = {"RGB", "CPU", "GPU", "PDF", "SD", "CI", "TP", "FN", "TN", "FP", "PSNR", "SNR", "IMF", "II", "III", "IV", "VI", "HDS", "APC", "BEEMD", "ECE", "MIL",
               "AUROC", "LAB", "CIE", "LOG", "GLCM", "SHA", "ALL", "WBC", "RBC", "PBS", "MSE", "SGD", "ROC", "PR", "CITATION", "NEEDED", "SNE", "IDB", "NMC", "ISBI", "COVID", "VERY", "STRONG", "TO", "BE", "BY", "THE", "AUTHOR", "NAME", "CITY", "DATE", "DD", "MM", "YYYY", "DEGREE", "GUIDE", "MONTH", "YEAR", "INSTITUTION", "DEPARTMENT", "FUNDERS", "COLLEAGUES", "AND", "FAMILY", "SUPERVISOR", "COMPLETED"}
