#!/usr/bin/env python3
"""Build the journal manuscript in the IRO Journals format from thesis/content.json.

Every sentence, number, table and figure comes from the thesis content (which reads result files);
this script only re-orders it into the IRO sections, renumbers citations / figures / tables /
equations / sections, formats references in Chicago style and writes a DOCX on top of the official
IRO template package (header, styles, numbering and page set-up are kept).

  python scripts/make_journal.py TEMPLATE.docx OUT.docx
"""
from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from refs import REFS  # noqa: E402

TEXT_W_CM = 15.92   # A4 21.0 cm minus 2 x 2.54 cm
TEXT_W_TW = 9026

C = json.load(open(ROOT / "thesis" / "content.json", encoding="utf-8"))
BODY = C["body"]
FRONT = C["front"]
REGISTRY = C["registry"]

# ----------------------------------------------------------------------------- 1. parse chapters
chap: dict[str, dict] = {}
cur_ch = cur_sec = cur_sub = None
for b in BODY:
    t = b["t"]
    if t == "chapter":
        cur_ch = chap.setdefault(str(b["n"]), {"title": b["title"], "pre": [], "secs": []})
        cur_sec = cur_sub = None
    elif t == "sec":
        cur_sec = {"num": b["num"], "title": b["title"], "pre": [], "subs": []}
        cur_ch["secs"].append(cur_sec)
        cur_sub = None
    elif t == "sub":
        cur_sub = {"num": b["num"], "title": b["title"], "blocks": []}
        cur_sec["subs"].append(cur_sub)
    elif t in ("h0", "refs"):
        cur_ch = cur_sec = cur_sub = None
    elif cur_ch is not None:
        (cur_sub["blocks"] if cur_sub else cur_sec["pre"] if cur_sec else cur_ch["pre"]).append(b)


def sec(ch: str, num: str) -> dict:
    return next(s for s in chap[ch]["secs"] if s["num"] == num)


# ----------------------------------------------------------------------------- 2. new structure
stream: list[tuple] = []   # ("h", level, title, oldnum, appendix_label) | ("b", block)


def H(level, title, old=None, app=None):
    stream.append(("h", level, title, old, app))


def B(blocks):
    for x in blocks:
        stream.append(("b", x))


def sec_body(s, sub_level=3):
    B(s["pre"])
    for sb in s["subs"]:
        H(sub_level, sb["title"], sb["num"])
        B(sb["blocks"])


ORG = ("The remainder of the paper is organised as follows. Section 2 reviews the literature on leukemia images, on "
       "edge-preserving filtering, on empirical mode decomposition, on deep learning and foundation models and on the "
       "validity of evaluation, and it states the research gap. Section 3 presents the proposed work: the governing "
       "principles and the design of the four blocks of the processing chain. Section 4 reports the dataset, the "
       "baseline and the results, the implementation and the comparison with existing work of every block, and it "
       "compares the first-iteration recurrent network with the main model. Section 5 concludes and outlines future "
       "work. Appendices A to D give the parameters of the standard run, the results of the audit, the images that the "
       "headline model misclassified and the code and commands that reproduce the results.")

# 1 Introduction
H(1, "Introduction")
for s in chap["1"]["secs"][:5]:
    H(2, s["title"], s["num"]); sec_body(s)
H(2, "Organisation of the paper", chap["1"]["secs"][5]["num"])
B([{"t": "p", "text": ORG}])

# 2 Related work
H(1, "Related Work")
for s in chap["2"]["secs"]:
    H(2, s["title"], s["num"]); sec_body(s)
BLOCKS = [("4", "Stabilised Hybrid Diffusion-Steered Edge Detection"),
          ("5", "Adaptive Principal Curvature Structure Detection and Cell Segmentation"),
          ("6", "Bidimensional Ensemble Empirical Mode Decomposition and Pure-IMF Selection"),
          ("7", "Attention-Based Classification and Session-Aware Detection")]
for n, ti in BLOCKS:
    s = sec(n, f"{n}.1")
    H(2, f"{ti}: related work", s["num"]); sec_body(s)

# 3 Proposed work
H(1, "Proposed Work")
s = sec("3", "3.1"); H(2, s["title"], s["num"]); sec_body(s)
s = sec("3", "3.2"); H(2, s["title"], s["num"]); sec_body(s)
for n, ti in BLOCKS:
    s = sec(n, f"{n}.2")
    H(2, f"{ti}: design and operation", s["num"]); sec_body(s)

# 4 Results and discussion
H(1, "Results and Discussion")
s = sec("3", "3.3"); H(2, "Dataset, processing chain and baseline", s["num"]); sec_body(s)
for n, ti in BLOCKS[:3]:
    H(2, f"{ti}: results and evaluation")
    for k in (3, 4, 5, 6):
        s = sec(n, f"{n}.{k}")
        H(3, s["title"], s["num"]); sec_body(s, 4)
H(2, f"{BLOCKS[3][1]}: results and evaluation")
s = sec("7", "7.3"); sec_body(s)
s = sec("7", "7.4"); H(2, s["title"], s["num"]); sec_body(s)
s = sec("7", "7.5"); H(2, s["title"], s["num"]); sec_body(s)
H(2, "Implementation, comparison with existing work and summary of the classification block")
for k in (6, 7, 8):
    s = sec("7", f"7.{k}"); H(3, s["title"], s["num"]); sec_body(s, 4)

# 5 Conclusion
H(1, "Conclusion")
s = sec("8", "8.1"); sec_body(s)
s = sec("8", "8.2"); H(2, s["title"], s["num"]); sec_body(s)

# Appendices (unnumbered top-level headings)
for letter in "ABCD":
    ch = chap[letter]
    H(1, ch["title"], None, f"Appendix {letter}.")
    B(ch["pre"])
    for s in ch["secs"]:
        H(2, s["title"], s["num"]); sec_body(s)

# ----------------------------------------------------------------------------- 3. numbering maps
SECMAP: dict[str, str] = {}
FIGMAP, TABMAP, EQMAP = {}, {}, {}
c1 = c2 = c3 = 0
c4 = 0
for item in stream:
    if item[0] == "h":
        _, lv, ti, old, app = item
        if app:
            continue
        if lv == 1:
            c1 += 1; c2 = c3 = c4 = 0; new = f"{c1}"
        elif lv == 2:
            c2 += 1; c3 = c4 = 0; new = f"{c1}.{c2}"
        elif lv == 3:
            c3 += 1; c4 = 0; new = f"{c1}.{c2}.{c3}"
        else:
            c4 += 1; new = f"{c1}.{c2}.{c3}.{c4}"
        item_new = new
        if old:
            SECMAP[old] = new
    else:
        b = item[1]
        if b["t"] == "fig":
            FIGMAP[b["num"]] = str(len(FIGMAP) + 1)
        elif b["t"] == "table":
            TABMAP[b["num"]] = str(len(TABMAP) + 1)
        elif b["t"] == "eq":
            EQMAP[b["num"]] = str(len(EQMAP) + 1)
# appendix sections keep their own labels (A.1 ...)
for ch in "ABCD":
    for s in chap[ch]["secs"]:
        SECMAP[s["num"]] = s["num"]

CHAPMAP = {
    "Chapters 4 to 7": "Sections 3 and 4", "Chapters 5 to 7": "Sections 3 and 4", "Chapters 4 to 6": "Sections 3 and 4",
    "Chapters 4 and 6": "Sections 3 and 4", "Chapter 1": "Section 1", "Chapter 2": "Section 2",
    "Chapter 3": f"Sections 3 and {SECMAP['3.3']}", "Chapter 4": f"Sections {SECMAP['4.2']} and 4.2",
    "Chapter 8": "Section 5",
}
# chapter -> where the design and the results of the block now are
DES = {n: SECMAP[f"{n}.2"] for n, _ in BLOCKS}
RES = {}
for n, _ in BLOCKS[:3]:
    RES[n] = SECMAP[f"{n}.3"].rsplit(".", 1)[0]
RES["7"] = None
for n, _ in BLOCKS:
    if RES[n] is None:
        pre, last = SECMAP["7.4"].rsplit(".", 1)
        RES[n] = f"{pre}.{int(last) - 1}"
    CHAPMAP[f"Chapter {n}"] = f"Sections {DES[n]} and {RES[n]}"

CITE_MAP: dict[int, int] = {}
UNKNOWN: list[str] = []


def rep_nums(m, mp, kind):
    def one(x):
        if x in mp:
            return mp[x]
        UNKNOWN.append(f"{kind} {x}")
        return x
    s = m.group(0)
    head = re.match(r"^(\w+)\s+", s)
    body = s[head.end():]
    return head.group(0) + re.sub(r"\d+\.\d+", lambda y: one(y.group(0)), body)


NUMLIST = r"\d+\.\d+(?:(?:,\s*|\s+and\s+|\s+to\s+|–|-)\d+\.\d+)*"
SECLIST = r"\d+(?:\.\d+)+(?:(?:,\s*|\s+and\s+|\s+to\s+)\d+(?:\.\d+)+)*"
WORDS = [("this document", "this paper"), ("This document", "This paper"), ("this chapter", "this section"),
         ("This chapter", "This section"), ("following chapters", "following sections"), ("In this chapter", "In this section")]


def T(s: str) -> str:
    """Rewrite cross-references and citations of one string for the journal numbering."""
    if not isinstance(s, str) or not s:
        return s
    s = re.sub(r"\b(Figures?)\s+" + NUMLIST, lambda m: rep_nums(m, FIGMAP, "Figure"), s)
    s = re.sub(r"\b(Tables?)\s+" + NUMLIST, lambda m: rep_nums(m, TABMAP, "Table"), s)
    s = re.sub(r"\b(Equations?)\s+" + NUMLIST, lambda m: rep_nums(m, EQMAP, "Equation"), s)

    def sec_rep(m):
        def one(x):
            if x in SECMAP:
                return SECMAP[x]
            UNKNOWN.append(f"Section {x}")
            return x
        head = re.match(r"^\w+\s+", m.group(0))
        return head.group(0) + re.sub(r"\d+(?:\.\d+)+", lambda y: one(y.group(0)), m.group(0)[head.end():])
    s = re.sub(r"\b(Sections?)\s+" + SECLIST, sec_rep, s)
    for k in sorted(CHAPMAP, key=len, reverse=True):
        s = re.sub(r"\b" + re.escape(k) + r"\b", CHAPMAP[k], s)
    for a, b in WORDS:
        s = s.replace(a, b)

    def cite(m):
        if any(int(x) == 0 or int(x) > len(C["references"]) for x in re.findall(r"\d+", m.group(1))):
            return m.group(0)
        nums = []
        for part in re.split(r"\s*,\s*", m.group(1)):
            r = re.split(r"\s*[–-]\s*", part)
            if len(r) == 2:
                nums += list(range(int(r[0]), int(r[1]) + 1))
            else:
                nums.append(int(r[0]))
        new = []
        for n in nums:
            if n not in CITE_MAP:
                CITE_MAP[n] = len(CITE_MAP) + 1
            new.append(CITE_MAP[n])
        new = sorted(set(new))
        out, i = [], 0
        while i < len(new):
            j = i
            while j + 1 < len(new) and new[j + 1] == new[j] + 1:
                j += 1
            out.append(f"{new[i]}–{new[j]}" if j - i >= 2 else (", ".join(str(x) for x in new[i:j + 1])))
            i = j + 1
        return "[" + ", ".join(out) + "]"
    return re.sub(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]", cite, s)


# ----------------------------------------------------------------------------- 4. references (Chicago)
def chicago(entry: str) -> tuple[str, bool]:
    m = re.match(r"^(?P<au>.+?)\. (?P<yr>(?:19|20)\d\d)\. (?P<ti>.+?)\. (?P<rest>.+)$", entry)
    if not m:
        return entry, False
    names = []
    for a in re.split(r", (?:and )?", m.group("au")):
        a = a.strip()
        mm = re.match(r"^(?P<sn>.+?) (?P<ini>[A-Z]{1,4})$", a)
        if a.startswith("and others") or a == "others":
            names.append("et al."); continue
        if mm:
            names.append((mm.group("sn"), " ".join(ch + "." for ch in mm.group("ini"))))
        else:
            names.append(a)
    fmt = []
    for i, nm in enumerate(names):
        if isinstance(nm, tuple):
            fmt.append(f"{nm[0]}, {nm[1]}" if i == 0 else f"{nm[1]} {nm[0]}")
        else:
            fmt.append(nm)
    if fmt and fmt[-1] == "et al.":
        au = ", ".join(fmt[:-1]) + ", et al."
    elif len(fmt) == 1:
        au = fmt[0]
    elif len(fmt) == 2:
        au = f"{fmt[0]}, and {fmt[1]}"
    else:
        au = ", ".join(fmt[:-1]) + f", and {fmt[-1]}"
    au = au.rstrip(".") + "."
    rest = m.group("rest").rstrip(".")
    yr, ti = m.group("yr"), m.group("ti")
    mv = re.match(r"^(?P<j>.+?) (?P<vol>[A-Z]*-?\d+)(?:\((?P<no>\d+)\))?:(?P<pp>[\w\-]+)$", rest)
    mp = re.match(r"^In: (?P<j>.+?)\. p (?P<pp>[\d\-]+)$", rest)
    if mv:
        pp = mv.group("pp").replace("-", "–")
        v = f"{mv.group('j')} {mv.group('vol')}" + (f", no. {mv.group('no')}" if mv.group("no") else "")
        return f"{au} “{ti}.” {v} ({yr}): {pp}.", True
    if mp:
        return f"{au} “{ti}.” In {mp.group('j')}, {mp.group('pp').replace('-', '–')}. {yr}.", True
    if rest.startswith("In: "):
        return f"{au} “{ti}.” In {rest[4:]}. {yr}.", True
    return f"{au} “{ti}.” {rest}. {yr}.", False


# ----------------------------------------------------------------------------- 5. DOCX helpers
TNR = "Times New Roman"
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^|~[^~]+~)")


def set_run(r, size=12, bold=None, italic=None, sup=False, sub=False, font=TNR):
    r.font.name = font
    rpr = r._r.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), font)
    r.font.size = Pt(size)
    if bold is not None:
        r.font.bold = bold
    if italic is not None:
        r.font.italic = italic
    if sup:
        r.font.superscript = True
    if sub:
        r.font.subscript = True


def add_inline(p, text: str, size=12, bold=False, italic=False):
    for part in INLINE.split(text):
        if not part:
            continue
        b, i, sp, sb = bold, italic, False, False
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, b = part[2:-2], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, i = part[1:-1], True
        elif part.startswith("^") and part.endswith("^") and len(part) > 2:
            part, sp = part[1:-1], True
        elif part.startswith("~") and part.endswith("~") and len(part) > 2:
            part, sb = part[1:-1], True
        set_run(p.add_run(part), size, b, i, sp, sb)


def pfmt(p, before=None, after=None, line=None, jc=None, left=None, hang=None, first=None, keep_next=False):
    pf = p.paragraph_format
    if before is not None: pf.space_before = Pt(before)
    if after is not None: pf.space_after = Pt(after)
    if line is not None: pf.line_spacing = line
    if jc is not None: p.alignment = jc
    if left is not None: pf.left_indent = Cm(left)
    if hang is not None: pf.first_line_indent = Cm(-hang)
    if first is not None: pf.first_line_indent = Cm(first)
    if keep_next: pf.keep_with_next = True
    return p


def no_num(p):
    ppr = p._p.get_or_add_pPr()
    num = parse_xml(f'<w:numPr {nsdecls("w")}><w:ilvl w:val="0"/><w:numId w:val="0"/></w:numPr>')
    ppr.append(num)


# ----------------------------------------------------------------------------- 6. equations -> OMML
def clean_tex(x: str) -> str:
    x = re.sub(r"\\[Bb]ig{1,2}[lr]?\b\s*", "", x)
    x = x.replace("\\operatorname", "\\mathrm").replace("\\!", "")
    x = re.sub(r"\\\\\[\d+pt\]", r"\\\\", x)
    return x


def latex_to_omml(latexes: list[str]) -> list:
    latexes = [clean_tex(x) for x in latexes]
    with tempfile.TemporaryDirectory() as td:
        md = Path(td) / "e.md"
        md.write_text("\n\n".join(f"${x}$" for x in latexes), encoding="utf-8")
        out = Path(td) / "e.docx"
        subprocess.run(["pandoc", str(md), "-o", str(out)], check=True)
        with zipfile.ZipFile(out) as z:
            xml = z.read("word/document.xml")
    from lxml import etree
    root = etree.fromstring(xml)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
          "m": "http://schemas.openxmlformats.org/officeDocument/2006/math"}
    res = []
    for p in root.iterfind(".//w:p", ns):
        ms = p.findall("m:oMath", ns)
        res.append(ms[0] if ms else None)
    return res


# ----------------------------------------------------------------------------- 7. build document
def main(template: str, out: str) -> None:
    d = docx.Document(template)
    body = d.element.body
    sect = body.find(qn("w:sectPr"))
    for el in list(body):
        if el is not sect:
            body.remove(el)
    # page numbers: the template has none; add a small centred number and restart at 1
    sect.find(qn("w:pgNumType")).set(qn("w:start"), "1")
    for ftr in (d.sections[0].footer, d.sections[0].first_page_footer):
        ftr.is_linked_to_previous = False
        p = ftr.paragraphs[0] if ftr.paragraphs else ftr.add_paragraph()
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(); set_run(r, 10)
        for typ, txt in (("begin", None), (None, " PAGE "), ("end", None)):
            if typ:
                e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), typ); r._r.append(e)
            else:
                e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)

    # ---- front matter
    p = d.add_paragraph(); pfmt(p, after=12, line=1.0, jc=WD_ALIGN_PARAGRAPH.CENTER)
    set_run(p.add_run(FRONT["title"]), 24, True)
    p = d.add_paragraph(); pfmt(p, after=6, line=1.0, jc=WD_ALIGN_PARAGRAPH.CENTER)
    for t_, sp in (("[Author Name]", False), ("1", True), (", [Co-author / Guide Name]", False), ("2", True)):
        set_run(p.add_run(t_), 16, True, sup=sp)
    for n_ in (1, 2):
        p = d.add_paragraph(); pfmt(p, after=0, line=1.0, jc=WD_ALIGN_PARAGRAPH.JUSTIFY)
        set_run(p.add_run(str(n_)), 11, sup=True)
        set_run(p.add_run("[Department], [Institution], [City], [Country]"), 11)
    p = d.add_paragraph(); pfmt(p, before=6, after=0, line=1.0, jc=WD_ALIGN_PARAGRAPH.JUSTIFY)
    set_run(p.add_run("E-mail:"), 9, True)
    set_run(p.add_run(" [author e-mail], [co-author e-mail]"), 9)
    p = d.add_paragraph(); pfmt(p, before=20, line=1.0, jc=WD_ALIGN_PARAGRAPH.JUSTIFY, keep_next=True)
    set_run(p.add_run("Abstract"), 12, True)
    ab = FRONT["abstract"]
    for t_ in (ab if isinstance(ab, list) else [ab]):
        p = d.add_paragraph(); pfmt(p, after=0, line=1.0, jc=WD_ALIGN_PARAGRAPH.JUSTIFY)
        add_inline(p, T(t_))
    p = d.add_paragraph(); pfmt(p, before=5, line=1.0, jc=WD_ALIGN_PARAGRAPH.JUSTIFY)
    set_run(p.add_run("Keywords: "), 12, True)
    set_run(p.add_run(FRONT["keywords"]), 12)

    # ---- equations (batch conversion)
    eqs = [x[1] for x in stream if x[0] == "b" and x[1]["t"] == "eq"]
    omml = latex_to_omml([e["latex"] for e in eqs])
    omml_by_num = {e["num"]: o for e, o in zip(eqs, omml)}
    bad_eq = [e["num"] for e in eqs if omml_by_num[e["num"]] is None]

    stats = {"fig": 0, "table": 0, "eq": 0, "p": 0}
    cnt = [0, 0, 0]
    for item in stream:
        if item[0] == "h":
            _, lv, ti, old, app = item
            if lv == 1:
                p = d.add_paragraph(style="IRO Heading")
                if app:
                    no_num(p)
                    pfmt(p, left=0, hang=0)
                    set_run(p.add_run(f"{app} {T(ti)}"), 12, True)
                else:
                    set_run(p.add_run(T(ti)), 12, True)
                p.paragraph_format.keep_with_next = True
            else:
                label = SECMAP.get(old) if old else None
                if label is None:   # headings without an old number: derive from counters
                    pass
                p = d.add_paragraph(style="List Paragraph"); no_num(p)
                if lv == 2:
                    cnt[0] += 0
                text = T(ti)
                p._h = (lv, text, old)
                # number is assigned below by counters (recomputed here to stay in step with SECMAP)
                p.paragraph_format.keep_with_next = True
            continue
        b = item[1]
        t = b["t"]
        if t == "p":
            p = d.add_paragraph(style="IRO Parag")
            if b.get("noindent"):
                p.paragraph_format.first_line_indent = Cm(0)
            txt = b["text"]
            if txt.rstrip(".") == FRONT["title"].rstrip("."):
                txt = "The problem addressed in this work is stated by its title: " + txt
            add_inline(p, T(txt))
        elif t == "list":
            for i, it in enumerate(b["items"], 1):
                if "build_thesis" in it or "paginate.py" in it:
                    continue
                p = d.add_paragraph(style="IRO Parag")
                pfmt(p, left=1.0, hang=0.6, after=2)
                set_run(p.add_run((f"{i}." if b.get("ordered") else "•") + "\t"), 12)
                p.paragraph_format.tab_stops.add_tab_stop(Cm(1.0))
                add_inline(p, T(it))
        elif t == "eq":
            stats["eq"] += 1
            n = EQMAP[b["num"]]
            p = d.add_paragraph(style="IRO Parag")
            pfmt(p, before=12, after=6, line=1.0, jc=WD_ALIGN_PARAGRAPH.LEFT, first=0)
            ts = p.paragraph_format.tab_stops
            from docx.enum.text import WD_TAB_ALIGNMENT
            ts.add_tab_stop(Cm(TEXT_W_CM / 2), WD_TAB_ALIGNMENT.CENTER)
            ts.add_tab_stop(Cm(TEXT_W_CM), WD_TAB_ALIGNMENT.RIGHT)
            r = p.add_run("\t"); set_run(r, 12)
            o = omml_by_num[b["num"]]
            if EQ_IMAGES:
                from PIL import Image
                img = ROOT / "thesis" / "eq" / f"{b['key']}.png"
                with Image.open(img) as im_:
                    wcm = im_.size[0] / 288.0 * 2.54
                p.add_run().add_picture(str(img), width=Cm(min(wcm, TEXT_W_CM - 3.0)))
            elif o is not None:
                p._p.append(copy.deepcopy(o))
            else:
                set_run(p.add_run(b["latex"]), 11, italic=True, font="Cambria Math")
            r = p.add_run(f"\t({n})"); set_run(r, 12)
        elif t == "fig":
            stats["fig"] += 1
            n = FIGMAP[b["num"]]
            p = d.add_paragraph(); pfmt(p, before=20, after=5, line=1.0, jc=WD_ALIGN_PARAGRAPH.CENTER, keep_next=True)
            w = min(float(b.get("width_cm") or 14), TEXT_W_CM)
            p.add_run().add_picture(str(ROOT / b["path"]), width=Cm(w))
            p = d.add_paragraph(); pfmt(p, before=5, after=20, line=1.0, jc=WD_ALIGN_PARAGRAPH.CENTER)
            set_run(p.add_run(f"Figure {n}."), 12, True)
            set_run(p.add_run(" "), 12)
            add_inline(p, T(b["caption"]))
        elif t == "table":
            stats["table"] += 1
            n = TABMAP[b["num"]]
            p = d.add_paragraph(); pfmt(p, before=20, after=5, line=1.0, jc=WD_ALIGN_PARAGRAPH.CENTER, keep_next=True)
            set_run(p.add_run(f"Table {n}."), 12, True)
            set_run(p.add_run(" "), 12)
            add_inline(p, T(b["caption"]))
            add_table(d, b)
            if b.get("foot"):
                p = d.add_paragraph(); pfmt(p, before=3, after=6, line=1.0, jc=WD_ALIGN_PARAGRAPH.JUSTIFY)
                add_inline(p, T(b["foot"]), 10)
        stats["p"] += 1

    # ---- heading numbers (second pass over the created headings, in order)
    c1 = c2 = c3 = c4 = 0
    for p in d.paragraphs:
        h = getattr(p, "_h", None)
        # python-docx recreates paragraph objects, so numbering is applied in apply_numbers() below
    apply_numbers(d)

    # ---- references
    refs_src = {r["key"]: r for r in C["references"]}
    inv = {v: k for k, v in CITE_MAP.items()}     # new -> old
    old_to_key = {r["n"]: r["key"] for r in C["references"]}
    p = d.add_paragraph(); pfmt(p, before=20, line=1.0, jc=WD_ALIGN_PARAGRAPH.JUSTIFY, keep_next=True)
    set_run(p.add_run("References"), 12, True)
    fallback = []
    for newn in sorted(inv):
        key = old_to_key[inv[newn]]
        txt, ok = chicago(REFS[key][1])
        if not ok:
            fallback.append(key)
        p = d.add_paragraph(); pfmt(p, after=4, line=1.0, jc=WD_ALIGN_PARAGRAPH.JUSTIFY, left=1.0, hang=1.0)
        set_run(p.add_run(f"[{newn}]\t"), 12)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(1.0))
        set_run(p.add_run(txt), 12)

    # ---- biographies
    p = d.add_paragraph(); pfmt(p, before=20, line=1.0, jc=WD_ALIGN_PARAGRAPH.JUSTIFY, keep_next=True)
    set_run(p.add_run("Author's biography"), 12, True)
    for nm in ("[Author Name]", "[Co-author / Guide Name]"):
        p = d.add_paragraph(); pfmt(p, after=6, line=1.0, jc=WD_ALIGN_PARAGRAPH.JUSTIFY)
        set_run(p.add_run(nm), 12, True)
        set_run(p.add_run(" [Short biography of at most 200 words with qualification, position, research interests "
                          "and publications; insert the author's photograph.]"), 12)

    d.core_properties.title = FRONT["title"]
    d.core_properties.author = ""
    d.save(out)
    rep = {"figures": stats["fig"], "tables": stats["table"], "equations": stats["eq"],
           "citations": len(CITE_MAP), "unknown_refs": sorted(set(UNKNOWN)),
           "equations_not_converted": bad_eq, "chicago_fallback": fallback}
    print(json.dumps(rep, indent=1))


def add_table(d, b):
    header, rows = b["header"], b["rows"]
    nc = len(header)
    widths = [float(x) for x in (b.get("widths") or [TEXT_W_CM / nc] * nc)]
    sc = min(1.0, TEXT_W_CM / sum(widths))
    widths = [w * sc for w in widths]
    size = 12 if nc <= 3 else 11 if nc == 4 else 10 if nc == 5 else 9
    # make sure the longest word of every column fits (no mid-word breaks), taking the width from wider columns
    def longest(ci):
        cells = [header[ci]] + [r[ci] for r in rows if ci < len(r)]
        return max((len(w_) for c_ in cells for w_ in re.sub(r"[*^~]", "", str(c_)).split()), default=1)
    need = [longest(ci) * size * 0.0215 + 0.35 for ci in range(nc)]
    for _ in range(6):
        deficit = sum(max(0, need[i] - widths[i]) for i in range(nc))
        if deficit < 0.01:
            break
        spare = [max(0, widths[i] - need[i]) for i in range(nc)]
        tot = sum(spare) or 1
        widths = [max(need[i], widths[i]) if widths[i] < need[i] else widths[i] - deficit * spare[i] / tot for i in range(nc)]
    aligns = b.get("align") or ["center"] * nc
    tbl = d.add_table(rows=1 + len(rows), cols=nc)
    t = tbl._tbl
    old = t.tblPr
    new = parse_xml(
        f'<w:tblPr {nsdecls("w")}><w:tblW w:w="{int(sum(widths) / 2.54 * 1440)}" w:type="dxa"/><w:jc w:val="center"/>'
        '<w:tblBorders>' + "".join(f'<w:{s} w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
                                   for s in ("top", "left", "bottom", "right", "insideH", "insideV")) +
        '</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblLook w:val="0600" w:firstRow="0" w:lastRow="0" '
        'w:firstColumn="0" w:lastColumn="0" w:noHBand="1" w:noVBand="1"/></w:tblPr>')
    t.replace(old, new)
    grid = t.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w / 2.54 * 1440)))
    jcmap = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER, "right": WD_ALIGN_PARAGRAPH.RIGHT}
    for ri, row in enumerate([header] + rows):
        tr = tbl.rows[ri]._tr
        trpr = tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if ri == 0:
            trpr.append(OxmlElement("w:tblHeader"))
        for ci in range(nc):
            cell = tbl.cell(ri, ci)
            tcpr = cell._tc.get_or_add_tcPr()
            for e in list(tcpr):
                tcpr.remove(e)
            tcpr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(widths[ci] / 2.54 * 1440)}" w:type="dxa"/>'))
            tcpr.append(parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="60" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
                                  '<w:bottom w:w="60" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tcMar>'))
            tcpr.append(parse_xml(f'<w:vAlign {nsdecls("w")} w:val="center"/>'))
            p = cell.paragraphs[0]
            pfmt(p, before=3, after=3, line=1.0, jc=jcmap[aligns[ci]] if ri else WD_ALIGN_PARAGRAPH.CENTER)
            val = row[ci] if ci < len(row) else ""
            add_inline(p, T(str(val)), size, bold=(ri == 0))


def apply_numbers(d):
    """Number the headings that were created as placeholders (List Paragraph / IRO Heading)."""
    heads = [x for x in stream if x[0] == "h"]
    paras = [p for p in d.paragraphs if p.style.name in ("IRO Heading", "List Paragraph") and
             (p.style.name == "IRO Heading" or not p.text)]
    # IRO Heading paragraphs are already complete; empty List Paragraph ones are sub-headings in order.
    subs = [h for h in heads if h[1] >= 2]
    empties = [p for p in paras if p.style.name == "List Paragraph"]
    assert len(subs) == len(empties), (len(subs), len(empties))
    c1 = c2 = c3 = c4 = 0
    it = iter(empties)
    for _, lv, ti, old, app in heads:
        if lv == 1:
            if not app:
                c1 += 1
            c2 = c3 = c4 = 0
            continue
        p = next(it)
        if app:
            pass
        if lv == 2:
            c2 += 1; c3 = c4 = 0
            num = old if (old and old[0] in "ABCD") else f"{c1}.{c2}"
        elif lv == 3:
            c3 += 1; c4 = 0; num = f"{c1}.{c2}.{c3}"
        else:
            c4 += 1; num = f"{c1}.{c2}.{c3}.{c4}"
        text = T(ti)
        left = {2: 1.0, 3: 1.4, 4: 1.9}[lv]
        pfmt(p, before=10, after=0, line=1.0, jc=WD_ALIGN_PARAGRAPH.JUSTIFY, left=left, hang=left)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(left))
        it_ = lv >= 3
        set_run(p.add_run(f"{num}\t"), 12, True, it_ and lv == 4)
        set_run(p.add_run(text), 12, True, lv >= 3)


EQ_IMAGES = False

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    EQ_IMAGES = "--eq-images" in sys.argv
    main(args[0], args[1])
