#!/usr/bin/env python3
"""LaTeX version of the journal manuscript (IRO LaTeX template layout), same content/order as make_journal.py.

  python scripts/make_journal_tex.py OUT_DIR
Writes OUT_DIR/Journal_Paper_IRO.tex and OUT_DIR/figs/*.  Compile with pdflatex (twice)."""
import re
import shutil
import sys
from pathlib import Path

sys.argv, _argv = sys.argv[:1], sys.argv[1:]
import make_journal as mj  # noqa: E402  (same directory; builds stream and numbering maps)

UNI = {"′": r"$'$", "″": r"$''$", "×": r"$\times$", "≥": r"$\geq$", "≤": r"$\leq$", "µ": r"$\mu$", "μ": r"$\mu$",
       "α": r"$\alpha$", "β": r"$\beta$", "γ": r"$\gamma$", "δ": r"$\delta$", "ε": r"$\varepsilon$", "η": r"$\eta$",
       "θ": r"$\theta$", "κ": r"$\kappa$", "λ": r"$\lambda$", "ν": r"$\nu$", "π": r"$\pi$", "ρ": r"$\rho$",
       "σ": r"$\sigma$", "τ": r"$\tau$", "φ": r"$\varphi$", "ω": r"$\omega$", "Δ": r"$\Delta$", "Σ": r"$\Sigma$",
       "Ω": r"$\Omega$", "Γ": r"$\Gamma$", "−": r"$-$", "±": r"$\pm$", "≈": r"$\approx$", "→": r"$\rightarrow$",
       "∇": r"$\nabla$", "∞": r"$\infty$", "∈": r"$\in$", "·": r"$\cdot$", "∗": r"$\ast$", "≠": r"$\neq$",
       "⊙": r"$\odot$", "∂": r"$\partial$", "√": r"$\surd$", "Σ": r"$\Sigma$", "°": r"$^\circ$", "≪": r"$\ll$",
       "‑": "-", "\u00a0": "~", "\u2009": r"\,", "\u202f": r"\,", "\u2002": " ", "≃": r"$\simeq$", "∑": r"$\sum$",
       "ø": r"\o{}", "‖": r"$\Vert$", "𝓗": r"$\mathcal{H}$", "𝓜": r"$\mathcal{M}$", "𝓤": r"$\mathcal{U}$", "…": r"\ldots{}", "‰": r"\textperthousand{}", "⁻": r"$^{-}$", "¹": r"$^{1}$", "²": r"$^{2}$", "³": r"$^{3}$"}
UNMAPPED: set = set()


def esc(s: str) -> str:
    out = []
    for ch in s:
        if ch in UNI:
            out.append(UNI[ch])
        elif ch in "&%$#_{}":
            out.append("\\" + ch)
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch == "\\":
            out.append(r"\textbackslash{}")
        elif ord(ch) > 127 and ch not in "–—“”‘’éèüöäÉ":
            UNMAPPED.add(ch); out.append(ch)
        else:
            out.append(ch)
    return "".join(out).replace("–", "--").replace("—", "---")


def inline(text: str) -> str:
    out = []
    for part in mj.INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            out.append(r"\textbf{" + esc(part[2:-2]) + "}")
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            out.append(r"\textit{" + esc(part[1:-1]) + "}")
        elif part.startswith("^") and part.endswith("^") and len(part) > 2:
            out.append(r"\textsuperscript{" + esc(part[1:-1]) + "}")
        elif part.startswith("~") and part.endswith("~") and len(part) > 2:
            out.append(r"\textsubscript{" + esc(part[1:-1]) + "}")
        else:
            out.append(esc(part))
    return "".join(out)


PRE = r"""\documentclass[12pt,twoside]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{geometry}
\usepackage[shortlabels]{enumitem}
\setlist{nosep}
\usepackage[none]{hyphenat}
\usepackage{graphicx}
\graphicspath{ {./} }
\usepackage{titlesec}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{mathptmx}
\usepackage{setspace}
\usepackage{longtable}
\usepackage{textcomp}
\setlength{\parindent}{0pt}
\setlength{\parskip}{1em}
\sloppy
\usepackage{array}
\titleformat{\section}{\normalfont\fontsize{12}{12}\bfseries}{\thesection.}{12pt}{}
\titlespacing*{\section}{0pt}{12pt plus 2pt minus 2pt}{0pt}
\titleformat{\subsection}{\normalfont\fontsize{12}{12}\bfseries}{\thesubsection}{12pt}{}
\titlespacing*{\subsection}{0pt}{10pt plus 2pt minus 2pt}{0pt}
\titleformat{\subsubsection}{\normalfont\fontsize{12}{12}\bfseries\itshape}{\thesubsubsection}{12pt}{}
\titlespacing*{\subsubsection}{0pt}{8pt plus 2pt minus 2pt}{0pt}
\titleformat{\paragraph}[runin]{\normalfont\fontsize{12}{12}\bfseries\itshape}{\theparagraph}{12pt}{}
\geometry{a4paper,left=2.54cm,top=2.65cm,right=2.54cm,bottom=2.65cm}
\rmfamily
\usepackage{fancyhdr}
\pagestyle{fancy}\fancyhf{}\fancyhead[C]{\footnotesize Journal of Innovative Image Processing (ISSN 2582-4252), www.irojournals.com/iroiip/}
\fancyfoot[C]{\thepage}
\renewcommand{\footrulewidth}{0pt}\renewcommand{\headrulewidth}{0pt}
\setcounter{secnumdepth}{4}
\begin{document}
"""


def main(outdir: str) -> None:
    out = Path(outdir); (out / "figs").mkdir(parents=True, exist_ok=True)
    L = [PRE]
    title = mj.FRONT["title"]
    L.append(r"""\begin{singlespace}
\begin{center}
\fontsize{24}{26}\selectfont\textbf{""" + esc(title) + r"""}
\end{center}
\vspace{24pt}
\fontsize{16}{16}\selectfont\textbf{[Author Name]$^1$, [Co-author / Guide Name]$^2$}
\vspace{16pt}\\
\fontsize{11}{11}\selectfont {
$^1$[Department], [Institution], [City], [Country] \\
$^2$[Department], [Institution], [City], [Country]
}\vspace{16pt}\\
{\fontsize{9}{9}\selectfont\textbf{E-mail:} $^1$[author e-mail], $^2$[co-author e-mail]}\\
\end{singlespace}
\fontsize{12}{12}\selectfont
\begin{onehalfspace}
\section*{Abstract}
""")
    ab = mj.FRONT["abstract"]
    L.append("\n\n".join(inline(mj.T(x)) for x in (ab if isinstance(ab, list) else [ab])))
    L.append("\n\n\\vspace{5pt}\n\\textbf{\\fontsize{12}{12}\\selectfont Keywords:} " + esc(mj.FRONT["keywords"]) + "\n")
    figi = 0
    for item in mj.stream:
        if item[0] == "h":
            _, lv, ti, old, app = item
            t = inline(mj.T(ti))
            if lv == 1:
                L.append(("\\section*{Appendix " + app.split()[1] + " " + t + "}") if app else f"\\section{{{t}}}")
            elif lv == 2:
                L.append(f"\\subsection*{{{old} {t}}}" if old and old[0] in "ABCD" else f"\\subsection{{{t}}}")
            elif lv == 3:
                L.append(f"\\subsubsection{{{t}}}")
            else:
                L.append(f"\\paragraph{{{t}}}")
            continue
        b = item[1]; k = b["t"]
        if k == "p":
            txt = b["text"]
            if txt.rstrip(".") == mj.FRONT["title"].rstrip("."):
                txt = "The problem addressed in this work is stated by its title: " + txt
            L.append(inline(mj.T(txt)) + "\n")
        elif k == "list":
            env = "enumerate" if b.get("ordered") else "itemize"
            L.append(f"\\begin{{{env}}}[leftmargin=1.2cm]")
            for it in b["items"]:
                if "build_thesis" in it or "paginate.py" in it:
                    continue
                L.append("\\item " + inline(mj.T(it)))
            L.append(f"\\end{{{env}}}\n")
        elif k == "eq":
            tex = b["latex"]
            L.append("\\begin{equation}\n" + tex + "\n\\end{equation}\n")
        elif k == "fig":
            figi += 1
            n = mj.FIGMAP[b["num"]]
            src = mj.ROOT / b["path"]
            name = f"fig{figi:02d}_{src.name}"
            shutil.copy(src, out / "figs" / name)
            w = min(float(b.get("width_cm") or 14), mj.TEXT_W_CM)
            L.append("\\begin{center}\n\\includegraphics[width=%.1fcm]{figs/%s}\n\\vspace{5pt}\\\\\n"
                     "\\textbf{Figure %s.} %s\n\\vspace{10pt}\n\\end{center}\n" % (w, name, n, inline(mj.T(b["caption"]))))
        elif k == "table":
            n = mj.TABMAP[b["num"]]
            header, rows = b["header"], b["rows"]
            nc = len(header)
            widths = [float(x) for x in (b.get("widths") or [mj.TEXT_W_CM / nc] * nc)]
            sc = min(1.0, (mj.TEXT_W_CM - 0.35 * nc) / sum(widths))
            widths = [w * sc for w in widths]
            aligns = b.get("align") or ["center"] * nc
            fs = "\\small" if nc <= 4 else "\\footnotesize" if nc == 5 else "\\scriptsize"
            cm = {"left": "\\raggedright", "center": "\\centering", "right": "\\raggedleft"}
            spec = "|" + "|".join(f">{{{cm[aligns[i]]}\\arraybackslash}}p{{{widths[i]:.2f}cm}}" for i in range(nc)) + "|"
            L.append("\\begin{center}\n\\textbf{Table %s.} %s\n\\end{center}\n\\vspace{-1em}" % (n, inline(mj.T(b["caption"]))))
            L.append("{" + fs + "\\setstretch{1.0}\\begin{longtable}{" + spec + "}\\hline")
            L.append(" & ".join("\\centering\\textbf{" + inline(mj.T(str(h))) + "}" for h in header) + " \\\\ \\hline\\endhead")
            for r in rows:
                L.append(" & ".join(inline(mj.T(str(c))) for c in r) + " \\\\ \\hline")
            L.append("\\end{longtable}}")
            if b.get("foot"):
                L.append("{\\footnotesize " + inline(mj.T(b["foot"])) + "}\n")
            L.append("")
    L.append("\\section*{References}\n\\begin{enumerate}[{[1]}]")
    inv = {v: k for k, v in mj.CITE_MAP.items()}
    old_to_key = {r["n"]: r["key"] for r in mj.C["references"]}
    for newn in sorted(inv):
        L.append("\\item " + esc(mj.chicago(mj.REFS[old_to_key[inv[newn]]][1])[0]))
    L.append("\\end{enumerate}\n\\vspace{10pt}\n\\section*{Author's biography}")
    for nm in ("[Author Name]", "[Co-author / Guide Name]"):
        L.append("\\textbf{" + nm + "} [Short biography of at most 200 words; insert the author's photograph.]\n")
    L.append("\\end{onehalfspace}\n\\end{document}\n")
    (out / "Journal_Paper_IRO.tex").write_text("\n".join(L), encoding="utf-8")
    print("unmapped non-ASCII:", sorted(UNMAPPED), "| figures", figi)


if __name__ == "__main__":
    main(_argv[0])
