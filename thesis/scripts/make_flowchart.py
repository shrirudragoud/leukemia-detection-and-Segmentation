"""Draw the block diagram of the work (Figure 1.1) as a PNG: SVG rendered by headless Chromium.
Run:  python thesis/scripts/make_flowchart.py   (writes thesis/figures/c_blocks.png)"""
import subprocess
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parents[1]
CHROME = "/opt/pw-browsers/chromium-1243/chrome-linux64/chrome"
BOX = [(20, 20, "Leukemia Cancer", "Database", "1"), (280, 20, "Proposed HDS", "Edge Detection", "2"),
       (540, 20, "APC Segmentation", "of Cell Structures", "3"), (540, 170, "BEEMD Based Pure", "IMF Selection", "4"),
       (280, 170, "Classification", "of Cell Features", "5"), (20, 170, "Cancer Detection", "(four classes)", "6")]
rects = "".join(f'<rect x="{x}" y="{y}" width="200" height="64" rx="6"/>' for x, y, *_ in BOX)
texts = "".join(f'<text x="{x + 100}" y="{y + 28}">{a}</text><text x="{x + 100}" y="{y + 46}">{b}</text>' for x, y, a, b, _ in BOX)
badges = "".join(f'<circle cx="{x}" cy="{y}" r="10" fill="#1f4e8c"/><text x="{x}" y="{y + 4}" fill="#fff" font-size="11">{n}</text>' for x, y, _, _, n in BOX)
svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 376" width="760" height="376" font-family="Liberation Sans, Arial, sans-serif">
<defs><marker id="a" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#1f4e8c"/></marker></defs>
<g stroke="#1f4e8c" stroke-width="1.6" fill="#eef3fa">{rects}<rect x="20" y="288" width="720" height="62" rx="6" fill="#fff6e0" stroke="#d9822b" stroke-dasharray="6 4"/></g>
<g stroke="#1f4e8c" stroke-width="1.8" fill="none" marker-end="url(#a)"><path d="M222,52 H276"/><path d="M482,52 H536"/><path d="M640,86 V166"/>
<path d="M538,202 H484"/><path d="M278,202 H224"/><path d="M120,236 V284" stroke="#d9822b"/></g>
<g font-size="14" text-anchor="middle" fill="#1b2430" font-weight="700">{texts}<text x="380" y="316">GUI (built separately): load image, view stages, read result</text></g>
<g text-anchor="middle" font-weight="700">{badges}<circle cx="20" cy="288" r="10" fill="#d9822b"/><text x="20" y="292" fill="#fff" font-size="11">7</text></g>
</svg>"""
html = HERE / "_work" / "blocks.html"
html.parent.mkdir(exist_ok=True)
html.write_text(f'<!doctype html><meta charset="utf-8"><body style="margin:0;background:#fff">{svg}', encoding="utf-8")
raw = HERE / "_work" / "blocks_raw.png"
subprocess.run([CHROME, "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=3",
                "--window-size=760,376", f"--screenshot={raw}", f"file://{html}"], check=True, capture_output=True)
Image.open(raw).convert("RGB").save(HERE / "figures" / "c_blocks.png", dpi=(288, 288))
print("written", HERE / "figures" / "c_blocks.png")
