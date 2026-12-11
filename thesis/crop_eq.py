"""Crop the raw equation screenshots to their ink and record pixel sizes (3x device scale)."""
import json, sys
from pathlib import Path
from PIL import Image
D = Path(__file__).resolve().parent
sizes_path = D / "eq" / "sizes.json"
sizes = json.loads(sizes_path.read_text()) if sizes_path.exists() else {}
for e in json.loads((D / "eq_list.json").read_text()):
    im = Image.open(D / "_work" / f"{e['key']}_raw.png").convert("RGBA")
    bb = im.getchannel("A").getbbox()
    if bb is None:
        sys.exit("empty render: " + e["key"])
    pad = 6
    bb = (max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, im.width), min(bb[3] + pad, im.height))
    im = im.crop(bb)
    bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.getchannel("A"))
    bg.save(D / "eq" / f"{e['key']}.png", dpi=(288, 288))
    sizes[e["key"]] = [bg.width, bg.height]
sizes_path.write_text(json.dumps(sizes))
print({k: v for k, v in list(sizes.items())[:3]})
