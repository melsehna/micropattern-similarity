#!/usr/bin/env python
"""Full neighbour audit: every pattern (query) + its top-5 DINOv2 cosine neighbours.

Paginated at 50 queries per image -> nn_all_01.png .. nn_all_08.png (300 dpi),
and a combined multi-page nn_all.pdf (one page per image).
Each row: query (left, boxed) then its 5 nearest neighbours; every tile labelled
with its pattern number.

    /home/smellick/anaconda3/envs/embeddings/bin/python nn_all.py
"""

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATADIR = os.path.join(ROOT, "data")
FIGDIR = os.path.join(ROOT, "figures")
import numpy as np, cv2, tifffile
from PIL import Image, ImageDraw, ImageFont

DATA = "/mnt/bridgeslab/Sehna/micropatterns/separatetif"
TILE, LAB, PAD, GAP, K, PER, DPI = 140, 22, 8, 28, 5, 50, 300

try:
    from matplotlib import font_manager
    FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 18)
except Exception:
    FONT = ImageFont.load_default()

emb = np.load(f"{DATADIR}/dinov2_base_emb.npy"); ids = np.load(f"{DATADIR}/ids.npy")
emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
S = emb @ emb.T; np.fill_diagonal(S, -1)

_cache = {}
def thumb(n):
    if n not in _cache:
        a = tifffile.imread(f"{DATA}/{n}.tif")
        _cache[n] = cv2.resize(a, (TILE, TILE), interpolation=cv2.INTER_AREA)
    return _cache[n]

cell_w, cell_h = TILE + PAD, TILE + LAB + PAD
page_w = PAD + cell_w + GAP + K * cell_w + PAD
npages = (len(ids) + PER - 1) // PER
pages = []

for p in range(npages):
    q0, q1 = p * PER, min((p + 1) * PER, len(ids))
    rows = q1 - q0
    canvas = Image.new("L", (page_w, PAD + rows * cell_h + PAD), 60)
    draw = ImageDraw.Draw(canvas)
    for r, qi in enumerate(range(q0, q1)):
        cells = [int(ids[qi])] + [int(ids[j]) for j in np.argsort(-S[qi])[:K]]
        for c, n in enumerate(cells):
            x = PAD + (0 if c == 0 else GAP) + c * cell_w
            y = PAD + r * cell_h
            canvas.paste(Image.fromarray(thumb(n)), (x, y))
            draw.text((x, y + TILE + 2), ("q " if c == 0 else "") + str(n), fill=255, font=FONT)
    out = f"{FIGDIR}/nn_all_{p+1:02d}.png"
    canvas.save(out, dpi=(DPI, DPI))
    pages.append(canvas)
    print(f"saved {out}  (queries {q0+1}-{q1})")

pages[0].save(f"{FIGDIR}/nn_all.pdf", save_all=True, append_images=pages[1:], resolution=float(DPI))
print(f"saved nn_all.pdf  ({len(pages)} pages)")
