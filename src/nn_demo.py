#!/usr/bin/env python
"""Sanity-check DINOv2 similarity on the micropatterns.

Produces:
  dinov2_nn.png   : for several query patterns, the query + its top-5 cosine neighbours.
  dinov2_umap.png : 2D UMAP of the 768-d embeddings with pattern thumbnails.

If DINOv2 "gets" these patterns, neighbours should share orientation / pitch / motif,
and the map should lay out coarse->fine and grating->grid as smooth gradients.
"""

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATADIR = os.path.join(ROOT, "data")
FIGDIR = os.path.join(ROOT, "figures")
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, cv2, tifffile
from PIL import Image

DATA = "/mnt/bridgeslab/Sehna/micropatterns/separatetif"
emb = np.load(f"{DATADIR}/dinov2_base_emb.npy"); ids = np.load(f"{DATADIR}/ids.npy")
emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)        # cosine -> dot
S = emb @ emb.T
np.fill_diagonal(S, -1)


def thumb(n, px=160):
    a = tifffile.imread(f"{DATA}/{n}.tif")
    return cv2.resize(a, (px, px), interpolation=cv2.INTER_AREA)


# ---- nearest-neighbour montage ----
queries = [int(x) for x in np.linspace(0, len(ids) - 1, 8).round()]   # spread across the set
px, pad, K = 160, 6, 5
rows = len(queries)
canvas = np.full((rows * (px + pad) + pad, (K + 1) * (px + pad) + pad + 20), 60, np.uint8)
for r, qi in enumerate(queries):
    order = np.argsort(-S[qi])[:K]
    cells = [ids[qi]] + [ids[j] for j in order]
    for c, n in enumerate(cells):
        x0 = pad + c * (px + pad) + (20 if c else 0)          # gap after the query column
        y0 = pad + r * (px + pad)
        canvas[y0:y0 + px, x0:x0 + px] = thumb(n)
Image.fromarray(canvas).save(f"{FIGDIR}/dinov2_nn.png")
print("saved dinov2_nn.png  (col 1 = query, cols 2-6 = top-5 neighbours)")

# ---- UMAP layout with thumbnails ----
try:
    import umap
    xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42).fit_transform(emb)
    W = 2400; tp = 96
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    cv = np.full((W, W), 255, np.uint8)
    for k, n in enumerate(ids):
        x = int(xy[k, 0] * (W - tp)); y = int(xy[k, 1] * (W - tp))
        cv[y:y + tp, x:x + tp] = thumb(n, tp)
    Image.fromarray(cv).save(f"{FIGDIR}/dinov2_umap.png")
    print("saved dinov2_umap.png")
except Exception as e:
    print("umap step skipped:", e)
