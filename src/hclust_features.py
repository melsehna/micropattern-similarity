#!/usr/bin/env python
"""Clustermap of the DINOv2 PC feature matrix (readable, fixed square cells).

Rows = patterns (Ward-ordered, left dendrogram).  Cols = PC1..PCK.
Every feature x pattern cell is a square of side TILE_IN inches, so the figure
grows with the data instead of squashing.  Pattern (image) numbers are on the
RIGHT of the heatmap; no colorbar.  Two display scalings -> separate files:
  - z-score : hclust_features_pc{K}.png
  - max-abs : hclust_features_maxabs_pc{K}.png
Clustering uses the raw PC scores and is identical for both scalings.

    /home/smellick/anaconda3/envs/embeddings/bin/python hclust_features.py
"""

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATADIR = os.path.join(ROOT, "data")
FIGDIR = os.path.join(ROOT, "figures")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.decomposition import PCA

PCS = [10, 25, 50]
NCLUST = 10
DPI = 300

# ---- layout / readability knobs ----
TILE_IN = 0.18          # side of each heatmap cell, inches (square)
YFS = 10                # image-number tick font (right axis)
XFS = 22                # PC label tick font (bottom axis)
TITLE_FS = 26
DENDRO_IN = 1.8         # left margin for dendrogram
LABEL_IN = 1.4          # right margin for image numbers
TOP_IN, BOT_IN = 1.3, 1.8

# display scalings: name -> (column transform, colour limit, filename suffix)
SCALINGS = {
    "zscore": (lambda X: (X - X.mean(0)) / X.std(0), 3.0, ""),
    "maxabs": (lambda X: X / np.abs(X).max(0), 1.0, "maxabs_"),
}

emb = np.load(f"{DATADIR}/dinov2_base_emb.npy"); ids = np.load(f"{DATADIR}/ids.npy")
emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
scores = PCA(n_components=max(PCS), random_state=0).fit_transform(emb)
n = len(ids)

for K in PCS:
    X = scores[:, :K]
    Z = linkage(X, method="ward")                  # clustering on RAW scores
    thr = Z[-(NCLUST - 1), 2] - 1e-9
    order = dendrogram(Z, no_plot=True)["leaves"]
    lab = fcluster(Z, NCLUST, criterion="maxclust")
    bounds = np.where(np.diff(lab[order]) != 0)[0] + 1

    heat_w, heat_h = K * TILE_IN, n * TILE_IN
    fig_w = DENDRO_IN + heat_w + LABEL_IN
    fig_h = BOT_IN + heat_h + TOP_IN

    for name, (fn, lim, suffix) in SCALINGS.items():
        M = fn(X)[order]

        fig = plt.figure(figsize=(fig_w, fig_h))
        # absolute (inch-fraction) placement so cells are exactly TILE_IN square
        ax_d = fig.add_axes([0, BOT_IN / fig_h, DENDRO_IN / fig_w, heat_h / fig_h])
        ax_h = fig.add_axes([DENDRO_IN / fig_w, BOT_IN / fig_h, heat_w / fig_w, heat_h / fig_h])

        dendrogram(Z, ax=ax_d, orientation="left", color_threshold=thr, no_labels=True)
        ax_d.set_xticks([]); ax_d.set_yticks([]); ax_d.set_ylim(0, n * 10)
        for s in ax_d.spines.values():
            s.set_visible(False)

        ax_h.imshow(M, aspect="auto", origin="lower", extent=[0, K, 0, n * 10],
                    cmap="coolwarm", vmin=-lim, vmax=lim, interpolation="nearest")
        # image numbers on the RIGHT
        ax_h.yaxis.set_ticks_position("right"); ax_h.yaxis.set_label_position("right")
        ax_h.set_yticks([10 * i + 5 for i in range(n)])
        ax_h.set_yticklabels([str(int(ids[j])) for j in order], fontsize=YFS)
        ax_h.set_xticks([i + 0.5 for i in range(K)])
        ax_h.set_xticklabels([f"PC{i+1}" for i in range(K)], fontsize=XFS, rotation=90)
        ax_h.tick_params(length=0)
        for b in bounds:
            ax_h.axhline(b * 10, color="k", lw=1.2)
        ax_h.set_title(f"DINOv2 PC clustermap ({name}) | top {K} PCs", fontsize=TITLE_FS, pad=12)

        out = f"{FIGDIR}/hclust_features_{suffix}pc{K}.png"
        fig.savefig(out, dpi=DPI)
        plt.close(fig)
        print(f"saved {out}  ({fig_w:.1f}x{fig_h:.1f} in, cell={TILE_IN}in)")
