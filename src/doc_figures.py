#!/usr/bin/env python
"""Clean, page-sized figures for the email + LaTeX doc:
  umap_clusters.png  - UMAP scatter coloured by the 10 Ward clusters (with legend)
  heatmap_doc.png    - compact DINOv2 PC clustermap (dendrogram + cluster strip + PC heatmap)
"""

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATADIR = os.path.join(ROOT, "data")
FIGDIR = os.path.join(ROOT, "figures")
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Gillius ADF"],   # match the interactive viewer / lab style
    "mathtext.fontset": "stixsans",        # STIX Sans for any math
})
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.decomposition import PCA
import umap

PALETTE = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f",
           "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"]
K, NCLUST = 25, 10

emb = np.load(f"{DATADIR}/dinov2_base_emb.npy")
ids = np.load(f"{DATADIR}/ids.npy")
embn = emb / np.linalg.norm(emb, axis=1, keepdims=True)
scores = PCA(n_components=50, random_state=0).fit_transform(embn)
Z = linkage(scores[:, :K], method="ward")
labels = fcluster(Z, NCLUST, criterion="maxclust")
xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42).fit_transform(embn)

# ---- UMAP scatter ----
fig, ax = plt.subplots(figsize=(7, 6))
for c in range(1, NCLUST + 1):
    m = labels == c
    ax.scatter(xy[m, 0], xy[m, 1], s=34, color=PALETTE[(c - 1) % len(PALETTE)],
               edgecolor="white", linewidth=0.3, label=f"cluster {c}")
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
ax.set_title("DINOv2 embedding of 355 micropatterns — UMAP, coloured by cluster", fontsize=11)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(f"{FIGDIR}/umap_clusters.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("saved umap_clusters.png")

# ---- compact PC clustermap ----
order = dendrogram(Z, no_plot=True)["leaves"]
Xz = (scores[:, :K] - scores[:, :K].mean(0)) / scores[:, :K].std(0)
M = Xz[order]
n = len(labels)
fig = plt.figure(figsize=(7, 13))   # tall so all 355 image numbers fit on the right
gs = GridSpec(1, 3, width_ratios=[0.22, 0.03, 1], wspace=0.02)
axd = fig.add_subplot(gs[0]); axs = fig.add_subplot(gs[1]); axh = fig.add_subplot(gs[2])
dendrogram(Z, ax=axd, orientation="left", color_threshold=Z[-(NCLUST - 1), 2] - 1e-9, no_labels=True)
axd.set_xticks([]); axd.set_yticks([]); axd.set_ylim(0, n * 10)
for s in axd.spines.values():
    s.set_visible(False)
strip = np.array([[PALETTE[(labels[i] - 1) % len(PALETTE)]] for i in order])
from matplotlib.colors import to_rgb
axs.imshow([[to_rgb(c[0])] for c in strip], aspect="auto", origin="lower", extent=[0, 1, 0, n * 10])
axs.set_xticks([]); axs.set_yticks([])
axh.imshow(M, aspect="auto", origin="lower", extent=[0, K, 0, n * 10],
           cmap="coolwarm", vmin=-3, vmax=3, interpolation="nearest")
# image numbers on the right y-axis
axh.yaxis.set_ticks_position("right"); axh.yaxis.set_label_position("right")
axh.set_yticks([row * 10 + 5 for row in range(n)])
axh.set_yticklabels([str(int(ids[order[row]])) for row in range(n)], fontsize=3.0)
axh.set_xticks([i + 0.5 for i in range(0, K, 2)])
axh.set_xticklabels([f"PC{i+1}" for i in range(0, K, 2)], fontsize=7,
                    rotation=45, ha="right", rotation_mode="anchor")
axh.tick_params(length=0, pad=1.5)
axh.set_title(f"Hierarchical clustering on top {K} PCs ({NCLUST} clusters)", fontsize=11)
for row in range(1, n):
    if labels[order[row]] != labels[order[row - 1]]:
        axh.axhline(row * 10, color="k", lw=0.5)
fig.savefig(f"{FIGDIR}/heatmap_doc.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved heatmap_doc.png")
