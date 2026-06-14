#!/usr/bin/env python
"""Hierarchical (Ward) clustering of DINOv2 embeddings on top-10/25/50 PCs.

For each PC count produces a clustermap-style figure (top+left dendrograms + a
distance heatmap reordered by the dendrogram leaves):  hclust_pc{K}.png
Also writes cluster labels (NCLUST clusters) to hclust_labels.csv and prints
explained variance + how much the solution changes with PC count (adjusted Rand).

    /home/smellick/anaconda3/envs/embeddings/bin/python hclust.py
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
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

PCS = [10, 25, 50]
NCLUST = 10            # cut level for colouring / label export

emb = np.load(f"{DATADIR}/dinov2_base_emb.npy")
ids = np.load(f"{DATADIR}/ids.npy")
emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)        # L2-normalise (cosine geometry)

pca = PCA(n_components=max(PCS), random_state=0).fit(emb)
scores = pca.transform(emb)
cum = np.cumsum(pca.explained_variance_ratio_)
print("explained variance:  ", "  ".join(f"PC{k}={cum[k-1]*100:4.1f}%" for k in PCS))

labels = {}
for K in PCS:
    X = scores[:, :K]
    Z = linkage(X, method="ward")
    D = squareform(pdist(X))
    dend = dendrogram(Z, no_plot=True)
    order = dend["leaves"]
    Dord = D[np.ix_(order, order)]
    thr = Z[-(NCLUST - 1), 2] - 1e-9                          # threshold giving NCLUST clusters
    labels[K] = fcluster(Z, NCLUST, criterion="maxclust")

    # ---- clustermap-style figure: top + left dendrograms around a heatmap ----
    fig = plt.figure(figsize=(11, 11))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.18, 1, 0.04], height_ratios=[0.18, 1],
                          wspace=0.02, hspace=0.02)
    ax_top = fig.add_subplot(gs[0, 1])
    ax_left = fig.add_subplot(gs[1, 0])
    ax_heat = fig.add_subplot(gs[1, 1])
    ax_cb = fig.add_subplot(gs[1, 2])

    dendrogram(Z, ax=ax_top, color_threshold=thr, no_labels=True)
    dendrogram(Z, ax=ax_left, color_threshold=thr, no_labels=True, orientation="left")
    for ax in (ax_top, ax_left):
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    im = ax_heat.imshow(Dord, cmap="viridis_r", aspect="equal", interpolation="nearest")
    ax_heat.set_xticks([]); ax_heat.set_yticks([])
    # cluster-boundary lines from the leaf-ordered labels
    lab_ord = labels[K][order]
    bounds = np.where(np.diff(lab_ord) != 0)[0] + 0.5
    for b in bounds:
        ax_heat.axhline(b, color="w", lw=0.6); ax_heat.axvline(b, color="w", lw=0.6)
    fig.colorbar(im, cax=ax_cb).set_label("Euclidean distance in PC space")
    ax_top.set_title(f"DINOv2 + Ward  |  top {K} PCs ({cum[K-1]*100:.1f}% var)  |  {NCLUST} clusters",
                     fontsize=12, pad=8)
    fig.savefig(f"{FIGDIR}/hclust_pc{K}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    sizes = np.bincount(labels[K])[1:]
    print(f"top {K:>2} PCs: cluster sizes {sorted(sizes, reverse=True)}  -> hclust_pc{K}.png")

# ---- how much does PC count change the partition? ----
print("adjusted Rand (partition agreement):",
      f"10vs25={adjusted_rand_score(labels[10], labels[25]):.3f}",
      f"25vs50={adjusted_rand_score(labels[25], labels[50]):.3f}",
      f"10vs50={adjusted_rand_score(labels[10], labels[50]):.3f}")

import csv
with open(f"{DATADIR}/hclust_labels.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id"] + [f"cluster_pc{K}" for K in PCS])
    for i, n in enumerate(ids):
        w.writerow([int(n)] + [int(labels[K][i]) for K in PCS])
print("wrote hclust_labels.csv")
