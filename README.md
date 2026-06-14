# Self-supervised micropattern similarity using DINOv2 vision transformer

Grouping a library of 355 binary micropattern designs (masks for microfluidic devices that grow bacteria/biofilms in different spatial arrangements) by visual and structural similarity. Each pattern is embedded with Meta's DINOv2 vision transformer, and the embeddings are then reduced, mapped with UMAP, and clustered.

## Layout

```
src/        analysis and plotting scripts
data/       cached embeddings and cluster labels (.npy, .csv)
figures/    generated plots, the neighbour montages, and the interactive viewer
writeup/    LaTeX report (source + compiled PDF)
```

## Environment

Dependencies are declared in `pyproject.toml`. Install the project (editable) into a fresh environment in either of two ways.

With conda:

```
conda env create -f environment.yml
conda activate micropattern
```

Or into any existing Python environment:

```
pip install -e .
```

Both pull the same dependency set (numpy, scipy, scikit-learn, matplotlib, torch, transformers, umap-learn, opencv-python, tifffile, pillow) and put the scripts on
the path as the `micropattern` package while leaving them runnable in place.

Note: pip installs the CPU build of PyTorch by default. For GPU acceleration (only `embed_dinov2.py` needs it) install a CUDA build per https://pytorch.org; the original lab environment used torch 2.4 with CUDA 12.4 on a Quadro P6000.

The DINOv2 weights (`facebook/dinov2-base`) are cached locally and loaded offline, so no download or internet connection is needed at runtime.

## Running

Scripts resolve `data/` and `figures/` relative to the repo, so they can be run from anywhere. Typical order:

```
python src/embed_dinov2.py      # TIFFs -> data/dinov2_base_emb.npy, data/ids.npy
python src/nn_demo.py           # quick nearest-neighbour sanity check
python src/nn_all.py            # full neighbour audit (figures/nn_all_*.png + nn_all.pdf)
python src/hclust.py            # hierarchical clustering -> data/hclust_labels.csv
python src/hclust_features.py   # PC-feature clustermaps
python src/doc_figures.py       # figures used in the writeup
python src/interactive.py       # figures/micropatterns_interactive.html
```

Only `embed_dinov2.py` needs the GPU and the source TIFFs; everything else runs from the cached embeddings in `data/`.

## Writeup

`writeup/micropattern_analysis.tex` builds the report (figures pulled from `../figures/`):

```
cd writeup && pdflatex micropattern_analysis.tex
```

`figures/micropatterns_interactive.html` is a self-contained interactive viewer (UMAP + heatmap, with every pattern thumbnail embedded) that opens in a browser
and works offline.
