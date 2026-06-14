#!/usr/bin/env python
"""Embed all binary micropatterns with DINOv2 (facebook/dinov2-base, offline).

Output: dinov2_base_emb.npy  (N x 768, float32, CLS token)  and  ids.npy (N int).
Run with the `embeddings` conda env:
    /home/smellick/anaconda3/envs/embeddings/bin/python embed_dinov2.py
"""

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATADIR = os.path.join(ROOT, "data")
FIGDIR = os.path.join(ROOT, "figures")
import os, glob, time
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np, cv2, tifffile, torch
from transformers import AutoModel

DATA = "/mnt/bridgeslab/Sehna/micropatterns/separatetif"
SIZE = 518            # multiple of 14; large enough to retain finer gratings than the default 224
BATCH = 32
DEV = "cuda" if torch.cuda.is_available() else "cpu"
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
IMNET_STD = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]


def load_batch(ids):
    xs = []
    for n in ids:
        a = tifffile.imread(f"{DATA}/{n}.tif")               # 2000x2000 binary {0,255}
        img = cv2.resize(a, (SIZE, SIZE), interpolation=cv2.INTER_AREA)  # antialiased downsample
        xs.append(torch.from_numpy(img).float() / 255.0)
    x = torch.stack(xs)[:, None].repeat(1, 3, 1, 1)          # N,3,H,W (gray -> RGB)
    return (x - IMNET_MEAN) / IMNET_STD


def main():
    ids = sorted(int(os.path.basename(p)[:-4]) for p in glob.glob(f"{DATA}/*.tif"))
    model = AutoModel.from_pretrained("facebook/dinov2-base", local_files_only=True).to(DEV).eval()
    embs = []
    t0 = time.time()
    for i in range(0, len(ids), BATCH):
        chunk = ids[i:i + BATCH]
        x = load_batch(chunk).to(DEV)
        with torch.no_grad():
            out = model(pixel_values=x, interpolate_pos_encoding=True)
        embs.append(out.last_hidden_state[:, 0].float().cpu().numpy())   # CLS token
        print(f"  {min(i+BATCH,len(ids))}/{len(ids)}  ({time.time()-t0:.0f}s)", flush=True)
    emb = np.concatenate(embs, 0).astype(np.float32)
    np.save(f"{DATADIR}/dinov2_base_emb.npy", emb)
    np.save(f"{DATADIR}/ids.npy", np.array(ids))
    print(f"saved dinov2_base_emb.npy {emb.shape}  ids.npy {len(ids)}")


if __name__ == "__main__":
    main()
