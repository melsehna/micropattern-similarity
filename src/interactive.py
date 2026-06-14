#!/usr/bin/env python
"""Build ONE self-contained, emailable interactive HTML (UMAP + heatmap tabs).

All pattern thumbnails are embedded as base64 PNGs, so a recipient sees the images
with no external files. Styling follows ~/biofilm-analysis interactiveUmap.py
(dark theme, canvas, JSON-embedded data, hover tooltip).

    /home/smellick/anaconda3/envs/embeddings/bin/python interactive.py
Output: micropatterns_interactive.html
"""

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATADIR = os.path.join(ROOT, "data")
FIGDIR = os.path.join(ROOT, "figures")
import io, json, base64
import numpy as np, cv2, tifffile
from PIL import Image
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import umap

DATA = "/mnt/bridgeslab/Sehna/micropatterns/separatetif"
PCS = [10, 25, 50]
NCLUST = 10
THUMB = 84
PALETTE = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f",
           "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"]

emb = np.load(f"{DATADIR}/dinov2_base_emb.npy"); ids = [int(i) for i in np.load(f"{DATADIR}/ids.npy")]
embn = emb / np.linalg.norm(emb, axis=1, keepdims=True)
scores = PCA(n_components=max(PCS), random_state=0).fit_transform(embn)

# UMAP (cosine on the full embedding)
xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42).fit_transform(embn)

# Ward order + 10-cluster labels per PC count
perK = {}
for K in PCS:
    Z = linkage(scores[:, :K], method="ward")
    dd = dendrogram(Z, no_plot=True)
    labels = fcluster(Z, NCLUST, criterion="maxclust").tolist()
    perK[str(K)] = {
        "order": [int(o) for o in dd["leaves"]],
        "labels": [int(l) for l in labels],
        "icoord": [[round(v, 2) for v in seg] for seg in dd["icoord"]],   # leaf-axis coords
        "dcoord": [[round(v, 4) for v in seg] for seg in dd["dcoord"]],   # distance/height coords
        "dmax": float(max(max(s) for s in dd["dcoord"])),
    }

# base64 thumbnails (greyscale PNG, antialiased downsample of the binary mask)
thumbs = []
for n in ids:
    a = tifffile.imread(f"{DATA}/{n}.tif")
    t = cv2.resize(a, (THUMB, THUMB), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO(); Image.fromarray(t).save(buf, "PNG")
    thumbs.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())

payload = {
    "ids": ids,
    "thumbs": thumbs,
    "umap": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in xy],
    "scores": [[round(float(v), 4) for v in row[:max(PCS)]] for row in scores],
    "perK": perK,
    "pcs": PCS,
    "defaultK": 25,
    "colors": PALETTE,
}

HTML = r"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Micropattern similarity — DINOv2</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family:'Helvetica Neue',Arial,sans-serif; background:#1a1a2e; color:#eee; display:flex; flex-direction:column; height:100vh; }
#tabs { display:flex; gap:6px; padding:10px 16px; background:#16213e; border-bottom:1px solid #334; flex-shrink:0; align-items:center; }
.tab { background:#2a2a4a; border:1px solid #445; border-radius:5px; color:#ccc; padding:7px 18px; font-size:15px; cursor:pointer; }
.tab.active { background:#4a6fa5; border-color:#6a9fd5; color:#fff; }
#tabs .spacer { margin-left:auto; }
#tabs .ctl { background:#2a2a4a; border:1px solid #445; border-radius:5px; color:#ccc; padding:5px 12px; font-size:14px; cursor:pointer; }
#tabs .ctl.active { background:#4a6fa5; border-color:#6a9fd5; color:#fff; }
#tabs .grp { display:flex; align-items:center; gap:6px; font-size:13px; color:#99a; }
.view { flex:1; position:relative; overflow:hidden; display:none; }
.view.active { display:block; }
#heatScroll { position:absolute; inset:0; overflow:auto; }
canvas { display:block; }
#umapCanvas { width:100%; height:100%; }
.tooltip { display:none; position:fixed; pointer-events:none; z-index:50;
  background:rgba(18,18,38,0.97); border:1px solid #66c; border-radius:8px; padding:8px; font-size:13px; }
.tooltip img { display:block; width:120px; height:120px; image-rendering:pixelated; border:1px solid #445; margin-bottom:6px; background:#000; }
.tooltip .hd { font-weight:bold; color:#7ecfff; font-size:15px; }
.tooltip .mt { color:#bbc; }
.legend { position:absolute; bottom:14px; left:14px; background:rgba(18,18,38,0.9); border:1px solid #556; border-radius:6px; padding:8px 12px; font-size:13px; max-height:45vh; overflow:auto; }
.legend .it { display:flex; align-items:center; gap:7px; padding:1px 0; }
.legend .sw { width:12px; height:12px; border-radius:50%; }
.hint { position:absolute; top:8px; right:14px; font-size:12px; color:#667; }
.collab { padding:6px 0 4px 0; }
</style></head><body>

<div id="tabs">
  <button class="tab active" data-v="umap">UMAP</button>
  <button class="tab" data-v="heat">Heatmap</button>
  <div class="grp" id="umapCtls">
    <button class="ctl" id="imgToggle">Show images</button>
  </div>
  <div class="grp" id="heatCtls" style="display:none;">
    <span>PCs:</span><span id="pcBtns"></span>
    <span style="margin-left:12px;">scaling:</span><span id="scBtns"></span>
  </div>
  <span class="spacer"></span>
  <span class="hint" style="position:static;color:#778;">hover for image · UMAP: scroll=zoom drag=pan dblclick=reset · Heatmap: scroll=pan, shift+scroll=zoom</span>
</div>

<div id="umapView" class="view active">
  <canvas id="umapCanvas"></canvas>
  <div class="legend" id="umapLegend"></div>
</div>
<div id="heatView" class="view">
  <div id="heatScroll"><canvas id="heatCanvas"></canvas></div>
</div>
<div class="tooltip" id="tip"></div>

<script>
const P = __PAYLOAD__;
const tip = document.getElementById('tip');
function showTip(i, cx, cy, extra) {
  tip.innerHTML = '<img src="'+P.thumbs[i]+'"><div class="hd">Pattern '+P.ids[i]+'</div>'+(extra||'');
  tip.style.display='block';
  let tx=cx+16, ty=cy+16;
  if (tx+150>window.innerWidth) tx=cx-150; if (ty+170>window.innerHeight) ty=cy-170;
  tip.style.left=tx+'px'; tip.style.top=ty+'px';
}
function hideTip(){ tip.style.display='none'; }

/* ---------- tabs ---------- */
document.querySelectorAll('.tab').forEach(t => t.onclick = () => {
  document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));
  t.classList.add('active');
  const v=t.dataset.v;
  document.getElementById('umapView').classList.toggle('active', v==='umap');
  document.getElementById('heatView').classList.toggle('active', v==='heat');
  document.getElementById('heatCtls').style.display = v==='heat' ? 'flex':'none';
  document.getElementById('umapCtls').style.display = v==='umap' ? 'flex':'none';
  hideTip();
  if (v==='umap') resizeUmap(); else drawHeat();
});

/* ---------- UMAP ---------- */
const uc=document.getElementById('umapCanvas'), uctx=uc.getContext('2d');
const dpr=window.devicePixelRatio||1;
let UW,UH,vx,vy,vw,vh;
const labU = P.perK[P.defaultK].labels;
let imageMode=false;
const IMG=30;
const imgs = P.thumbs.map(src=>{ const im=new Image(); im.src=src; im.onload=()=>{ if(imageMode) drawUmap(); }; return im; });
function uReset(){
  const xs=P.umap.map(p=>p[0]), ys=P.umap.map(p=>p[1]);
  const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  const dw=(x1-x0)||1,dh=(y1-y0)||1,pad=0.06;
  vx=x0-pad*dw; vy=y0-pad*dh; vw=dw*(1+2*pad); vh=dh*(1+2*pad);
}
function w2s(x,y){ return [(x-vx)/vw*UW, (1-(y-vy)/vh)*UH]; }
function s2w(sx,sy){ return [sx/UW*vw+vx, (1-sy/UH)*vh+vy]; }
function drawUmap(){
  if(!UW) return; uctx.clearRect(0,0,UW,UH);
  for(let i=0;i<P.umap.length;i++){
    const [sx,sy]=w2s(P.umap[i][0],P.umap[i][1]);
    if(sx<-IMG||sx>UW+IMG||sy<-IMG||sy>UH+IMG) continue;
    const col=P.colors[(labU[i]-1)%P.colors.length];
    if(imageMode){
      const im=imgs[i];
      if(im.complete && im.naturalWidth) uctx.drawImage(im, sx-IMG/2, sy-IMG/2, IMG, IMG);
      uctx.strokeStyle=col; uctx.lineWidth=1.5; uctx.strokeRect(sx-IMG/2, sy-IMG/2, IMG, IMG);
    } else {
      uctx.beginPath(); uctx.arc(sx,sy,5,0,7); uctx.fillStyle=col;
      uctx.globalAlpha=0.85; uctx.fill(); uctx.globalAlpha=1;
    }
  }
}
document.getElementById('imgToggle').onclick=function(){
  imageMode=!imageMode; this.classList.toggle('active',imageMode);
  this.textContent=imageMode?'Show dots':'Show images'; drawUmap();
};
function uNearest(sx,sy){ let b=-1,bd=144; for(let i=0;i<P.umap.length;i++){const [px,py]=w2s(P.umap[i][0],P.umap[i][1]); const d=(px-sx)**2+(py-sy)**2; if(d<bd){bd=d;b=i;}} return b; }
let umode='',dx,dy;
uc.addEventListener('mousemove',e=>{
  const r=uc.getBoundingClientRect(), sx=e.clientX-r.left, sy=e.clientY-r.top;
  if(umode==='pan'){ vx-=(e.clientX-dx)/UW*vw; vy+=(e.clientY-dy)/UH*vh; dx=e.clientX; dy=e.clientY; drawUmap(); return; }
  const i=uNearest(sx,sy);
  if(i>=0){ showTip(i,e.clientX,e.clientY,'<div class="mt">cluster '+labU[i]+'</div>'); uc.style.cursor='pointer'; }
  else { hideTip(); uc.style.cursor='default'; }
});
uc.addEventListener('mousedown',e=>{ umode='pan'; dx=e.clientX; dy=e.clientY; });
window.addEventListener('mouseup',()=>umode='');
uc.addEventListener('wheel',e=>{ e.preventDefault(); const r=uc.getBoundingClientRect(),sx=e.clientX-r.left,sy=e.clientY-r.top; const [wx,wy]=s2w(sx,sy); const f=e.deltaY>0?1.15:1/1.15; vw*=f; vh*=f; vx=wx-sx/UW*vw; vy=wy-(1-sy/UH)*vh; drawUmap(); },{passive:false});
uc.addEventListener('dblclick',()=>{ uReset(); drawUmap(); });
function resizeUmap(){ const r=uc.parentElement.getBoundingClientRect(); UW=r.width; UH=r.height; uc.width=UW*dpr; uc.height=UH*dpr; uc.style.width=UW+'px'; uc.style.height=UH+'px'; uctx.setTransform(dpr,0,0,dpr,0,0); drawUmap(); }
window.addEventListener('resize',()=>{ resizeUmap(); drawHeat(); });
// legend
(function(){ let h=''; const u=[...new Set(labU)].sort((a,b)=>a-b);
  for(const c of u) h+='<div class="it"><span class="sw" style="background:'+P.colors[(c-1)%P.colors.length]+'"></span>cluster '+c+'</div>';
  document.getElementById('umapLegend').innerHTML=h; })();

/* ---------- Heatmap ---------- */
let curK=String(P.defaultK), curScale='zscore', zoom=1;
const hc=document.getElementById('heatCanvas'), hctx=hc.getContext('2d');
const sc=document.getElementById('heatScroll');
const CW0=16, CH0=6, STRIP=14, DEND=120, n=P.ids.length;
let CW=CW0, CH=CH0;
function colormap(t){ // diverging blue-white-red, t in [0,1]
  const lo=[59,76,192], mid=[245,245,245], hi=[180,4,38];
  let a,b,f; if(t<0.5){a=lo;b=mid;f=t/0.5;} else {a=mid;b=hi;f=(t-0.5)/0.5;}
  return 'rgb('+Math.round(a[0]+(b[0]-a[0])*f)+','+Math.round(a[1]+(b[1]-a[1])*f)+','+Math.round(a[2]+(b[2]-a[2])*f)+')';
}
function drawHeat(){
  CW=CW0*zoom; CH=CH0*zoom;
  const K=parseInt(curK), pk=P.perK[curK], order=pk.order, labels=pk.labels;
  // per-column scaling on raw scores
  const lim = curScale==='zscore'?3:1;
  const stat=[];
  for(let c=0;c<K;c++){
    const col=P.scores.map(r=>r[c]);
    if(curScale==='zscore'){ const m=col.reduce((s,v)=>s+v,0)/n; const sd=Math.sqrt(col.reduce((s,v)=>s+(v-m)**2,0)/n)||1; stat.push([m,sd]); }
    else { stat.push([0, Math.max(...col.map(Math.abs))||1]); }
  }
  const x0=DEND+STRIP, Wpx=x0+K*CW, Hpx=n*CH;
  hc.width=Wpx*dpr; hc.height=Hpx*dpr; hc.style.width=Wpx+'px'; hc.style.height=Hpx+'px';
  hctx.setTransform(dpr,0,0,dpr,0,0); hctx.clearRect(0,0,Wpx,Hpx);
  // dendrogram (left), aligned to rows. icoord = leaf axis (5,15,..); dcoord = merge height.
  const dmax=pk.dmax||1, mapY=lc=>lc*CH/10, mapX=d=>DEND-(d/dmax)*(DEND-2);
  hctx.strokeStyle='#8893c8'; hctx.lineWidth=1;
  const ic=pk.icoord, dc=pk.dcoord;
  for(let k=0;k<ic.length;k++){
    hctx.beginPath();
    hctx.moveTo(mapX(dc[k][0]),mapY(ic[k][0]));
    for(let j=1;j<4;j++) hctx.lineTo(mapX(dc[k][j]),mapY(ic[k][j]));
    hctx.stroke();
  }
  // cluster strip + cells
  for(let row=0;row<n;row++){
    const i=order[row];
    hctx.fillStyle=P.colors[(labels[i]-1)%P.colors.length]; hctx.fillRect(DEND,row*CH,STRIP-2,CH);
    for(let c=0;c<K;c++){
      const v=(P.scores[i][c]-stat[c][0])/stat[c][1];
      const t=Math.max(0,Math.min(1,(v/lim+1)/2));
      hctx.fillStyle=colormap(t); hctx.fillRect(x0+c*CW, row*CH, CW, CH);
    }
  }
  // cluster boundary lines
  hctx.strokeStyle='rgba(0,0,0,0.9)'; hctx.lineWidth=1;
  for(let row=1;row<n;row++){ if(labels[order[row]]!==labels[order[row-1]]){ hctx.beginPath(); hctx.moveTo(DEND,row*CH); hctx.lineTo(Wpx,row*CH); hctx.stroke(); } }
}
hc.addEventListener('mousemove',e=>{
  const r=hc.getBoundingClientRect(), x=e.clientX-r.left, y=e.clientY-r.top;
  const K=parseInt(curK), order=P.perK[curK].order;
  const row=Math.floor(y/CH); if(row<0||row>=n){hideTip();return;}
  const i=order[row]; const c=Math.floor((x-DEND-STRIP)/CW);
  let extra='<div class="mt">cluster '+P.perK[curK].labels[i]+'</div>';
  if(c>=0&&c<K) extra+='<div class="mt">PC'+(c+1)+' raw = '+P.scores[i][c].toFixed(3)+'</div>';
  showTip(i,e.clientX,e.clientY,extra);
});
hc.addEventListener('mouseleave',hideTip);
// shift + scroll = zoom (anchored on the row under the cursor); plain scroll pans normally
hc.addEventListener('wheel',e=>{
  if(!e.shiftKey) return;
  e.preventDefault();
  const vpY=e.clientY-sc.getBoundingClientRect().top;     // cursor y within scroll viewport
  const rowFloat=(sc.scrollTop+vpY)/CH;                   // content row under cursor (pre-zoom)
  zoom=Math.max(0.4,Math.min(8, zoom*(e.deltaY>0?0.9:1.1)));
  drawHeat();
  sc.scrollTop=rowFloat*CH-vpY;                           // keep that row under the cursor
},{passive:false});
// control buttons
(function(){
  const pcB=document.getElementById('pcBtns'), scB=document.getElementById('scBtns');
  P.pcs.forEach(k=>{ const b=document.createElement('button'); b.className='ctl'+(String(k)===curK?' active':''); b.textContent=k;
    b.onclick=()=>{ curK=String(k); pcB.querySelectorAll('.ctl').forEach(x=>x.classList.toggle('active',x.textContent==String(k))); drawHeat(); }; pcB.appendChild(b); });
  [['zscore','z-score'],['maxabs','max-abs']].forEach(([v,lbl])=>{ const b=document.createElement('button'); b.className='ctl'+(v===curScale?' active':''); b.textContent=lbl;
    b.onclick=()=>{ curScale=v; scB.querySelectorAll('.ctl').forEach(x=>x.classList.remove('active')); b.classList.add('active'); drawHeat(); }; scB.appendChild(b); });
})();

uReset(); resizeUmap(); drawHeat();
</script></body></html>"""

html = HTML.replace("__PAYLOAD__", json.dumps(payload))
with open(f"{FIGDIR}/micropatterns_interactive.html", "w") as f:
    f.write(html)
mb = len(html.encode()) / 1e6
print(f"wrote micropatterns_interactive.html  ({mb:.1f} MB, self-contained)")
