import pandas as pd,numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from rat_pose.drafting import *
from rat_pose.coco import body_lengths,estimate_body_length
I=pd.read_parquet("data/images.parquet");P=pd.read_parquet("data/points.parquet");L=body_lengths(I,P)
K=[k for k in KEYPOINTS if k not in("redLED_L","redLED_R","whiteLED","head","back","spine3","spine4","spine5")]
n=P[P.keypoint.isin(K)].groupby("image_id").keypoint.nunique();I=I[(I["view"]=="top")&I.image_id.map(n).ge(4)]
T=choose_trial_frames(I,P[P.keypoint.isin(K)],200,seed=0);S=I.set_index("image_id");t=S.loc[T]
print(len(t),t.animal.nunique(),"animals",t.video.nunique(),"videos",t.environment.value_counts(dropna=False).to_dict())
print(P[P.image_id.isin(T)&P.keypoint.isin(K)].keypoint.value_counts().to_dict())
R=Path("runs/drafting");(R/"crops").mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(0);C={}
for j,i in enumerate(T):
    q=S.loc[i];x=P[P.image_id==i][["x","y"]].to_numpy();c=choose_crop(x,estimate_body_length(L,q.animal,q.environment,(q.width,q.height)),rng);C[f"{j:03d}"]=dict(image_id=i,x=c.x,y=c.y,side=c.side,size=c.size);c.render(Image.open(q.path)).save(R/"crops"/f"{j:03d}.png")
(R/"key.json").write_text(json.dumps(C))
# examples from other videos, with human labels drawn
E=I[(I.split=="train")&~I.image_id.isin(T)];E=E[E.image_id.map(n)>=7] 
m=P[P.image_id.isin(E.image_id)&P.keypoint.isin(K)];ex=choose_trial_frames(E,m,12,seed=1);W=620;sh=Image.new("RGB",(4*W,3*W));col=["#ff4040","#40ff40","#40a0ff","#ffff40","#ff40ff","#40ffff","#ffa040","#ffffff","#a0ff80","#c080ff","#ff80a0","#80ffd0","#d0d060","#60d0ff","#ffc0c0","#b0b0ff","#f0a0f0"]
for j,i in enumerate(ex):
    q=S.loc[i];p=P[(P.image_id==i)&P.keypoint.isin(K)];c=choose_crop(p[["x","y"]].to_numpy(),estimate_body_length(L,q.animal,q.environment,(q.width,q.height)),rng,W-4);im=c.render(Image.open(q.path));d=ImageDraw.Draw(im)
    for k,(x,y) in zip(p.keypoint,c.from_image(p[["x","y"]].to_numpy())):o=col[K.index(k)%17];d.ellipse([x-4,y-4,x+4,y+4],outline=o,width=2);d.text((x+6,y-5),k,fill=o)
    d.text((40,20),f"{q.animal} {q.environment}",fill="white");sh.paste(im,((j%4)*W,(j//4)*W))
sh.save(R/"examples.png")
