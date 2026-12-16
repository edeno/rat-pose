import json,numpy as np,pandas as pd
from pathlib import Path
from PIL import Image,ImageDraw
from rat_pose.drafting import Crop,choose_crop
from rat_pose.coco import body_lengths,estimate_body_length
I=pd.read_parquet("data/images.parquet");P=pd.read_parquet("data/points.parquet");L=body_lengths(I,P);Q=I.set_index("image_id")
bl=lambda q:estimate_body_length(L,q.animal,q.environment,(q.width,q.height))
K1=json.load(open("runs/checking/hard-01-key.json"));sh=Image.new("RGB",(4*700,700))
for j,f in enumerate(("000","012","019","003")):
    i=K1[f]["image_id"];p=P[(P.image_id==i)&(P.keypoint=="redLED")].iloc[0];q=Q.loc[i];z=bl(q)*.7;c=Crop(p.x-z/2,p.y-z/2,z,700);im=c.render(Image.open(q.path)).convert("RGB");d=ImageDraw.Draw(im);d.ellipse([310,310,390,390],outline="lime",width=2);d.text((20,680),f,fill="cyan");sh.paste(im,(j*700,0))
sh.save("runs/checking/four.png")
H=I[I.split.str.startswith("test")|I.split.eq("val")].copy();w=P[P.keypoint.isin(["greenLED","redLED"])].groupby(["image_id","keypoint"]).size().unstack().notna();H=H.join(w,on="image_id");H[["greenLED","redLED"]]=H[["greenLED","redLED"]].fillna(False).astype(bool)
g=H.groupby("video");both=(g.greenLED.transform("mean")>.3)&(g.redLED.transform("mean")>.3)
R=pd.read_parquet("runs/drafting/reflect.parquet").set_index("image_id").s;H["s"]=H.image_id.map(R).fillna(0)
H["kind"]=np.where(H.s>.3,"reflection",np.where(both&~(H.greenLED&H.redLED),"led_missing",""))
used={k["image_id"] for k in K1.values()};H=H[(H.kind!="")&~H.image_id.isin(used)&H.image_id.isin(P.image_id)].sample(frac=1,random_state=7)
seen={};out=[];n={}
for q in H.itertuples():
    t=n.setdefault((q.kind,"all"),0);a=n.get((q.kind,q.animal),0);v=n.get((q.kind,q.video),0)
    if t>=65 or a>=11 or v>=4:continue
    pts=P[P.image_id==q.image_id][["x","y"]].to_numpy();m=pts.mean(0);z=bl(q);th=np.asarray(Crop(m[0]-z/2,m[1]-z/2,z,32).render(Image.open(q.path)).convert("L")).astype(float);full=np.asarray(Image.open(q.path).convert("L").resize((64,64))).astype(float)
    if any(np.abs(full-f).mean()<3 and np.hypot(*(m-mm))<.15*z for f,mm in seen.get(q.video,[])):continue
    seen.setdefault(q.video,[]).append((full,m));out.append(q)
    for k in("all",q.animal,q.video):n[(q.kind,k)]=n.get((q.kind,k),0)+1
T=pd.DataFrame(out).sample(frac=1,random_state=1).reset_index(drop=True);print(len(T));print(T.groupby(["kind","environment","animal"]).size().to_string())
rng=np.random.default_rng(11);K={};D=Path(S:="runs/scratch/hard2")/"crops";D.mkdir(parents=True,exist_ok=True)
for j,q in T.iterrows():
    f=f"{200+j}";c=choose_crop(P[P.image_id==q.image_id][["x","y"]].to_numpy(),bl(q)*1.35,rng);c.render(Image.open(q.path)).save(D/f"{f}.png");K[f]=dict(image_id=q.image_id,guess=q.kind,animal=q.animal,environment=q.environment,split=q.split,x=c.x,y=c.y,side=c.side,size=c.size)
json.dump(K,open("runs/checking/hard-02-key.json","w"),indent=1)
