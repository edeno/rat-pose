import sys,json,re,numpy as np,pandas as pd
from PIL import Image,ImageDraw
from rat_pose.drafting import Crop,parse_draft
from rat_pose.coco import body_lengths,estimate_body_length
B="runs/scratch/draft/out/";key=json.load(open("runs/drafting/key.json"));I=pd.read_parquet("data/images.parquet").set_index("image_id");P=pd.read_parquet("data/points.parquet");L=body_lengths(I.reset_index(),P)
D=[];P=P[~P.keypoint.str.startswith("hindlimb")]
for n in sys.argv[1:]:
    t=open(B+n+".json").read();C={f:Crop(key[f]["x"],key[f]["y"],key[f]["side"],key[f]["size"]) for f in json.loads(t)["frames"]};D.append(parse_draft(t,C))
d=pd.concat(D).rename(columns={"image_id":"frame"});d["image_id"]=d.frame.map(lambda f:key[f]["image_id"])
h=P[["image_id","keypoint","x","y"]].merge(d,on=["image_id","keypoint"],suffixes=("_h",""));q=I.loc[h.image_id];h["len"]=[estimate_body_length(L,a,e,(w,z)) for a,e,w,z in zip(q.animal,q.environment,q.width,q.height)]
h["animal"]=q.animal.values;h["env"]=q.environment.values;h["err"]=np.hypot(h.x-h.x_h,h.y-h.y_h)/h.len;h["ok"]=h.err<=.1
g=h.groupby("keypoint");pl=h[h.state=="placed"]
print(pd.DataFrame(dict(human=g.size(),hidden=g.state.apply(lambda s:(s=="hidden").sum()),ok_of_placed=pl.groupby("keypoint").ok.mean(),within15=pl.groupby("keypoint").err.apply(lambda e:(e<=.15).mean()),median=pl.groupby("keypoint").err.median(),worst=pl.groupby("keypoint").err.max())).round(2).sort_values("ok_of_placed",ascending=False).to_string())
s=[]
for f,a in pl.pivot_table(index="frame",columns="keypoint",values=["x","y","x_h","y_h"]).iterrows():
    for x in("ear","hindJoint","hindlimb","forelimb"):
        try:v=[np.array([a[c,x+k] for c in("x","y")]) for k in"LR"];w=[np.array([a[c,x+k] for c in("x_h","y_h")]) for k in"LR"]
        except KeyError:continue
        z=sum(np.linalg.norm(v[i]-w[i]) for i in(0,1));y=sum(np.linalg.norm(v[i]-w[1-i]) for i in(0,1))
        if np.isfinite(z) and y<z:s.append((f,x))
print("left/right swapped:",s);b=pd.cut(pl.confidence,[0,.5,.7,.9,1]);print(pl.groupby(b,observed=True).agg(n=("ok","size"),conf=("confidence","mean"),ok=("ok","mean")).round(2).to_string())
N=h.copy();N["miss"]=~N.ok
print("flag placed below / share flagged / errors caught / right among unflagged")
for c in(.5,.6,.7,.8,.9):
    k=pl.confidence<c;print(c,round(k.mean(),2),round((k&~pl.ok).sum()/(~pl.ok).sum(),2),round(pl.ok[~k].mean(),3))
print("by env",pl.groupby("env",dropna=False).ok.agg(["size","mean"]).round(2).to_string());print("all placed",len(pl),round(pl.ok.mean(),3),"missed >.25:",(pl.err>.25).sum());print(pl[pl.err>.2][["frame","animal","keypoint","err","confidence"]].round(2).to_string())
u=pl.assign(e2=pl.ok.astype(float));r=np.random.default_rng(0);fr=u.frame.unique();Z=[]
for _ in range(1000):
    z=pd.concat([u[["frame","keypoint","e2"]].set_index("frame").loc[r.choice(fr,len(fr))]]);Z.append(z.groupby("keypoint").e2.mean())
Z=pd.DataFrame(Z);print("95% interval");print(Z.quantile([.025,.975]).T.round(2).to_string())
bias=pl.assign(dx=pl.x-pl.x_h,dy=pl.y-pl.y_h);h.to_parquet("runs/drafting/scored.parquet")
W=420;F=pl.groupby("frame").err.mean().sort_values(ascending=False).index[:10];sh=Image.new("RGB",(5*W,2*W))
for j,f in enumerate(F):
    im=Image.open(f"runs/drafting/crops/{f}.png").resize((W-3,W-3));e=ImageDraw.Draw(im);c=key[f];k=Crop(c["x"],c["y"],c["side"],W-3);a=pl[pl.frame==f]
    for n,u,v in zip(a.keypoint,k.from_image(a[["x_h","y_h"]]),k.from_image(a[["x","y"]])):
        e.line([*u,*v],fill="white");e.ellipse([u[0]-4,u[1]-4,u[0]+4,u[1]+4],outline="lime",width=2);e.rectangle([v[0]-3,v[1]-3,v[0]+3,v[1]+3],outline="red",width=2);e.text((u[0]+6,u[1]-5),n,fill="lime")
    e.text((30,W-18),f"{f} {a.animal.iloc[0]} {a.env.iloc[0]}",fill="cyan");sh.paste(im,((j%5)*W,(j//5)*W))
sh.save("runs/drafting/worst.png")
