import json,numpy as np,pandas as pd
from PIL import Image,ImageDraw
from rat_pose.drafting import Crop,parse_draft
from rat_pose.coco import body_lengths,estimate_body_length
K=json.load(open("runs/checking/hard-02-key.json"));F={};G={}
for b in "abc":
    d=json.load(open(f"runs/checking/hard-02-{b}.json"));assert not set(F)&set(d["frames"]);F|=d["frames"];G|=d["tags"]
C={f:Crop(k["x"],k["y"],k["side"],k["size"]) for f,k in K.items()};D=parse_draft(json.dumps({"frames":F}),C);assert len(D)==260
I=pd.read_parquet("data/images.parquet");P=pd.read_parquet("data/points.parquet");L=body_lengths(I,P);Q=I.set_index("image_id")
D["frame"]=D.image_id;D["image_id"]=D.frame.map(lambda f:K[f]["image_id"]);m=D.merge(P[["image_id","keypoint","x","y"]],on=["image_id","keypoint"],how="left",suffixes=("","_h"),validate="1:1")
m["len"]=[estimate_body_length(L,Q.animal[i],Q.environment[i],(Q.width[i],Q.height[i])) for i in m.image_id];m["err"]=np.hypot(m.x-m.x_h,m.y-m.y_h)/m.len;m["env"]=m.frame.map(lambda f:K[f]["environment"]);m["animal"]=m.frame.map(lambda f:K[f]["animal"])
p=m.state=="placed";h=m.x_h.notna();m["case"]=np.select([p&h&(m.err<=.1),p&h,~p&~h,~p&h],["agree placed","apart","agree hidden","I hid, they placed"],"I placed, they left blank")
print(pd.crosstab(m.keypoint,m.case).to_string());print(pd.crosstab(m.env,m.case).to_string());print(m.groupby(["case",m.confidence<.7]).size().unstack().to_string())
x=m[~m.case.str.startswith("agree")];print("frames with a conflict",x.frame.nunique());print(x[["frame","animal","keypoint","case","err","confidence"]].round(2).to_string(index=False))
t=pd.DataFrame([(f,K[f]["animal"],K[f]["environment"],g) for f,v in G.items() for g in v],columns="f a e t".split());print(t.groupby("t").agg(n=("f","size"),animals=("a","nunique"),rigs=("e","nunique")).to_string())
m.to_parquet("runs/checking/hard-02-compare.parquet")
fr=sorted(x.frame.unique());W=420
for s in range(0,len(fr),20):
    sh=Image.new("RGB",(5*W,4*W))
    for j,f in enumerate(fr[s:s+20]):
        g=m[m.frame==f];q=Q.loc[g.image_id.iloc[0]];a=np.r_[g[["x","y"]].to_numpy(),g[["x_h","y_h"]].to_numpy()];c=np.nanmean(a,0);z=max(g.len.iloc[0]*.8,np.nanmax(np.abs(a-c))*2.6);k=Crop(c[0]-z/2,c[1]-z/2,z,W-4);im=k.render(Image.open(q.path)).convert("RGB");d=ImageDraw.Draw(im)
        for r in g.itertuples():
            o="lime" if r.keypoint[0]=="g" else "red"
            if np.isfinite(r.x):u,v=k.from_image([[r.x,r.y]])[0];d.ellipse([u-13,v-13,u+13,v+13],outline=o,width=2)
            if np.isfinite(r.x_h):u,v=k.from_image([[r.x_h,r.y_h]])[0];d.rectangle([u-18,v-18,u+18,v+18],outline=o,width=1)
        d.text((20,W-18),f"{f} {q.animal}",fill="cyan");sh.paste(im,((j%5)*W,(j//5)*W))
    sh.save(f"runs/checking/conflict{s//20}.png")
