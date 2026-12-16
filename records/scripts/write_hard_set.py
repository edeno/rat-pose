import json,numpy as np,pandas as pd
from rat_pose.drafting import Crop,parse_draft
def crops(n):
    K=json.load(open(f"runs/checking/hard-{n}-key.json"));return K,{f:Crop(k["x"],k["y"],k["side"],k["size"]) for f,k in K.items()}
P=pd.read_parquet("data/points.parquet");led=["greenLED","redLED"];rows=[];tags=[]
K,C=crops("01");B=parse_draft(open("runs/checking/hard-01-checked.json").read(),C);old=P.set_index(["image_id","keypoint"])
for r in B[B.keypoint.isin(led)].itertuples():
    i=K[r.image_id]["image_id"];x,y,s,src=r.x,r.y,r.state,"checked"
    if r.keypoint=="redLED" and r.image_id in("000","012"):x,y=old.loc[(i,"redLED"),["x","y"]];s,src="placed","older"
    if r.keypoint=="redLED" and r.image_id in("003","019"):x=y=np.nan;s,src="unclear",""
    rows.append((i,r.keypoint,s,x,y,src))
G=json.load(open("runs/checking/hard-01-tags.json"));tags+=[(K[f]["image_id"],t) for f,v in G.items() for t in v]
K,_=crops("02");m=pd.read_parquet("runs/checking/hard-02-compare.parquet");D=json.load(open("runs/checking/hard-02-decisions.json"))
for r in m.itertuples():
    c=D.get(r.frame,{}).get(r.keypoint,"claude");src=c if r.keypoint in D.get(r.frame,{}) else "agreed"
    x,y,s={"claude":(r.x,r.y,r.state),"older":(r.x_h,r.y_h,"placed"),"not scored":(np.nan,np.nan,"unclear")}[c]
    rows.append((r.image_id,r.keypoint,s,x,y,"" if s=="unclear" else src))
for b in "abc":tags+=[(K[f]["image_id"],t) for f,v in json.load(open(f"runs/checking/hard-02-{b}.json"))["tags"].items() for t in v]
L=pd.DataFrame(rows,columns="image_id keypoint state x y source".split()).round(1).sort_values(["image_id","keypoint"]);T=pd.DataFrame(tags,columns=["image_id","tag"]).sort_values(["image_id","tag"])
I=pd.read_parquet("data/images.parquet").set_index("image_id");assert not L.duplicated(["image_id","keypoint"]).any() and not T.duplicated().any() and not I.split[L.image_id].eq("train").any()
print(len(L),L.state.value_counts().to_dict(),L.source.value_counts().to_dict(),T.tag.value_counts().to_dict());L.to_csv("src/rat_pose/hard_leds.csv",index=False);T.to_csv("src/rat_pose/hard_tags.csv",index=False)
