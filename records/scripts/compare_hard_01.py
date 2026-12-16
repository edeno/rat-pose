import json,numpy as np,pandas as pd
from rat_pose.drafting import Crop,parse_draft
from rat_pose.coco import body_lengths,estimate_body_length
K=json.load(open("runs/checking/hard-01-key.json"));C={f:Crop(k["x"],k["y"],k["side"],k["size"]) for f,k in K.items()}
raw=json.load(open("runs/checking/hard-01-checked.json"));print("not accepted:",sorted(set(K)-set(raw["accepted"])))
A=parse_draft(open("runs/checking/hard-01-draft.json").read(),C);B=parse_draft(json.dumps(raw),C)
I=pd.read_parquet("data/images.parquet");P=pd.read_parquet("data/points.parquet");L=body_lengths(I,P);Q=I.set_index("image_id")
m=A.merge(B,on=["image_id","keypoint"],how="outer",suffixes=("_d","_e"),validate="1:1",indicator=True);print(m._merge.value_counts().to_dict());m["frame"]=m.image_id;m["image_id"]=m.frame.map(lambda f:K[f]["image_id"]);m=m.merge(P[["image_id","keypoint","x","y"]],on=["image_id","keypoint"],how="left",validate="1:1")
ln={i:estimate_body_length(L,Q.animal[i],Q.environment[i],(Q.width[i],Q.height[i])) for i in m.image_id.unique()};l=m.image_id.map(ln)
m["moved"]=np.hypot(m.x_d-m.x_e,m.y_d-m.y_e)/l;m["eh"]=np.hypot(m.x_e-m.x,m.y_e-m.y)/l;m["dh"]=np.hypot(m.x_d-m.x,m.y_d-m.y)/l
m["change"]=np.select([(m.state_d=="placed")&(m.state_e=="hidden"),(m.state_d=="hidden")&(m.state_e=="placed"),m.moved>.1,m.moved>1e-6],["draft placed, now hidden","draft hidden, now placed","moved >.1","moved a little"],"same")
print(pd.crosstab(m.keypoint,m.change).to_string());print(m.change.value_counts().to_dict())
print(m[m.change!="same"].sort_values(["frame","keypoint"])[["frame","keypoint","change","moved","confidence_d"]].round(2).to_string(index=False))
b=m[m.eh.notna()];print("you vs old label",len(b),(b.eh<=.1).mean().round(2),b.groupby("keypoint").eh.agg(["size","median",lambda s:(s<=.1).mean()]).round(2).to_string())
w=m[m.keypoint.str.endswith("LED")&m.frame.isin(["000","005","006","011","012","015","019","008"])];print(w[["frame","keypoint","state_d","state_e","moved","eh"]].round(2).to_string(index=False))
k=m[m.state_d=="placed"];k=k.assign(ok=(k.state_e=="placed")&(k.moved<=.1));print("draft right",k.ok.mean().round(3),len(k));print(k.groupby(pd.cut(k.confidence_d,[0,.5,.7,.8,.9,1])).ok.agg(["size","mean"]).round(2).to_string())
m.to_parquet("runs/checking/hard-01-result.parquet")
