import pandas as pd,numpy as np
from rat_pose.coco import body_lengths,estimate_body_length
from rat_pose.keypoints import canonical_name
I=pd.read_parquet("data/images.parquet");P=pd.read_parquet("data/points.parquet");S=pd.read_parquet("data/sources.parquet")
L=body_lengths(I,P); I["length"]=[estimate_body_length(L,i.animal,i.environment,(i.width,i.height)) for i in I.itertuples()]
S["keypoint"]=S.source_keypoint.map({n:canonical_name(n) for n in S.source_keypoint.unique()})
s=S.dropna(subset=["keypoint","x","y"])[["image_id","keypoint","x","y","labeler","source_project"]].merge(I[["image_id","animal","view","length"]],on="image_id"); s=s[s["view"]=="top"]
print(s.labeler.value_counts().to_string())
for who in ("labeler","source_project"):
    a=s.drop_duplicates(["image_id","keypoint",who]); p=a.merge(a.drop(columns=["animal","view","length"]),on=["image_id","keypoint"],suffixes=("","_2")); p=p[p[who]<p[who+"_2"]]
    p=p.assign(px=np.hypot(p.x-p.x_2,p.y-p.y_2)); d=p[p.px>0.5]; d=d.assign(bl=d.px/d["length"])
    print(f"\npairs differing in {who}: {len(p)}, not copies: {len(d)}, images {d.image_id.nunique()}, animals {d.animal.nunique()}")
    print(d.groupby("keypoint").agg(n=("px","size"),images=("image_id","nunique"),animals=("animal","nunique"),px_med=("px","median"),bl_med=("bl","median"),bl_95=("bl",lambda v:v.quantile(.95)),within=("bl",lambda v:(v<=.1).mean()),over=("bl",lambda v:(v>.25).mean())).round(3).to_string())
    print(d.groupby([who,who+"_2"]).size().sort_values(ascending=False).head(8).to_string())
