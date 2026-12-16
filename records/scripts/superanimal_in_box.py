import pandas as pd,numpy as np
from deeplabcut.pose_estimation_pytorch import modelzoo
from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
from rat_pose.predict import to_table,SUPERANIMAL_NAMES
from rat_pose.coco import *
from rat_pose.metrics import *
from PIL import Image,ImageDraw
I=pd.read_parquet("data/images.parquet");P=pd.read_parquet("data/points.parquet");L=body_lengths(I,P)
I=I[I.split.isin(["val","test_new_animal","test_new_rig"])&I.image_id.isin(P[P.keypoint=="tailBase"].image_id)].groupby(["animal","environment"],group_keys=False).sample(40,random_state=0,replace=False) if False else I[I.split.isin(["val","test_new_animal","test_new_rig"])&I.image_id.isin(P[P.keypoint=="tailBase"].image_id)].groupby(["animal","environment"],group_keys=False).apply(lambda d:d.sample(min(40,len(d)),random_state=0))
g=dict(iter(P.groupby("image_id"))); box=[]
for q in I.itertuples():
    l=g[q.image_id]; box.append(make_box(l[["x","y"]].to_numpy(),(q.width,q.height),estimate_body_length(L,q.animal,q.environment,(q.width,q.height)),head_only=False))
c=modelzoo.load_super_animal_config(super_animal="superanimal_topviewmouse",model_name="hrnet_w32",detector_name="fasterrcnn_resnet50_fpn_v2",max_individuals=1,device="cuda:0")
r=get_pose_inference_runner(model_config=c,snapshot_path=modelzoo.get_super_animal_snapshot_path("superanimal_topviewmouse","hrnet_w32"),device="cuda:0",max_individuals=1)
out=r.inference([(p,{"bboxes":np.array([b]),"bbox_scores":np.array([1.0])}) for p,b in zip(I.path,box)])
T=to_table(dict(zip(I.path,out)),dict(zip(I.path,I.image_id)),list(c["metadata"]["bodyparts"]),"sa_given_box");T["keypoint"]=T.keypoint.map(SUPERANIMAL_NAMES);T=T.dropna(subset="keypoint")
z=score(T,P,I,L); print(len(I),"frames")
for k,d in z.groupby("keypoint"):
    a=rates(d,-np.inf); print(k,len(d),"usable@1%wrong",round(match_rate_at_wrong(d).usable,3),"| ignoring confidence within .10",round(a.usable.mean(),3),"over .25",round(a.wrong.mean(),3))
W=330;sh=Image.new("RGB",(6*W,4*W))
for j,q in enumerate(I.groupby(["animal","environment"],group_keys=False).head(1).head(24).itertuples()):
    b=box[list(I.image_id).index(q.image_id)];im=Image.open(q.path).convert("RGB").crop((int(b[0]),int(b[1]),int(b[0]+b[2]),int(b[1]+b[3])));v=np.asarray(im).astype(float);v=np.clip(v/max(np.percentile(v,99.5),1),0,1)**.6*255;k=(W-4)/max(im.size);im=Image.fromarray(v.astype(np.uint8)).resize((max(1,int(im.width*k)),max(1,int(im.height*k))));d=ImageDraw.Draw(im)
    for t in T[T.image_id==q.image_id].itertuples(): x,y=(t.x-b[0])*k,(t.y-b[1])*k; d.ellipse([x-5,y-5,x+5,y+5],outline="red",width=2); d.text((x+6,y-6),f"{t.keypoint} {t.confidence:.2f}",fill="yellow")
    for t in g[q.image_id].itertuples():
        if t.keypoint in("tailBase","nose","earL","earR"): x,y=(t.x-b[0])*k,(t.y-b[1])*k; d.ellipse([x-4,y-4,x+4,y+4],outline="lime",width=2)
    d.text((3,3),f"{q.animal} {q.environment}",fill="cyan"); sh.paste(im,((j%6)*W,(j//6)*W))
sh.save("runs/superanimal/given_box.png")
