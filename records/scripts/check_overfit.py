import json,numpy as np,pandas as pd,torch
from pathlib import Path
from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
from deeplabcut.pose_estimation_pytorch.config import PoseConfig
from deeplabcut.pose_estimation_pytorch.task import Task
from rat_pose.keypoints import KEYPOINTS
F=Path("runs/shared/overfit20/pose");c=json.load(open(F/"annotations/train.json"));cfg=PoseConfig.from_yaml(F/"train/pytorch_config.yaml") if hasattr(PoseConfig,"from_yaml") else PoseConfig.from_any(F/"train/pytorch_config.yaml")
s=max((F/"train").glob("snapshot*.pt"),key=lambda p:p.stat().st_mtime);r=get_pose_inference_runner(cfg,snapshot_path=s,batch_size=8,device="cuda:0",max_individuals=1)
by={a["image_id"]:a for a in c["annotations"]};im=c["images"]
o=r.inference([(i["file_name"],{"bboxes":np.array([by[i["id"]]["bbox"]])}) for i in im]);R=[]
for i,p in zip(im,o):
    a=by[i["id"]];g=np.reshape(a["keypoints"],(-1,3));q=p["bodyparts"][0]
    for k,(x,y,v),(u,w,s_,*_) in zip(KEYPOINTS,g,q):R.append((i["id"],k,v,np.hypot(x-u,y-w) if v>0 else np.nan,s_,max(a["bbox"][2:])/256))
d=pd.DataFrame(R,columns="img kp vis err conf scale".split());p=d[d.vis>0];print("placed",len(p),"rmse",round(float(np.sqrt((p.err**2).mean())),2),"median",round(float(p.err.median()),2),"mean",round(float(p.err.mean()),2),"within3px",round(float((p.err<3).mean()),3));print(p.sort_values("err").tail(8).round(2).to_string());print("hidden conf max",d[d.vis==0].conf.max(),"n",(d.vis==0).sum())
t=p[p.kp=="tailBase"];print("tail bases",len(t));print(t.round(2).to_string())
from PIL import Image,ImageDraw
sh=Image.new("RGB",(1500,500))
for j,n in enumerate((4,12,[x for x in t.img if x not in(4,12)][0])):
    i=[x for x in im if x["id"]==n][0];a=by[n];g=np.reshape(a["keypoints"],(-1,3));x,y,w,h=a["bbox"];m=Image.open(i["file_name"]).convert("RGB");dr=ImageDraw.Draw(m);dr.rectangle([x,y,x+w,y+h],outline="yellow")
    for k,(u,v,s_) in zip(KEYPOINTS,g):
        if s_>0:dr.ellipse([u-4,v-4,u+4,v+4],outline="red" if k=="tailBase" else "lime",width=2)
    z=max(w,h)*1.1;cx,cy=x+w/2,y+h/2;sh.paste(m.crop([int(cx-z/2),int(cy-z/2),int(cx+z/2),int(cy+z/2)]).resize((496,496)),(j*500,0));print(n,m.size,a["bbox"],a.get("box_source"),i["file_name"][-60:])
sh.save("runs/checking/ov.png")
