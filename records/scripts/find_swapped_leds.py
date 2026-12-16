import pandas as pd,numpy as np
from multiprocessing import Pool
from PIL import Image,ImageDraw
P=pd.read_parquet("data/points.parquet");I=pd.read_parquet("data/images.parquet").set_index("image_id")
w=P[P.keypoint.isin(["greenLED","redLED"])].pivot_table(index="image_id",columns="keypoint",values=["x","y"],aggfunc="first").dropna();w.columns=[f"{a}_{b}" for a,b in w.columns]
def red(a,x,y,r=5):
    h,W=a.shape[:2];x,y=int(round(x)),int(round(y));p=a[max(y-r,0):y+r+1,max(x-r,0):x+r+1].reshape(-1,3).astype(float)
    if not len(p):return np.nan
    p=p[p.max(1)>=np.percentile(p.max(1),50)];m=p.mean(0);return (m[0]-(m[1]+m[2])/2)/max(m.sum()/3,10)
def f(t):
    i,gx,rx,gy,ry=t;a=np.asarray(Image.open(I.path[i]).convert("RGB"));return i,red(a,gx,gy),red(a,rx,ry),np.hypot(gx-rx,gy-ry)
if __name__=="__main__":
    jobs=[(i,r.x_greenLED,r.x_redLED,r.y_greenLED,r.y_redLED) for i,r in w.iterrows()]
    with Pool(24) as p:o=p.map(f,jobs,chunksize=50)
    d=pd.DataFrame(o,columns=["image_id","at_green","at_red","dist"]).join(I[["animal","environment","video","split","path"]],on="image_id");d["diff"]=d.at_red-d.at_green;d.to_parquet("runs/led_colour.parquet")
    print(len(d),"frames with both; diff quantiles",d["diff"].quantile([.001,.01,.05,.5,.95]).round(2).to_dict())
    for c in(-.1,-.2,-.3,-.5):print("diff <",c,(d["diff"]<c).sum())
    s=d[d["diff"]<-.2];print(s.groupby(["split","animal","environment"]).size().sort_values(ascending=False).head(25).to_string())
    n=d.groupby("video")["diff"].agg(n="size",bad=lambda v:(v<-.2).sum());print(n[n.bad>0].assign(fr=lambda t:t.bad/t.n).sort_values("bad",ascending=False).head(12).round(2).to_string())
    u=s.sample(min(40,len(s)),random_state=0).sort_values("diff");W=230;sh=Image.new("RGB",(8*W,5*W))
    for j,q in enumerate(u.itertuples()):
        v=w.loc[q.image_id];cx,cy=(v.x_greenLED+v.x_redLED)/2,(v.y_greenLED+v.y_redLED)/2;R=q.dist/2+25;k=W/(2*R)
        im=Image.open(q.path).convert("RGB").crop((int(cx-R),int(cy-R),int(cx+R),int(cy+R))).resize((W-3,W-3));e=ImageDraw.Draw(im)
        for x,y,c in((v.x_greenLED,v.y_greenLED,"lime"),(v.x_redLED,v.y_redLED,"red")):x,y=(x-cx+R)*k,(y-cy+R)*k;e.ellipse([x-12,y-12,x+12,y+12],outline=c,width=2)
        e.text((2,2),f"{q.animal} {q.environment} {q.diff:.2f}",fill="yellow");sh.paste(im,((j%8)*W,(j//8)*W))
    sh.save("runs/swaps.png")
