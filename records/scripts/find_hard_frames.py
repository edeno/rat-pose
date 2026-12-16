import pandas as pd,numpy as np
from multiprocessing import Pool
from scipy import ndimage as nd
from PIL import Image,ImageDraw
from rat_pose.drafting import Crop
from rat_pose.coco import body_lengths,estimate_body_length
I=pd.read_parquet("data/images.parquet");P=pd.read_parquet("data/points.parquet");L=body_lengths(I,P)
H=I[I.split.str.startswith("test")|I.split.eq("val")].copy();w=P[P.keypoint.isin(["greenLED","redLED"])].pivot_table(index="image_id",columns="keypoint",values=["x","y"]);w.columns=[f"{a}_{b[0]}" for a,b in w.columns]
H=H.merge(w,left_on="image_id",right_index=True,how="left");H["len"]=[estimate_body_length(L,q.animal,q.environment,(q.width,q.height)) for q in H.itertuples()]
v=H.groupby("video");H["both"]=v.x_g.transform(lambda s:s.notna().mean()).gt(.3)&v.x_r.transform(lambda s:s.notna().mean()).gt(.3)
def second(t):
    "brightest coloured blob away from both LED labels, relative to the LED's own"
    i,p,xg,yg,xr,yr,l=t;a=np.asarray(Image.open(p).convert("RGB")).astype(float);r=a[...,0]-np.maximum(a[...,1],a[...,2]);g=np.minimum(a[...,1],a[...,2])-a[...,0];yy,xx=np.mgrid[:a.shape[0],:a.shape[1]];near=np.minimum(np.hypot(xx-xg,yy-yg),np.hypot(xx-xr,yy-yr));ring=(near>.2*l)&(near<1.5*l);o=[]
    for c in(r,g):
        c=nd.uniform_filter(c,max(3,int(l*.03)));own=c[near<.12*l].max();b=np.where(ring,c,-1);k=b.argmax();o+=[b.flat[k]/max(own,15),xx.flat[k],yy.flat[k]]
    return (i,*o)
if __name__=="__main__":
    B=H.dropna(subset=["x_g","x_r"])
    with Pool(24) as p:o=p.map(second,list(B[["image_id","path","x_g","y_g","x_r","y_r","len"]].itertuples(index=False,name=None)),chunksize=20)
    R=pd.DataFrame(o,columns="image_id r rx ry g gx gy".split()).merge(B,on="image_id");R["s"]=np.minimum(R.r,R.g);R.to_parquet("runs/drafting/reflect.parquet")
    print("both colours elsewhere >.3 of LED:",(R.s>.3).sum());print(R[R.s>.3].groupby(["environment","animal"]).size().to_string())
    M=H[H.both&(H.x_g.isna()|H.x_r.isna())];print("LED missing though labelled elsewhere in recording:",len(M));print(M.groupby(["environment","animal"]).size().to_string())
    def sheet(T,f,marks):
        W=230;sh=Image.new("RGB",(10*W,6*W))
        for j,q in enumerate(T.itertuples()):
            pts=P[P.image_id==q.image_id][["x","y"]].to_numpy();c=pts.mean(0) if np.isnan(q.x_g) and np.isnan(q.x_r) else np.array([np.nanmean([q.x_g,q.x_r]),np.nanmean([q.y_g,q.y_r])]);z=q.len*(2.0 if marks else 1.1);k=Crop(c[0]-z/2,c[1]-z/2,z,W-3);im=k.render(Image.open(q.path));d=ImageDraw.Draw(im)
            for x,y,o in((q.x_g,q.y_g,"lime"),(q.x_r,q.y_r,"red")):
                if np.isfinite(x):x,y=k.from_image([[x,y]])[0];d.ellipse([x-7,y-7,x+7,y+7],outline=o)
            d.text((18,W-16),f"{j} {q.animal}",fill="cyan");sh.paste(im,((j%10)*W,(j//10)*W))
        sh.save(f);T[["image_id","animal","environment","video"]].reset_index(drop=True).to_csv(f[:-3]+"csv")
    sp=lambda T,n,m:T.sample(frac=1,random_state=0).pipe(lambda x:x[x.groupby("video").cumcount()<m]).pipe(lambda x:x[x.groupby("animal").cumcount()<10]).head(n)
    sheet(sp(R[R.s>.3],60,4),"runs/drafting/ref.png",1);sheet(sp(M[M.animal!="toby"],60,3),"runs/drafting/miss.png",0)
