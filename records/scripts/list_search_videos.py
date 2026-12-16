"""List videos of training rats, outside the test rigs, that can be searched for hard frames."""
import os,re,pandas as pd
from pathlib import Path
from rat_pose.lab import lab_settings
from rat_pose.metadata import parse_video,environment_lookup
from rat_pose.splits import load_split_config
c=load_split_config();i=pd.read_parquet('data/images.parquet')
env=environment_lookup(pd.read_parquet('data/epochs.parquet'))
train=set(i.animal[i.split=='train']);test=set(i.animal[i.split.str.startswith('test')])
labelled={v for a in i.all_videos for v in a}
rows=[]
for d in lab_settings()['project_videos']:
    for f in os.scandir(d):
        if not f.name.lower().endswith(('.mp4','.avi')): continue
        k=parse_video(f.name)
        if k: rows.append(dict(path=f.path,name=f.name,animal=k[1],key=f'{k[0]}_{k[1]}_{k[2]}',environment=env.get(k),mb=f.stat().st_size/1e6))
v=pd.DataFrame(rows).drop_duplicates('name');print('parsed',len(v),'distinct keys',v.key.nunique())
v['labelled']=v.key.isin(labelled)
no=set(c['test_new_animal'])|set(c['val'])|set(c['excluded'])
ok=v[v.animal.isin(train)&~v.animal.isin(no)&~v.environment.isin(c['test_new_rig'])]
unknown_span=ok[ok.environment.isna()&ok.animal.isin(test)]
print('from training rats',len(ok),'of which rig unknown and rat also in test',len(unknown_span))
ok=ok.drop(unknown_span.index)
print(ok.groupby(ok.environment.fillna('?')).agg(videos=('key','size'),rats=('animal','nunique'),labelled=('labelled','sum'),gb=('mb',lambda s:round(s.sum()/1e3))))
print('rats',ok.animal.nunique(),'of',len(train),'missing',sorted(train-set(ok.animal)))
ok.to_parquet('runs/candidates/videos.parquet')
