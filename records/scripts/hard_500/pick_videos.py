"""Choose whole recordings of training rats to search for hard moments.

One per rat and kind of place, at random. Writes ``runs/mining/videos.csv``.
"""

import re
from pathlib import Path

import pandas as pd

from rat_pose.lab import lab_settings

KINDS = {
    "fork-maze": "fork",
    "haight-left": "haight",
    "haight-right": "haight",
    "sleep-box": "sleep",
}
SLEEP = 8  # enough sleep boxes; runs matter more
images = pd.read_parquet("data/images.parquet")
other = set(images.video[images.split != "train"])
train = images[(images.split == "train") & ~images.video.isin(other)]
files = {}
for p in Path(lab_settings()["videos"]).glob("*.1.h264"):
    m = re.match(r"(\d{8})_([A-Za-z0-9]+)_(\d+)_", p.name)
    if m:
        files.setdefault(f"{m[1]}_{m[2].lower()}_{int(m[3])}", []).append(str(p))
v = train.drop_duplicates("video")[["video", "animal", "environment"]]
v = v.assign(kind=v.environment.map(KINDS).fillna("other"), file=v.video.map(files))
print(
    "videos",
    len(v),
    "found",
    v.file.notna().sum(),
    "more than one file",
    (v.file.str.len() > 1).sum(),
)
v = v[v.file.str.len() == 1].assign(file=lambda t: t.file.str[0])
pick = v.sample(frac=1, random_state=0).drop_duplicates(["animal", "kind"])
sleep = pick[pick.kind == "sleep"].head(SLEEP)
pick = pd.concat([pick[pick.kind != "sleep"], sleep]).sort_values(["kind", "animal"])
Path("runs/mining").mkdir(exist_ok=True)
pick.to_csv("runs/mining/videos.csv", index=False)
print(
    pick.groupby("kind")
    .animal.agg(["size", lambda a: " ".join(sorted(map(str, a)))])
    .to_string()
)
