import sys

sys.path.insert(0, "records/scripts/first_run")
from anatomy import *

x, y = wide(points)
L = (x.led - x.tailBase) ** 2 + (y.led - y.tailBase) ** 2
A = lambda k: (
    (
        (x[k] - x.tailBase) * (x.led - x.tailBase)
        + (y[k] - y.tailBase) * (y.led - y.tailBase)
    )
    / L
)
out = []


def rule(name, m):
    b = m[m].index
    print(name, len(b), images.loc[b].groupby(["split", "animal"]).size().to_dict())
    out.extend((k, name) for k in b)


for e in ("earL", "earR"):
    for h in ("hindJointL", "hindJointR"):
        rule(f"{e} behind {h}", (A(e) < A(h) - 0.1))
for e in ("nose", "hoodBase", "spine1"):
    rule(e + " at or behind tail base", A(e) < 0.1)
rule("spine1 behind spine2", A("spine1") < A("spine2") - 0.1)
rule("tail middle in front half", A("tailMid") > 0.6)
rule(
    "tail tip on LEDs",
    np.hypot(x.tailTip - x.led, y.tailTip - y.led) < 0.15 * np.sqrt(L),
)
import pandas as pd

o = pd.DataFrame(out, columns=["image_id", "rule"])
r = pd.read_csv("runs/reversed_labels.csv")
o["new"] = ~o.image_id.isin(r.image_id)
o = o.join(images[["split", "animal", "path"]], on="image_id")
o.to_csv("runs/order_labels.csv", index=False)
print("frames", o.image_id.nunique(), "new", o[o.new].image_id.nunique())
g = (
    o[o.new]
    .groupby("image_id")
    .agg(rule=("rule", "; ".join), split=("split", "first"), animal=("animal", "first"))
)
print(g.to_string())
