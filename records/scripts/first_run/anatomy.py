"""Left/right consistency and head direction error on labels and predictions."""

import sys

import numpy as np
import pandas as pd

images = pd.read_parquet("data/images.parquet").set_index("image_id")
points = pd.read_parquet("data/points.parquet")
points = points[points.state == "placed"]
PAIRS = [("hindJointL", "hindJointR"), ("earL", "earR")]


def wide(table):
    """Return x and y tables, image by keypoint, with the LED midpoint added."""
    x, y = (table.pivot(index="image_id", columns="keypoint", values=v) for v in "xy")
    for t in (x, y):
        t["led"] = t[["greenLED", "redLED"]].mean(axis=1)  # one LED is enough
    return x, y


def side(x, y, left, right):
    """+1 when right is clockwise of forward (tail base to LEDs), -1 when reversed."""
    fx, fy = x.led - x.tailBase, y.led - y.tailBase
    dx, dy = x[right] - x[left], y[right] - y[left]
    return ((fx * dy - fy * dx) / np.hypot(fx, fy) / np.hypot(dx, dy)).dropna()


def direction(x, y):
    """Angle of the red to green LED line, in degrees."""
    return np.degrees(np.arctan2(y.greenLED - y.redLED, x.greenLED - x.redLED))


if __name__ == "__main__":
    lx, ly = wide(points)
    flagged = []
    for left, right in PAIRS:
        s = side(lx, ly, left, right)
        flagged += [(k, left[:-1], v) for k, v in s[s < -0.5].items()]
    flagged = pd.DataFrame(flagged, columns=["image_id", "pair", "side"])
    flagged = flagged.join(images[["split", "animal", "path"]], on="image_id")
    flagged.to_csv("runs/reversed_labels.csv", index=False)
    print(flagged.drop(columns="path").to_string())
    for name in sys.argv[1:]:
        p = pd.read_parquet(f"runs/shared/{name}/predictions.parquet")
        px, py = wide(p)
        cx = p.pivot(index="image_id", columns="keypoint", values="confidence")
        print("==", name, len(px))
        for left, right in PAIRS:
            s = side(px, py, left, right)
            sure = cx.loc[s.index, [left, right, "tailBase"]].min(axis=1) >= 0.6
            print(left[:-1], "sure", sure.sum(), "reversed", (s[sure] < -0.5).sum())
        both = lx.index.intersection(px.index)
        gap = np.hypot(lx.greenLED - lx.redLED, ly.greenLED - ly.redLED).loc[both]
        e = direction(px, py).loc[both] - direction(lx, ly).loc[both]
        e = ((e + 180) % 360 - 180).abs()
        sure = cx.loc[both, ["greenLED", "redLED"]].min(axis=1) >= 0.6
        for label, keep in (("all", e.notna()), ("sure", e.notna() & sure)):
            d = e[keep]
            q = d.quantile([0.5, 0.9, 0.95]).round(1).tolist()
            print(f"direction {label}: n {len(d)} median/90/95% {q}", end=" ")
            print(f">30 deg {(d > 30).sum()} >150 deg {(d > 150).sum()}")
        d = e[e.notna() & sure]
        print(d.groupby(images.animal).agg(["size", "median"]).round(1).to_string())
        print(
            "LED gap px",
            gap.groupby(images.animal).median().dropna().round(1).to_dict(),
        )
        mid = np.hypot(px.led - lx.led, py.led - ly.led).loc[both]
        print(
            "LED midpoint px median",
            round(mid.median(), 2),
            "95%",
            round(mid.quantile(0.95), 2),
        )
