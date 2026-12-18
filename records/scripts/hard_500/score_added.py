"""Do our own frames help? Scores the four test models on frames they were not given.

    CUDA_VISIBLE_DEVICES=N uv run records/scripts/hard_500/score_added.py

``new`` asks the model that got no added frames of that rat. ``same rat`` asks the model
that did, on the frames of ``rear-03``, which were labelled after training began. A point is
right within 0.1 body length and wrong beyond 0.25, or when it is hidden. ``share right`` is
at the confidence where 5% of all points are wrong. Points count equally, unlike the rates
of rat_pose.metrics, because most rats have few of these frames. Ranges are 95% of 2,000
draws of recordings.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.added import load_added
from rat_pose.coco import body_lengths
from rat_pose.metrics import score
from rat_pose.predict import run_shared

DATA, RUNS = Path("data-205"), Path("runs/shared")
FINDER = next((RUNS / "room/detector/train").glob("*-010.pt"))
PLAIN = ["added_none", "added_none_seed1"]
HALVES = ["added_without_a", "added_without_b"]
GROUPS = {
    "LEDs": ["redLED", "greenLED"],
    "tail base": ["tailBase"],
    "tail middle and tip": ["tailMid", "tailTip"],
    "hips": ["hindJointL", "hindJointR"],
    "all": None,
}


def predict(run, images):
    """This run's answers for our own frames, saved beside the run."""
    file = RUNS / run / "added.parquet"
    if not file.exists() or len(pd.read_parquet(file).image_id.unique()) < len(images):
        train = RUNS / run / "pose/train"
        last = next(train.glob("*-030.pt"))
        config = train / "pytorch_config.yaml"
        run_shared(images, config, last, FINDER, "cuda:0").to_parquet(file)
    return pd.read_parquet(file)


def share_right(usable, wrong, confidence, allowed=0.05):
    """Right answers out of the placed points, where ``allowed`` of all are wrong."""
    order = np.argsort(-confidence, kind="stable")
    fine = np.cumsum(wrong[order]) <= allowed * len(wrong)
    return usable[order][: fine.sum()].sum()


if __name__ == "__main__":
    everything = pd.read_parquet(DATA / "images.parquet")
    points = pd.read_parquet(DATA / "points.parquet")
    lengths = body_lengths(everything, points)
    images = everything[everything.project_count == 0]
    added = load_added()
    by = added.set_index(["image_id", "keypoint"]).labeler_kind
    scored = {}
    for run in PLAIN + HALVES:
        table = score(predict(run, images), points, images, lengths)
        table["by"] = pd.MultiIndex.from_frame(table[["image_id", "keypoint"]]).map(by)
        scored[run] = table.sort_values(["image_id", "keypoint"], ignore_index=True)
    halves = Path("runs/halves.txt").read_text().splitlines()
    left_out = [set(half.split("#")[0].split()) for half in halves]
    base = scored[PLAIN[0]]
    trained = pd.read_parquet("data-added/images.parquet")
    later = ~base.image_id.isin(trained.image_id[trained.project_count == 0])
    in_b = base.animal.isin(left_out[1])
    pick = lambda mask: scored[HALVES[1]].where(mask, scored[HALVES[0]])  # noqa: E731
    sets = {
        "new": (pd.Series(True, base.index), pick(in_b)),
        "same rat": (later & base.animal.isin(left_out[0] | left_out[1]), pick(~in_b)),
    }
    rows = []
    for which, (keep, ours) in sets.items():
        models = {"none": base, "none, seed 1": scored[PLAIN[1]], "with": ours}
        for group, names in GROUPS.items():
            for changed in (False, True):
                use = keep & (base.keypoint.isin(names) if names else True)
                if changed:  # labels that no model drafted, so they favour none
                    use &= base.by.isin(["claude", "human"])
                parts = {k: t[use].reset_index(drop=True) for k, t in models.items()}
                first = parts["none"]
                clusters = [
                    np.asarray(i) for i in first.groupby("video").indices.values()
                ]
                rng = np.random.default_rng(0)
                draws = [
                    np.concatenate(
                        [
                            clusters[i]
                            for i in rng.integers(len(clusters), size=len(clusters))
                        ]
                    )
                    for _ in range(2000)
                ]
                arrays = {
                    k: (
                        t.usable.to_numpy(bool),
                        t.wrong.to_numpy(bool),
                        t.confidence.to_numpy(float),
                    )
                    for k, t in parts.items()
                }
                placed = first.placed.to_numpy(bool)

                def rate(k, index=slice(None)):
                    return share_right(*(a[index] for a in arrays[k])) / max(
                        placed[index].sum(), 1
                    )

                gain = [
                    rate("with", d) - (rate("none", d) + rate("none, seed 1", d)) / 2
                    for d in draws
                ]
                rows.append(
                    {
                        "frames": which,
                        "points": group,
                        "only hand-placed": changed,
                        "n": len(first),
                        "recordings": len(clusters),
                        **{k: rate(k) for k in arrays},
                        "low": np.quantile(gain, 0.025),
                        "high": np.quantile(gain, 0.975),
                        **{
                            f"wrong at 0.6, {k}": int((a[1] & (a[2] > 0.6)).sum())
                            for k, a in arrays.items()
                        },
                    }
                )
    table = pd.DataFrame(rows).round(3)
    table.to_csv("records/scripts/hard_500/score_added.csv", index=False)
    print(table.to_string(index=False))
