"""Do twice as many frames of our own help more? The test of score_added.py with 296.

    CUDA_VISIBLE_DEVICES=N uv run records/scripts/hard_500/score_added_again.py

Every frame is scored by models that got no added frames of its rat: none at all (two
seeds), about 80 or about 150 of other rats. Same counting as score_added.py. ``later``
frames were found and drafted with the model given 80, so compare 80 with 150 on the
``first`` 205 or on the points placed by hand.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from score_added import GROUPS, PLAIN, predict, share_right

from rat_pose.added import load_added
from rat_pose.coco import body_lengths
from rat_pose.metrics import score

DATA = Path("data-296-corrected")
HERE = Path(__file__).parent
WITH = {
    "80": ["added_without_a", "added_without_b"],
    "150": ["added296_without_a", "added296_without_b"],
}

if __name__ == "__main__":
    everything = pd.read_parquet(DATA / "images.parquet")
    points = pd.read_parquet(DATA / "points.parquet")
    lengths = body_lengths(everything, points)
    images = everything[everything.project_count == 0]
    by = load_added().set_index(["image_id", "keypoint"]).labeler_kind

    def scores(run):
        table = score(predict(run, images), points, images, lengths)
        table["by"] = pd.MultiIndex.from_frame(table[["image_id", "keypoint"]]).map(by)
        return table.sort_values(["image_id", "keypoint"], ignore_index=True)

    halves = (HERE / "halves-296.txt").read_text().splitlines()
    second = set(halves[1].split("#")[0].split())
    models = {f"none, seed {i}": scores(run) for i, run in enumerate(PLAIN)}
    for name, (without_a, without_b) in WITH.items():
        a, b = scores(without_a), scores(without_b)
        models[name] = b.where(b.animal.isin(second), a)
    base = models["none, seed 0"]
    for table in models.values():
        assert table[["image_id", "keypoint"]].equals(base[["image_id", "keypoint"]])
    old = pd.read_parquet("data-205/images.parquet")
    first = base.image_id.isin(old.image_id[old.project_count == 0])
    rows = []
    for frames, keep in {"all": first | True, "first": first, "later": ~first}.items():
        for group, names in GROUPS.items():
            for by_hand in (False, True):
                use = keep & (base.keypoint.isin(names) if names else True)
                if by_hand:  # no model drafted these, so they favour none
                    use &= base.by.isin(["claude", "human"])
                part = base[use].reset_index(drop=True)
                arrays = {
                    k: tuple(
                        t.loc[use, c].to_numpy(kind)
                        for c, kind in (
                            ("usable", bool),
                            ("wrong", bool),
                            ("confidence", float),
                        )
                    )
                    for k, t in models.items()
                }
                placed = part.placed.to_numpy(bool)

                def rates(index, arrays=arrays, placed=placed):
                    return {
                        k: share_right(*(a[index] for a in v))
                        / max(placed[index].sum(), 1)
                        for k, v in arrays.items()
                    }

                videos = list(part.groupby("video").indices.values())
                rng = np.random.default_rng(0)
                draws = pd.DataFrame(
                    [
                        rates(
                            np.concatenate(
                                [
                                    videos[i]
                                    for i in rng.integers(len(videos), size=len(videos))
                                ]
                            )
                        )
                        for _ in range(2000)
                    ]
                )
                none = draws[["none, seed 0", "none, seed 1"]].mean(axis=1)
                row = {"frames": frames, "points": group, "by hand": by_hand}
                row |= {"n": len(part), "recordings": len(videos)}
                row |= rates(slice(None))
                for name, gain in {
                    "80 over none": draws["80"] - none,
                    "150 over none": draws["150"] - none,
                    "150 over 80": draws["150"] - draws["80"],
                }.items():
                    row[f"{name}, low"], row[f"{name}, high"] = gain.quantile(
                        [0.025, 0.975]
                    )
                rows.append(row)
    table = pd.DataFrame(rows).round(3)
    table.to_csv(HERE / "score_added_again.csv", index=False)
    print(table.to_string(index=False))
