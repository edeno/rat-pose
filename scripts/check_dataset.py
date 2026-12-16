"""Compare the built dataset with the one our results come from, image by image.

    uv run scripts/check_dataset.py            # compare data/ with the list in records/
    uv run scripts/check_dataset.py --write    # replace that list

Images are known by the MD5 of their file, and their labels by the MD5 of the sorted
names and positions. So this finds labels that the lab added, moved or removed since.
"""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

LIST = Path("records/dataset-images.csv")


def list_images(images: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """One row per image: its origin, its split and a checksum of its labels."""
    points = points.sort_values(["image_id", "keypoint"])
    text = points.keypoint + "," + points.x.round(2).astype(str)
    text += "," + points.y.round(2).astype(str) + "," + points.state
    labels = text.groupby(points.image_id).agg(
        points="size",
        labels_md5=lambda t: hashlib.md5(";".join(t).encode()).hexdigest(),
    )
    table = images[["image_id", "animal", "video", "environment", "split"]]
    return table.join(labels, on="image_id").sort_values("image_id", ignore_index=True)


def compare(ours: pd.DataFrame, theirs: pd.DataFrame) -> dict[str, int]:
    """Count images added, removed, relabelled or moved to another split."""
    both = ours.merge(theirs, on="image_id", suffixes=("", "_then"))
    return {
        "same image and labels": int((both.labels_md5 == both.labels_md5_then).sum()),
        "labels changed": int((both.labels_md5 != both.labels_md5_then).sum()),
        "split changed": int((both.split != both.split_then).sum()),
        "only in this build": int((~ours.image_id.isin(theirs.image_id)).sum()),
        "missing from this build": int((~theirs.image_id.isin(ours.image_id)).sum()),
    }


def main() -> None:
    """Compare ``data/`` with the list, or write the list."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--write", action="store_true", help="replace the list")
    args = parser.parse_args()
    now = list_images(
        pd.read_parquet(args.data / "images.parquet"),
        pd.read_parquet(args.data / "points.parquet"),
    )
    if args.write:
        now.to_csv(LIST, index=False)
        print(f"wrote {len(now)} images to {LIST}")
        return
    for what, count in compare(now, pd.read_csv(LIST)).items():
        print(f"{count:6} {what}")


if __name__ == "__main__":
    main()
