"""Choose the labelled frames for adapting a model to one new animal."""

from importlib.resources import files

import pandas as pd
import yaml


def load_adaptation_videos() -> dict[str, list[str]]:
    """Read the videos that supply frames for each animal."""
    path = files(__package__).joinpath("adaptation_sets.yaml")
    return yaml.safe_load(path.read_text())


def choose_frames(
    images: pd.DataFrame, videos: list[str], n: int, seed: int = 0
) -> list[str]:
    """Pick up to ``n`` image ids, taking turns between the videos.

    Smaller sets are contained in larger ones with the same seed.
    """
    missing = set(videos) - set(images.video)
    if missing:
        raise ValueError(f"videos not in the dataset: {sorted(missing)}")
    frames = images[images.video.isin(videos)].sort_values("image_id")
    frames = frames.sample(frac=1, random_state=seed)
    turn = frames.groupby("video").cumcount()
    order = frames.video.map({video: i for i, video in enumerate(videos)})
    ranked = frames.assign(turn=turn, order=order).sort_values(["turn", "order"])
    return ranked.image_id.head(n).tolist()


def test_frames(images: pd.DataFrame, animal: str, videos: list[str]) -> pd.DataFrame:
    """The animal's other videos, in the environments that supplied frames."""
    mine = images[images.animal == animal]
    shared = mine.all_videos.map(lambda names: bool(set(names) & set(videos)))
    same_rig = mine.environment.isin(mine.environment[mine.video.isin(videos)])
    return mine[same_rig & ~shared]
