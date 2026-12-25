"""Pick frames for people to label, and read their labels back."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from rat_pose.clip import COLORS, count_doubts
from rat_pose.keypoints import (
    KEYPOINTS,
    REDEFINED,
    RETIRED,
    STANDARD,
    name_points,
    unknown_names,
)
from rat_pose.recordings import files_beside, require_one_each, save_images, shares
from rat_pose.sources import parse_dlc_csv, read_project
from rat_pose.tracks import SURE

DRAFTED = "drafted.json"  # the points as the model drafted them, by video and picture
APART_SECONDS = 5  # between two frames picked for labelling
DRAFT_DIGITS = 2  # pixels to compare labels with their drafts


def choose_label_frames(
    doubts: pd.DataFrame, n_frames: int, fps: float, n: int, *, seed: int = 0
) -> list[int]:
    """Frames worth labelling: half from doubtful moments and half spread at random.

    Doubtful means that a ``CORE`` point is missing, filled or jumping. Frames are at
    least ``APART_SECONDS`` apart, so short videos may give fewer than ``n``.
    """
    rng = np.random.default_rng(seed)
    doubtful = count_doubts(doubts, n_frames) > 0
    apart = APART_SECONDS * fps
    chosen: list[int] = []
    for pool, wanted in (
        (np.flatnonzero(doubtful), n // 2),
        (np.arange(n_frames), n),
    ):
        for frame in rng.permutation(pool):
            if len(chosen) >= wanted:
                break
            if all(abs(frame - other) >= apart for other in chosen):
                chosen.append(int(frame))
    return sorted(chosen)


def pick_frames(tracked: list[Path], project: Path, n: int, *, seed: int = 0) -> int:
    """Make a DeepLabCut project with frames to label, drafted by the model.

    Parameters
    ----------
    tracked : list of Path
        The ``_summary.json`` files that ``track`` wrote.
    project : Path
        New folder. Labels are stored under the name "draft" until a person corrects
        them in DeepLabCut.
    n : int
        Number of frames over all videos together.

    Returns
    -------
    int
        Number of frames written.

    Raises
    ------
    ValueError
        Before anything is written: if a recording is gone, a video is given twice, or
        there are fewer frames than videos.
    """
    if n < len(tracked):
        raise ValueError(f"{n} frames are too few for {len(tracked)} videos")
    results = [json.loads(Path(file).read_text()) for file in tracked]
    require_one_each(results, "make a project for each, adapt takes several")
    project = Path(project).resolve()
    project.mkdir(parents=True)
    names = [k for k in KEYPOINTS if k in COLORS]
    total, videos, drafted = 0, {}, {}
    given = zip(tracked, results, shares(n, len(tracked)), strict=True)
    for i, (summary, details, share) in enumerate(given):
        files = files_beside(summary)
        doubts = pd.read_csv(files["doubts"])
        drafts = pd.read_hdf(files["filtered"]).droplevel("scorer", axis=1)
        frames = choose_label_frames(
            doubts, details["frames"], details["fps"], share, seed=seed + i
        )
        video = Path(details["video"])
        folder = project / "labeled-data" / video.stem
        folder.mkdir(parents=True)
        images = save_images(video, frames, folder)
        xy = drafts.loc[frames, pd.IndexSlice[names, ["x", "y"]]]
        table = pd.DataFrame(
            xy.to_numpy(),
            index=pd.MultiIndex.from_tuples(
                [("labeled-data", video.stem, image) for image in images]
            ),
            columns=pd.MultiIndex.from_product(
                [["draft"], names, ["x", "y"]], names=["scorer", "bodyparts", "coords"]
            ),
        )
        table.to_csv(folder / "CollectedData_draft.csv")
        table.to_hdf(folder / "CollectedData_draft.h5", key="df_with_missing", mode="w")
        labels = parse_dlc_csv(folder / "CollectedData_draft.csv")
        drafted[video.stem] = frame_points(labels)
        videos[str(video)] = {"crop": "0, 10000, 0, 10000"}
        total += len(frames)
    config = _project_config(project, names, videos, n)
    (project / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (project / DRAFTED).write_text(json.dumps(drafted))
    return total


def _project_config(project: Path, names: list[str], videos: dict, n: int) -> dict:
    """The settings that DeepLabCut needs to open a project for labelling."""
    return {
        "Task": project.name,
        "scorer": "draft",
        "date": "",
        "multianimalproject": False,
        "identity": None,
        "project_path": str(project),
        "engine": "pytorch",
        "video_sets": videos,
        "bodyparts": names,
        "start": 0,
        "stop": 1,
        "numframes2pick": n,
        "skeleton": [],
        "skeleton_color": "black",
        "pcutoff": SURE,
        "dotsize": 6,
        "alphavalue": 0.7,
        "colormap": "rainbow",
        "TrainingFraction": [0.95],
        "iteration": 0,
        "default_net_type": "resnet_50",
        "default_augmenter": "default",
        "snapshotindex": -1,
        "batch_size": 8,
    }


def frame_points(labels: pd.DataFrame) -> dict[str, dict[str, list[float]]]:
    """x and y of each point of one video, by picture, rounded to compare them.

    ``labels`` has the columns of ``rat_pose.sources.parse_dlc_csv``.
    """
    frames: dict[str, dict[str, list[float]]] = {}
    columns = ["image_name", "source_keypoint", "x", "y"]
    for picture, name, *xy in labels[columns].itertuples(index=False):
        place = [round(value, DRAFT_DIGITS) for value in xy]
        frames.setdefault(picture, {})[name] = place
    return frames


def as_drafted(project: Path, labels: pd.DataFrame) -> tuple[set, list[str]]:
    """Which frames still have exactly the points that ``pick_frames`` drafted.

    Returns
    -------
    frames : set of tuple
        Video and picture of each such frame.
    videos : list of str
        Videos in which nothing at all was changed.
    """
    file = project / DRAFTED
    drafts = json.loads(file.read_text()) if file.exists() else {}
    now = {video: frame_points(rows) for video, rows in labels.groupby("folder")}
    same = {
        (video, picture)
        for video, pictures in drafts.items()
        for picture, points in pictures.items()
        if now.get(video, {}).get(picture) == points
    }
    return same, [video for video in drafts if now.get(video) == drafts[video]]


def read_labels(
    projects: list[Path], animal: str, *, checked: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the labels of one animal from DeepLabCut projects.

    Parameters
    ----------
    checked : bool
        Somebody looked at the drafts, so a video in which none was changed is fine.

    Returns
    -------
    images, points : pd.DataFrame
        With the columns that ``rat_pose.coco.to_coco`` needs. ``as_drafted`` of
        ``images`` marks frames that are still exactly as the model drafted them, and
        ``ours`` of ``points`` the labels in projects that ``pick_frames`` made.

    Raises
    ------
    ValueError
        If drafts were not checked, or if a label could not be used, because a person's
        work should not be dropped without a word.
    """
    sources = []
    for project in (Path(p).resolve() for p in projects):
        table, problems = read_project(project)
        if len(problems):
            raise ValueError(f"cannot use every label:\n{problems.to_string()}")
        if table.empty:
            raise ValueError(f"no labels in {project}")
        for folder, people in table.groupby("folder").labeler.unique().items():
            if len(people) > 1:
                raise ValueError(
                    f"{project / 'labeled-data' / folder} has the labels of "
                    f"{', '.join(people)}: keep one of the CollectedData files"
                )
        same, untouched = as_drafted(project, table)
        if untouched and not checked:
            raise ValueError(
                f"the labels of {untouched} in {project} are still exactly as the "
                "model drafted them. Correct and save them in DeepLabCut, or delete "
                "their folders. If you looked at them and nothing had to move, add "
                "--checked"
            )
        frames = zip(table.folder, table.image_name, strict=True)
        table["as_drafted"] = [frame in same for frame in frames]
        table["ours"] = (project / DRAFTED).exists()
        sources.append(table)
    table = pd.concat(sources, ignore_index=True)
    if unknown := unknown_names(table.source_keypoint):
        raise ValueError(
            f"no such points: {unknown}. Rename them in the project to one of: "
            f"{', '.join(STANDARD)}"
        )
    table = name_points(table)
    twice = table.duplicated(["image_id", "keypoint"])
    if twice.any():
        raise ValueError(f"a point is labelled twice in {table.path[twice].iloc[0]}")
    images = table.drop_duplicates("image_id")[
        ["image_id", "path", "width", "height", "folder", "as_drafted"]
    ].rename(columns={"folder": "video"})
    images = images.assign(animal=animal, environment=None).reset_index(drop=True)
    points = table[["image_id", "keypoint", "x", "y", "ours"]].assign(state="placed")
    return images, points.reset_index(drop=True)


def outdated(points: pd.DataFrame, *, new_hips: bool = False) -> pd.DataFrame:
    """Labels that would teach another spot than the model's points are at.

    These are the names retired from the standard set and, unless ``new_hips``, the
    hips of projects that ``pick_frames`` did not make: people used to put them on the
    flank, and the model has them on the haunch.

    Parameters
    ----------
    points : pd.DataFrame
        From ``read_labels``.
    """
    old_hips = points.keypoint.isin(REDEFINED) & ~points.ours & (not new_hips)
    return points[points.keypoint.isin(RETIRED) | old_hips]
