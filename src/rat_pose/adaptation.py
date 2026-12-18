"""Adapt a trained pose model to one new animal with a few labelled frames."""

import math
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from rat_pose.coco import BEYOND_BODY, BodyLengths, to_coco
from rat_pose.predict import model_points
from rat_pose.train import (
    finder_images,
    lr_drops,
    saved_version,
    uses_scene,
    varied_transform,
    write_annotations,
)

EPOCHS = 20  # training is divided into this many equal parts
BATCH = 8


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


def mix_frames(
    new: dict, base: dict | None, steps: int, base_share: float, seed: int = 0
) -> dict:
    """Training entries from the new animal and from the frames the model knows.

    The new frames are repeated equally often, give or take one. Frames from ``base``
    remind the model of the other animals, and differ as long as there are enough.

    Parameters
    ----------
    new, base : dict
        COCO dictionaries with exactly one annotation per image.
    steps : int
        Training steps, rounded up to whole epochs.
    base_share : float
        The part of them that comes from ``base``.
    """
    if not 0 <= base_share < 1:
        raise ValueError("base_share must be at least 0 and under 1")
    if base_share and not base:
        raise ValueError("a share of known frames needs those frames")
    rng = np.random.default_rng(seed)
    entries = math.ceil(steps / EPOCHS) * BATCH
    known = round(entries * base_share)
    images, annotations = [], []
    for coco, wanted in ((new, entries - known), (base, known)):
        if not wanted:
            continue
        by_image = {a["image_id"]: a for a in coco["annotations"]}
        order = rng.permutation(len(coco["images"]))
        for index in np.resize(order, wanted):
            image, number = coco["images"][index], len(images) + 1
            images.append({**image, "id": number})
            annotation = by_image[image["id"]]
            annotations.append({**annotation, "id": number, "image_id": number})
    return {**new, "images": images, "annotations": annotations}


def finder_entries(
    images: pd.DataFrame,
    points: pd.DataFrame,
    lengths: BodyLengths,
    steps: int,
    seed: int = 0,
) -> dict | None:
    """Training entries that teach the rat finder these labelled frames.

    Frames with labels on the head alone are left out, as in the finder's first
    training, since they do not say where the body is. Returns None if no frame is
    left.
    """
    body = points[~points.keypoint.isin(BEYOND_BODY)]
    taught = finder_images(images, body)
    if taught.empty:
        return None
    boxes = to_coco(taught, points, lengths, tail_room=True)
    return mix_frames(boxes, None, steps, 0, seed)


def _start(
    folder: Path,
    coco: dict,
    config: Path,
    start: Path,
    rate: float,
    seed: int,
    finder: bool = False,
):
    """Write what a short continued training reads.

    Returns DeepLabCut's loader for ``folder`` and a file with the starting weights,
    to be removed after training.
    """
    import cv2
    import torch
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig
    from deeplabcut.pose_estimation_pytorch.data import COCOLoader
    from deeplabcut.pose_estimation_pytorch.utils import fix_seeds

    write_annotations(folder, coco)
    (folder / "train").mkdir()

    settings = PoseConfig.from_any(config)
    # DeepLabCut refuses a model whose names differ from those of the labels
    settings["metadata"]["bodyparts"] = model_points(settings)
    settings["metadata"]["project_path"] = str(folder)
    settings["metadata"]["pose_config_path"] = str(folder / "train/pytorch_config.yaml")
    part = settings["detector"] if finder else settings
    schedule, runner = part["train_settings"], part["runner"]
    schedule["weight_init"] = None  # the starting weights come from the snapshot
    schedule["epochs"], schedule["seed"] = EPOCHS, seed
    schedule["batch_size"], schedule["dataloader_workers"] = BATCH, 8
    # restarting them for each short epoch is slow
    schedule["dataloader_kwargs"] = {"persistent_workers": True}
    runner["optimizer"]["params"]["lr"] = rate
    runner["scheduler"]["params"] = {
        "lr_list": [[rate / 10], [rate / 100]],
        "milestones": lr_drops(EPOCHS),
    }
    runner["eval_interval"] = runner["snapshots"]["save_epochs"] = EPOCHS
    runner["snapshots"]["max_snapshots"] = 1
    settings.to_yaml(folder / "train/pytorch_config.yaml", overwrite=True)

    # a full snapshot would also bring back its last, very low learning rate
    weights = torch.load(start, map_location="cpu", weights_only=False)["model"]
    first = folder / "start.pt"
    torch.save({"model": weights}, first)
    loader = COCOLoader(folder, folder / "train/pytorch_config.yaml")
    fix_seeds(seed)
    cv2.setNumThreads(1)  # loading workers otherwise compete for every core
    return loader, first


def adapt_pose(
    folder: Path,
    coco: dict,
    config: Path,
    start: Path,
    rate: float,
    seed: int = 0,
    device: str = "cuda:0",
) -> Path:
    """Continue training a pose model on ``coco``, and return the new version's file.

    The starting model is only read. Each entry of ``coco`` is shown ``EPOCHS`` times,
    with the image changes of ``--vary``. A model that looks at the empty scene needs
    pictures with the scene channel.

    Parameters
    ----------
    folder : Path
        Must not exist yet.
    config, start : Path
        Settings and saved version of the model to start from.
    rate : float
        Learning rate, which drops tenfold after 80% and 95% of the training.
    """
    from deeplabcut.pose_estimation_pytorch.apis.training import train
    from deeplabcut.pose_estimation_pytorch.task import Task

    folder = Path(folder).resolve()
    loader, first = _start(folder, coco, config, start, rate, seed)
    transform = varied_transform(loader.model_cfg["data"]["train"])
    if uses_scene(loader.model_cfg):
        from rat_pose.scene import train_with_scene

        train_with_scene(
            loader, loader.model_cfg, device, transform, snapshot_path=first
        )
    else:
        train(
            loader,
            loader.model_cfg,
            Task.TOP_DOWN,
            device=device,
            snapshot_path=first,
            transform=transform,
        )
    first.unlink()
    return saved_version(folder, EPOCHS)


def adapt_finder(
    folder: Path,
    coco: dict,
    config: Path,
    start: Path,
    rate: float,
    seed: int = 0,
    device: str = "cuda:0",
) -> Path:
    """Continue training a rat finder on ``coco``, and return the new version's file.

    As ``adapt_pose``, with whole images and DeepLabCut's own image changes for
    finders. ``config`` is the settings file of the pose model, which describes both
    parts; the finder never sees the scene channel.
    """
    from deeplabcut.pose_estimation_pytorch.apis.training import train
    from deeplabcut.pose_estimation_pytorch.task import Task

    folder = Path(folder).resolve()
    loader, first = _start(folder, coco, config, start, rate, seed, finder=True)
    train(
        loader,
        loader.model_cfg["detector"],
        Task.DETECT,
        device=device,
        snapshot_path=first,
    )
    first.unlink()
    return saved_version(folder, EPOCHS)
