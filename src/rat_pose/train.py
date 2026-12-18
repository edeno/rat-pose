"""Prepare training data and settings for the shared two-step model."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.keypoints import HEAD, KEYPOINTS, LEDS
from rat_pose.splits import TEST

SUPERANIMAL = "superanimal_topviewmouse"
POSE_NET, DETECTOR_NET = "hrnet_w32", "fasterrcnn_resnet50_fpn_v2"
MAX_REPEATS = 3
SCENE_BACKBONE = "HRNetWithScene"  # defined in rat_pose.scene
SNAPSHOTS = 5  # kept from each run, evenly spaced
SEVERAL_RATS = {"20211128_ch65_1"}  # videos with rats that nobody labelled
USUALLY_LABELLED = 0.3  # share of a recording's frames in which an LED is labelled


def select_training(images: pd.DataFrame, every_split: bool = False) -> pd.DataFrame:
    """The images that models may learn from.

    ``every_split`` adds the validation and test images. That is for the model that is
    given out, after the same training without them was scored.
    """
    splits = ["train", "val", *TEST] if every_split else ["train"]
    return images[images.split.isin(splits)]


def finder_images(images: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Images whose box is good enough to teach the rat finder.

    Leaves out images where only the head is labelled, because their box is a large
    guess instead of an outline of the rat, and videos that show rats without a box,
    because those would be taught as background. Both are still useful to the pose
    model, which sees one labelled rat at a time.
    """
    body = points[(points.state == "placed") & ~points.keypoint.isin(HEAD)]
    one_rat = ~images.video.isin(SEVERAL_RATS)
    return images[one_rat & images.image_id.isin(body.image_id)]


def hide_led_blanks(
    images: pd.DataFrame, points: pd.DataFrame, disputed: pd.DataFrame
) -> pd.DataFrame:
    """Mark an LED hidden where it is blank but its recording usually labels it.

    Labelling projects do not say why a point is blank. LEDs are the exception: when a
    recording normally has the label, a missing one mostly means the LED was covered or
    turned away. LEDs in ``disputed`` (image_id, keypoint) are left unlabelled: people
    placed them, but not in the same spot. So are red LEDs beside another labelled red
    LED, because people often label only one of a holder.
    """
    labelled = points.groupby(["image_id", "keypoint"]).size().unstack()
    labelled = labelled.reindex(index=images.image_id, columns=LEDS).notna()
    share = labelled.groupby(images.video.to_numpy()).transform("mean")
    red = [k for k in labelled if k.startswith("redLED")]
    teach = ~labelled & (share >= USUALLY_LABELLED)
    teach[red] = teach[red].mul(~labelled[red].any(axis=1), axis=0)
    blank = teach.stack()
    hidden = blank[blank].index.to_frame(index=False)
    hidden.columns = ["image_id", "keypoint"]
    pairs = pd.MultiIndex.from_frame(disputed[["image_id", "keypoint"]])
    hidden = hidden[~pd.MultiIndex.from_frame(hidden).isin(pairs)]
    hidden = hidden.assign(x=np.nan, y=np.nan, state="hidden")
    return pd.concat([points, hidden], ignore_index=True)


def hide_lab_blanks(
    images: pd.DataFrame,
    points: pd.DataFrame,
    disputed: pd.DataFrame,
    corrections: pd.DataFrame,
) -> pd.DataFrame:
    """``hide_led_blanks`` where a blank tells something.

    In the frames we labelled ourselves a hidden LED is marked, so a blank means not
    judged. A label that a correction removed was wrong, which says nothing either.
    """
    removed = corrections[corrections.x.isna()]
    lab = images[images.project_count > 0]
    return hide_led_blanks(lab, points, pd.concat([disputed, removed]))


def balance(
    coco: dict, animals: dict[str, str], more: dict[str, int] | None = None
) -> dict:
    """Repeat the images of rats that have few.

    Each rat is brought towards the median number of images, at most ``MAX_REPEATS``
    times each. No image is dropped.

    Parameters
    ----------
    coco : dict
        With exactly one annotation per image.
    animals : dict
        The rat in each image, by file name.
    more : dict, optional
        How many times as often to show an image, by file name, on top of that.
    """
    more = more or {}
    count = pd.Series([animals[i["file_name"]] for i in coco["images"]]).value_counts()
    repeats = (count.median() / count).round().clip(1, MAX_REPEATS).astype(int)
    by_image = {a["image_id"]: a for a in coco["annotations"]}
    images, annotations = [], []
    for image in coco["images"]:
        name = image["file_name"]
        for _ in range(repeats[animals[name]] * more.get(name, 1)):
            number = len(images) + 1
            images.append({**image, "id": number})
            annotation = by_image[image["id"]]
            annotations.append({**annotation, "id": number, "image_id": number})
    return {**coco, "images": images, "annotations": annotations}


def mirror_images() -> dict:
    """DeepLabCut's setting that mirrors half of the images.

    Left and right points swap their names. The LEDs keep theirs, as neither colour
    has a fixed side of the rat.
    """
    pairs = [
        [i, KEYPOINTS.index(name[:-1] + "R")]
        for i, name in enumerate(KEYPOINTS)
        if name.endswith("L")
    ]
    return {"p": 0.5, "symmetries": pairs}


def varied_transform(settings: dict):
    """DeepLabCut's own image changes plus any heading, brightness, zoom and position.

    Quarter turns keep the whole image and the size of the box, which larger free
    rotations would not. The box jitter uses DeepLabCut's RTMPose defaults.

    Parameters
    ----------
    settings : dict
        The ``data.train`` part of the pose model's settings.
    """
    import albumentations as A
    from deeplabcut.pose_estimation_pytorch.data.transforms import build_transforms

    jitter = {"shift_factor": 0.16, "scale_factor": [0.75, 1.25]}
    usual = build_transforms({**settings, "random_bbox_transform": jitter})
    light = [
        # relative to the image's own brightness, or dark frames turn fully black
        A.RandomBrightnessContrast(
            brightness_limit=0.3, contrast_limit=0.3, brightness_by_max=False, p=0.5
        ),
        A.RandomGamma(gamma_limit=(60, 160), p=0.5),
    ]
    return A.Compose(
        [A.RandomRotate90(p=0.75), *light, *usual.transforms],
        keypoint_params=usual.processors["keypoints"].params,
        bbox_params=usual.processors["bboxes"].params,
    )


def lr_drops(epochs: int) -> list[int]:
    """Epochs after which the learning rate drops: 80% and 95% of training."""
    return [math.ceil(0.8 * epochs), math.ceil(0.95 * epochs)]


def write_annotations(folder: Path, coco: dict) -> None:
    """Write what DeepLabCut trains on.

    It also requires a test file. That gets a few of the same images, because saved
    versions are scored separately.
    """
    folder = Path(folder) / "annotations"
    folder.mkdir(parents=True)
    (folder / "train.json").write_text(json.dumps(coco))
    few = {k: coco[k][:8] for k in ("images", "annotations")}
    (folder / "test.json").write_text(json.dumps({**coco, **few}))


def saved_version(part: Path, epoch: int) -> Path:
    """The weights that one part of a run, ``pose`` or ``detector``, had at an epoch."""
    (path,) = (Path(part) / "train").glob(f"*-{epoch:03}.pt")
    return path


def uses_scene(settings: dict) -> bool:
    """Whether a pose model's settings ask for the scene channel."""
    return settings["model"]["backbone"]["type"] == SCENE_BACKBONE


def build_config(
    folder: Path,
    epochs: int,
    seed: int,
    weights: dict[str, Path] | None,
    batch: int = 8,
    workers: int = 8,
    crop: int = 256,
    scene: bool = False,
) -> dict:
    """Settings for the rat finder and the pose model, saved in ``folder/train``.

    DeepLabCut's defaults, except for batch size, snapshots, hidden points, which are
    taught as absent, and the learning rate. That drops after 80% of training, and for
    the pose model again after 95%, which takes effect from 20 epochs.

    Parameters
    ----------
    weights : dict or None
        SuperAnimal checkpoints under "pose" and "detector". The output layer always
        starts fresh, because SuperAnimal has no LEDs. None starts from ImageNet.
    crop : int
        Width and height in pixels that each box is resized to for the pose model.
    scene : bool
        Give the pose model the fourth input channel of ``rat_pose.scene``.
    """
    from deeplabcut.core.weight_init import WeightInitialization
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig

    project = {
        "Task": "rat-pose",
        "scorer": "rat-pose",
        "date": "",
        "multianimalproject": False,
        "bodyparts": list(KEYPOINTS),
        "project_path": str(folder),
    }
    path = Path(folder) / "train" / "pytorch_config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    start = None
    if weights:
        start = WeightInitialization(
            snapshot_path=weights["pose"],
            detector_snapshot_path=weights["detector"],
            dataset=SUPERANIMAL,
        )
    config = PoseConfig.build(
        project,
        path,
        top_down=True,
        net_type=POSE_NET,
        detector_type=DETECTOR_NET,
        weight_init=start,
    )
    # DeepLabCut sets this only in its own project-based training
    config["detector"]["train_settings"]["weight_init"] = config["train_settings"][
        "weight_init"
    ]
    if scene:
        config["model"]["backbone"]["type"] = SCENE_BACKBONE
    target = config["model"]["heads"]["bodypart"]["target_generator"]
    target["gradient_masking"] = False
    for mode in ("train", "inference"):
        config["data"][mode]["top_down_crop"].update(width=crop, height=crop)
    for part in (config, config["detector"]):
        settings, runner = part["train_settings"], part["runner"]
        settings["epochs"], settings["seed"] = epochs, seed
        settings["dataloader_workers"] = workers
        settings["batch_size"] = batch
        schedule = runner["scheduler"]["params"]
        schedule["milestones"] = lr_drops(epochs)[: len(schedule["lr_list"])]
        # snapshots are compared afterwards with our own scores
        runner["eval_interval"] = epochs
        runner["snapshots"]["save_epochs"] = max(1, epochs // SNAPSHOTS)
        runner["snapshots"]["max_snapshots"] = SNAPSHOTS + 1
    config.to_yaml(path, overwrite=True)
    return config
