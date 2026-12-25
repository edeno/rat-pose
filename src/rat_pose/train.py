"""DeepLabCut's settings, image changes and files for a training run."""

import json
import math
from pathlib import Path

from rat_pose.keypoints import KEYPOINTS

SUPERANIMAL = "superanimal_topviewmouse"
POSE_NET, DETECTOR_NET = "hrnet_w32", "fasterrcnn_resnet50_fpn_v2"
SCENE_BACKBONE = "HRNetWithScene"  # defined in rat_pose.scene
SNAPSHOTS = 5  # kept from each run, evenly spaced
FINDER_ZOOM = (0.6, 1.4)  # how much the finder's pictures shrink and grow


def mirror_images() -> dict:
    """DeepLabCut's setting that mirrors half of the images.

    Left and right points swap their names, also the red LEDs on the two sides of a
    holder. The green and the middle red LED keep theirs, as neither colour has a fixed
    side of the rat.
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
    jitter = {"shift_factor": 0.16, "scale_factor": [0.75, 1.25]}
    return _with_heading_and_light({**settings, "random_bbox_transform": jitter})


def varied_whole_transform(settings: dict):
    """DeepLabCut's image changes for a whole-frame model plus any heading and light.

    Those changes already vary the size and cut out a part of the image, so there is
    no box to jitter.

    Parameters
    ----------
    settings : dict
        The ``data.train`` part of the whole-frame model's settings.
    """
    return _with_heading_and_light(settings)


def varied_finder_transform(settings: dict):
    """DeepLabCut's image changes for the finder plus any heading, brightness and size.

    The finder's own size change is undone when the network resizes every image, so
    the picture is shrunk or enlarged inside an image that keeps its size. The box is
    not jittered, because the box is what the finder learns.

    Parameters
    ----------
    settings : dict
        The ``data.train`` part of the finder's settings.
    """
    affine = {**settings["affine"], "scaling": list(FINDER_ZOOM)}
    return _with_heading_and_light({**settings, "affine": affine})


def _with_heading_and_light(settings: dict):
    """DeepLabCut's transform for these settings after quarter turns and light."""
    import albumentations as A
    from deeplabcut.pose_estimation_pytorch.data.transforms import build_transforms

    usual = build_transforms(settings)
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
    *,
    batch: int = 8,
    workers: int = 8,
    crop: int = 256,
    scene: bool = False,
    whole_frame: bool = False,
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
    whole_frame : bool
        One model that looks at the whole image, without a rat finder, as most of the
        lab's own models do. It starts from ImageNet and keeps DeepLabCut's image
        changes for such models; ``crop`` and ``scene`` do not apply.

    Raises
    ------
    ValueError
        If a whole-frame model is given SuperAnimal weights, which are for a crop.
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
    if whole_frame and weights:
        raise ValueError("a whole-frame model cannot start from SuperAnimal weights")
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
        top_down=not whole_frame,
        net_type=POSE_NET,
        detector_type=None if whole_frame else DETECTOR_NET,
        weight_init=start,
    )
    target = config["model"]["heads"]["bodypart"]["target_generator"]
    target["gradient_masking"] = False
    parts = [config]
    if not whole_frame:
        parts.append(config["detector"])
        # DeepLabCut sets this only in its own project-based training
        config["detector"]["train_settings"]["weight_init"] = config["train_settings"][
            "weight_init"
        ]
        if scene:
            config["model"]["backbone"]["type"] = SCENE_BACKBONE
        for mode in ("train", "inference"):
            config["data"][mode]["top_down_crop"].update(width=crop, height=crop)
    for part in parts:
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
