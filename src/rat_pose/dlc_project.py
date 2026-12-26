"""A whole-image model as an ordinary DeepLabCut project.

DeepLabCut's own ``analyze_videos`` runs it, and so does whatever builds on that, such
as Spyglass. Nothing of this package is needed to use it.
"""

from pathlib import Path

import yaml

# The points with enough training labels to be worth reading. The model also has outputs
# for 11 others, which learned from at most 37 pictures.
POINTS = (
    *("greenLED", "redLED_C", "redLED_L", "redLED_R", "nose", "earL", "earR"),
    *("spine1", "spine2", "hindJointL", "hindJointR", "tailBase", "tailMid", "tailTip"),
)
EDGES = (
    *(("greenLED", "redLED_C"), ("redLED_C", "redLED_L"), ("redLED_C", "redLED_R")),
    *(("nose", "earL"), ("nose", "earR"), ("earL", "spine1"), ("earR", "spine1")),
    *(("spine1", "spine2"), ("spine2", "hindJointL"), ("spine2", "hindJointR")),
    *(("hindJointL", "tailBase"), ("hindJointR", "tailBase")),
    *(("tailBase", "tailMid"), ("tailMid", "tailTip")),
)
DATE = "Dec26"  # DeepLabCut writes it into folder names
EPOCH = 30


def _keep_points(settings: dict, weights: dict, points: tuple[str, ...]) -> None:
    """Cut the outputs of all other points off the last layers, in place."""
    import torch

    names = list(settings["metadata"]["bodyparts"])
    kept = torch.tensor([names.index(name) for name in points])
    pairs = torch.stack([2 * kept, 2 * kept + 1], dim=1).flatten()  # x and y of each
    head = settings["model"]["heads"]["bodypart"]
    for part, channels in (("heatmap", kept), ("locref", pairs)):
        layer = f"heads.bodypart.{part}_head.deconv_layers.0."
        weights[layer + "weight"] = weights[layer + "weight"][:, channels].clone()
        weights[layer + "bias"] = weights[layer + "bias"][channels].clone()
        head[f"{part}_config"]["channels"][-1] = len(channels)
    head["target_generator"]["num_heatmaps"] = len(points)
    settings["metadata"]["bodyparts"] = list(points)


def save_project(folder: Path, name: str, config: Path, weights: Path) -> Path:
    """Write a DeepLabCut project that holds a trained whole-image model.

    Parameters
    ----------
    folder : Path
        The new project. DeepLabCut stores the full path, so make it where it will stay.
    name : str
        The project's task. It becomes part of the names of DeepLabCut's output files.
    config, weights : Path
        Settings and saved version of the model.

    Returns
    -------
    Path
        The project's ``config.yaml``.

    Raises
    ------
    FileExistsError
        If the folder exists.
    """
    import torch
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig, TestConfig

    folder = Path(folder).resolve()
    folder.mkdir(parents=True)
    model = f"{name}{DATE}-trainset95shuffle1"
    train = folder / "dlc-models-pytorch/iteration-0" / model / "train"
    train.mkdir(parents=True)

    settings = PoseConfig.from_any(config)
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    _keep_points(settings, saved["model"], POINTS)
    # DeepLabCut's default is a random place, which moves the points between frames
    settings["data"]["inference"]["auto_padding"]["position"] = "top_left"
    settings["metadata"]["project_path"] = str(folder)
    settings["metadata"]["pose_config_path"] = str(train / "pytorch_config.yaml")
    settings.to_yaml(train / "pytorch_config.yaml", overwrite=True)
    kept = {"metadata": saved["metadata"], "model": saved["model"]}
    torch.save(kept, train / f"snapshot-{EPOCH:03}.pt")
    (train.parent / "test").mkdir()
    TestConfig.build(
        train / "pytorch_config.yaml",
        test_config_path=train.parent / "test/pose_cfg.yaml",
        save=True,
    )

    project = {
        **{"Task": name, "scorer": "lab", "date": DATE, "multianimalproject": False},
        **{"identity": None, "project_path": str(folder), "engine": "pytorch"},
        **{"video_sets": {}, "bodyparts": list(POINTS), "start": 0, "stop": 1},
        **{"numframes2pick": 20, "skeleton": [list(edge) for edge in EDGES]},
        **{"skeleton_color": "white", "pcutoff": 0.5, "dotsize": 4, "alphavalue": 0.7},
        **{"colormap": "rainbow", "TrainingFraction": [0.95], "iteration": 0},
        **{"default_net_type": "hrnet_w32", "default_augmenter": "default"},
        **{"snapshotindex": -1, "detector_snapshotindex": -1, "batch_size": 8},
        **{"cropping": False, "x1": 0, "x2": 640, "y1": 0, "y2": 480},
        **{"corner2move2": [50, 50], "move2corner": True},
    }
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(project, sort_keys=False))
    return path
