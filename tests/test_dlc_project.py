"""The plain DeepLabCut project around a whole-image model."""

import numpy as np
import pytest
import yaml

from rat_pose.dlc_project import EDGES, POINTS, save_project
from rat_pose.keypoints import KEYPOINTS
from rat_pose.train import build_config

pytestmark = pytest.mark.usefixtures("dlc")


@pytest.fixture
def run(tmp_path):
    """Settings and untrained weights of a whole-image model."""
    import torch
    from deeplabcut.pose_estimation_pytorch.models import PoseModel

    settings = build_config(tmp_path / "run", 1, 0, None, whole_frame=True)
    torch.manual_seed(0)
    weights = PoseModel.build(settings["model"]).state_dict()
    path = tmp_path / "run" / "snapshot-best-030.pt"
    torch.save({"metadata": {"epoch": 30}, "model": weights, "scheduler": {}}, path)
    return tmp_path / "run/train/pytorch_config.yaml", path


def points_of(config, weights, image):
    """The points DeepLabCut finds in one image, by name."""
    import deeplabcut.pose_estimation_pytorch as dlc
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig

    settings = PoseConfig.from_any(config)
    settings["data"]["inference"]["auto_padding"]["position"] = "top_left"
    runner = dlc.get_pose_inference_runner(
        model_config=settings, snapshot_path=weights, max_individuals=1, device="cpu"
    )
    (found,) = runner.inference(images=[image])
    names = settings["metadata"]["bodyparts"]
    return dict(zip(names, found["bodyparts"][0], strict=True))


def test_the_kept_points_are_found_where_the_full_model_finds_them(run, tmp_path):
    project = save_project(tmp_path / "p", "ratpose", *run)
    train = project.parent.joinpath("dlc-models-pytorch").rglob("train")
    (train,) = train
    image = np.random.default_rng(0).integers(0, 255, (100, 130, 3), dtype=np.uint8)
    full = points_of(*run, image)
    cut = points_of(train / "pytorch_config.yaml", train / "snapshot-030.pt", image)
    assert list(cut) == list(POINTS)
    for name, found in cut.items():
        np.testing.assert_array_equal(found, full[name])


def test_deeplabcut_opens_the_project_and_pads_at_a_fixed_place(run, tmp_path):
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_model_snapshots
    from deeplabcut.pose_estimation_pytorch.task import Task
    from deeplabcut.utils.auxiliaryfunctions import get_scorer_name, read_config

    project = save_project(tmp_path / "p", "ratpose", *run)
    config = read_config(str(project))
    assert config["bodyparts"] == list(POINTS)
    assert str(config["project_path"]) == str(project.parent)
    scorer, _ = get_scorer_name(config, shuffle=1, trainFraction=0.95)
    assert "ratpose" in scorer and scorer.endswith("30")
    (settings,) = project.parent.rglob("pytorch_config.yaml")
    assert len(get_model_snapshots(-1, settings.parent, Task.BOTTOM_UP)) == 1
    settings = settings.read_text()
    assert str(tmp_path / "run") not in settings
    padding = yaml.safe_load(settings)["data"]["inference"]["auto_padding"]
    assert padding["position"] == "top_left"


def test_a_project_is_never_replaced(run, tmp_path):
    save_project(tmp_path / "p", "ratpose", *run)
    with pytest.raises(FileExistsError):
        save_project(tmp_path / "p", "ratpose", *run)


def test_points_and_edges_are_known():
    assert set(POINTS) < set(KEYPOINTS)
    assert {name for edge in EDGES for name in edge} == set(POINTS)
