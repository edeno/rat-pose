"""A bare DeepLabCut project around a whole-image model, for DeepLabCut's own analyze_videos.

usage: plain_project.py RUN_PART EPOCH OUT top_left|as-is   (as-is: padding at a random place)
"""

import shutil, sys, yaml
from pathlib import Path

run, epoch, out, top = (
    Path(sys.argv[1]),
    int(sys.argv[2]),
    Path(sys.argv[3]),
    sys.argv[4],
)
cfg = yaml.safe_load((run / "train/pytorch_config.yaml").read_text())
parts = cfg["metadata"]["bodyparts"]
name, date = "ratpose", "Dec24"
train = out / f"dlc-models-pytorch/iteration-0/{name}{date}-trainset95shuffle1/train"
train.mkdir(parents=True)
cfg["metadata"]["project_path"] = str(out)
cfg["metadata"]["pose_config_path"] = str(train / "pytorch_config.yaml")
if top != "as-is":
    cfg["data"]["inference"]["auto_padding"]["position"] = top
(train / "pytorch_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
(snap,) = (run / "train").glob(f"*-{epoch:03}.pt")
shutil.copyfile(snap, train / f"snapshot-{epoch:03}.pt")
(out / "config.yaml").write_text(
    yaml.safe_dump(
        dict(
            Task=name,
            scorer="lab",
            date=date,
            multianimalproject=False,
            identity=None,
            project_path=str(out),
            engine="pytorch",
            video_sets={},
            bodyparts=parts,
            start=0,
            stop=1,
            numframes2pick=20,
            skeleton=[],
            skeleton_color="black",
            pcutoff=0.5,
            dotsize=6,
            alphavalue=0.7,
            colormap="rainbow",
            TrainingFraction=[0.95],
            iteration=0,
            default_net_type="hrnet_w32",
            default_augmenter="default",
            snapshotindex=-1,
            detector_snapshotindex=-1,
            batch_size=8,
            cropping=False,
            x1=0,
            x2=640,
            y1=277,
            y2=624,
            corner2move2=[50, 50],
            move2corner=True,
        ),
        sort_keys=False,
    )
)
print(out, len(parts), parts)
from deeplabcut.pose_estimation_pytorch.config import TestConfig

(train.parent / "test").mkdir()
TestConfig.build(
    train / "pytorch_config.yaml",
    test_config_path=train.parent / "test/pose_cfg.yaml",
    save=True,
)
