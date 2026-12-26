"""Score the final test as plain DeepLabCut would run the models. usage: plain_score.py NEW_FOLDER

The folder gets copies of the pictures with a blank empty scene.
"""

import sys, numpy as np, pandas as pd, cv2
from pathlib import Path
import rat_pose.predict as P

src = (
    Path("records/scripts/rig_bodies/score_held.py")
    .read_text()
    .split("folders = [arg")[0]
)
ns = {
    "__file__": str(Path("records/scripts/rig_bodies/score_held.py").resolve()),
    "__name__": "x",
}
exec(compile(src, "s", "exec"), ns)
labels = pd.concat([ns["held_labels"](b) for b in ns["FINAL"]], ignore_index=True)
frames = labels.drop_duplicates("image_id")[["image_id", "path"]]
LIGHTS, HIPS = ns["LIGHTS"], ns["HIPS"]


def show(name, made):
    b = labels.merge(
        made[["image_id", "keypoint", "x", "y", "confidence"]],
        on=["image_id", "keypoint"],
        how="left",
        suffixes=("", "_m"),
        validate="one_to_one",
    )
    d = np.hypot(b.x - b.x_m, b.y - b.y_m) / b.body_length
    ok = (b.confidence >= 0.5) & (d <= 0.1)
    far = (b.confidence >= 0.5) & (d > 0.3)
    li, bo = b.keypoint.isin(LIGHTS), b.keypoint.isin([*HIPS, "tailBase"])
    no12 = ~b.recording.str.contains("L12")
    s = b.keypoint.isin(["spine1", "spine2"]) & no12
    t = b.keypoint.isin(["tailMid", "tailTip"]) & no12
    print(
        f"{name:58s} lights {ok[li].sum()}/{li.sum()}  hips+tail base {ok[bo].sum()}/{bo.sum()}  without L12 {ok[bo & no12].sum()}/{(bo & no12).sum()}  spine {ok[s].mean():.0%} tail {ok[t].mean():.0%}  confidently far off {far.sum()}",
        flush=True,
    )


real = P.add_margin


def whole(run, margin, place):
    part = Path("runs/shared") / run / "whole"
    cfg = part / "train/pytorch_config.yaml"
    w = ns["saved_version"](part, 30)
    P.add_margin = real if margin else (lambda r: None)
    if place:
        runner, st = P.open_whole(cfg, w, "cuda:0", 1)
    else:
        import deeplabcut.pose_estimation_pytorch as dlc
        from deeplabcut.pose_estimation_pytorch.config import PoseConfig

        st = PoseConfig.from_any(cfg)
        runner = dlc.get_pose_inference_runner(
            model_config=st,
            snapshot_path=w,
            max_individuals=1,
            device="cuda:0",
            batch_size=1,
        )
    out = dict(
        zip(frames.path, runner.inference(images=frames.path.tolist()), strict=True)
    )
    return P.to_table(
        out, dict(zip(frames.path, frames.image_id)), P.model_points(st), "m"
    )


for run in ("next_whole_vary", "next_whole_vary_seed1"):
    show(run + ", with our extras", whole(run, True, True))
    show(run + ", plain DLC, padding fixed in settings", whole(run, False, True))
    show(run + ", plain DLC, untouched", whole(run, False, False))
blank = Path(sys.argv[1])
blank.mkdir(exist_ok=True)
paths = []
for i, p in zip(frames.image_id, frames.path):
    im = cv2.imread(p)
    q = blank / f"{i}.png"
    cv2.imwrite(str(q), np.dstack([im, np.zeros(im.shape[:2], np.uint8)]))
    paths.append(str(q))
for run in ("next", "next_seed1"):
    part = Path("runs/shared") / run / "pose"
    show(
        run + " behind next_finder, empty scene blank",
        P.run_shared(
            frames.assign(path=paths),
            part / "train/pytorch_config.yaml",
            ns["saved_version"](part, 30),
            ns["saved_version"](Path("runs/shared/next_finder/detector"), 10),
            "cuda:0",
        ),
    )
for run in ("next_crop",):
    part = Path("runs/shared") / run / "pose"
    show(
        run + " behind next_finder",
        P.run_shared(
            frames,
            part / "train/pytorch_config.yaml",
            ns["saved_version"](part, 30),
            ns["saved_version"](Path("runs/shared/next_finder/detector"), 10),
            "cuda:0",
        ),
    )
