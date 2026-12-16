"""Run DeepLabCut PyTorch models on the dataset's images."""

from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.train import DETECTOR_NET, POSE_NET, SUPERANIMAL

BOX_COLUMNS = ["box_x", "box_y", "box_w", "box_h", "box_score"]
# SuperAnimal-TopViewMouse names for points the lab also labels
SUPERANIMAL_NAMES = {
    "nose": "nose",
    "left_ear": "earL",
    "right_ear": "earR",
    "tail_base": "tailBase",
}
MIN_BOX_SCORE = 0.05  # low, so that weak boxes are judged by the scoring instead


def to_table(
    output: dict[str, dict],
    image_ids: dict[str, str],
    keypoints: list[str],
    model_id: str,
) -> pd.DataFrame:
    """Flatten DeepLabCut's per-image output, keeping the first animal.

    Parameters
    ----------
    output : dict
        Maps image path to ``bodyparts``, shape (n_animals, n_keypoints, 3), ``bboxes``,
        shape (n_boxes, 4), and ``bbox_scores``, shape (n_boxes,).
    image_ids : dict
        Image id for each path that was given to the model. Every one gets a row for
        each keypoint, with NaN and confidence 0 where nothing was found.
    """
    n = len(keypoints)
    pose = np.full((len(image_ids), n, 3), np.nan)
    box = np.full((len(image_ids), 5), np.nan)
    for i, path in enumerate(image_ids):
        found = output[path]
        if len(found.get("bboxes", [])) and found["bbox_scores"][0] >= 0:
            box[i] = np.append(found["bboxes"][0], found["bbox_scores"][0])
        if len(found["bodyparts"]):
            pose[i] = found["bodyparts"][0][:, :3]
    pose[~(pose[..., 2] >= 0)] = np.nan  # -1 means missing
    result = pd.DataFrame(pose.reshape(-1, 3), columns=["x", "y", "confidence"])
    result[BOX_COLUMNS] = np.repeat(box, n, axis=0)
    result["image_id"] = np.repeat(list(image_ids.values()), n)
    result["keypoint"] = np.tile(keypoints, len(image_ids))
    result["confidence"] = result.confidence.fillna(0.0)
    return result.assign(model_id=model_id)


def use_one_thread(settings) -> None:
    """Turn off DeepLabCut's two-thread inference, for the finder and the pose model.

    Its threads change the same lists without a lock (seen in 3.0.3), so a frame's box
    can be lost, and later frames are then matched with the wrong box.
    """
    for part in (settings, settings["detector"]):
        part["inference"]["multithreading"]["enabled"] = False


def run_superanimal(images: pd.DataFrame, device: str) -> pd.DataFrame:
    """Run the published SuperAnimal-TopViewMouse model, without any training."""
    from deeplabcut.pose_estimation_pytorch import modelzoo
    from deeplabcut.pose_estimation_pytorch.apis.analyze_images import (
        analyze_image_folder,
    )

    config = modelzoo.load_super_animal_config(
        super_animal=SUPERANIMAL,
        model_name=POSE_NET,
        detector_name=DETECTOR_NET,
        max_individuals=1,
        device=device,
    )
    config["detector"]["model"]["box_score_thresh"] = MIN_BOX_SCORE
    use_one_thread(config)
    output = analyze_image_folder(
        model_cfg=config,
        images=images.path.tolist(),
        snapshot_path=modelzoo.get_super_animal_snapshot_path(SUPERANIMAL, POSE_NET),
        detector_path=modelzoo.get_super_animal_snapshot_path(
            SUPERANIMAL, DETECTOR_NET
        ),
        max_individuals=1,
        device=device,
    )
    names = list(config["metadata"]["bodyparts"])
    paths = dict(zip(images.path, images.image_id, strict=True))
    table = to_table(output, paths, names, "superanimal")
    table["keypoint"] = table.keypoint.map(SUPERANIMAL_NAMES)
    return table.dropna(subset="keypoint").reset_index(drop=True)


def run_shared(
    images: pd.DataFrame, config: Path, pose: Path, finder: Path, device: str
) -> pd.DataFrame:
    """Find the rat in each whole image, then its keypoints.

    ``pose`` and ``finder`` are saved versions of the two parts, and ``config`` is the
    settings file of the pose model, which describes both.
    """
    from deeplabcut.pose_estimation_pytorch.apis.analyze_images import (
        analyze_image_folder,
    )
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig

    settings = PoseConfig.from_any(config)
    settings["detector"]["model"]["box_score_thresh"] = MIN_BOX_SCORE
    use_one_thread(settings)
    output = analyze_image_folder(
        model_cfg=settings,
        images=images.path.tolist(),
        snapshot_path=pose,
        detector_path=finder,
        max_individuals=1,
        device=device,
        progress_bar=False,
    )
    paths = dict(zip(images.path, images.image_id, strict=True))
    names = list(settings["metadata"]["bodyparts"])
    return to_table(output, paths, names, f"{pose.stem}+{finder.stem}")


def track_video(
    video: Path, config: Path, pose: Path, finder: Path, device: str, batch_size: int
) -> pd.DataFrame:
    """Find the rat and its keypoints in every frame of a video, without smoothing.

    ``image_id`` in the result is the frame's number, from 0. The video needs a
    container that can be rewound, such as MP4; a bare .h264 stream will not do.
    """
    import deeplabcut.pose_estimation_pytorch as dlc
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig

    settings = PoseConfig.from_any(config)
    settings["detector"]["model"]["box_score_thresh"] = MIN_BOX_SCORE
    use_one_thread(settings)
    common = dict(
        model_config=settings, device=device, max_individuals=1, batch_size=batch_size
    )
    output = dlc.video_inference(
        video,
        pose_runner=dlc.get_pose_inference_runner(snapshot_path=pose, **common),
        detector_runner=dlc.get_detector_inference_runner(
            snapshot_path=finder, **common
        ),
    )
    frames = {i: i for i in range(len(output))}
    names = list(settings["metadata"]["bodyparts"])
    table = to_table(
        dict(enumerate(output)), frames, names, f"{pose.stem}+{finder.stem}"
    )
    return table.astype({"image_id": int})
