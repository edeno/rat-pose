"""Run DeepLabCut PyTorch models on the dataset's images."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from rat_pose.boxes import choose_boxes, fill_boxes
from rat_pose.keypoints import canonical_name
from rat_pose.train import DETECTOR_NET, POSE_NET, SUPERANIMAL, uses_scene

BOX_COLUMNS = ["box_x", "box_y", "box_w", "box_h", "box_score"]
# SuperAnimal-TopViewMouse names for points the lab also labels
SUPERANIMAL_NAMES = {
    "nose": "nose",
    "left_ear": "earL",
    "right_ear": "earR",
    "tail_base": "tailBase",
}
BOXES = 5  # looked at in each frame of a video, to follow one rat
MIN_BOX_SCORE = 0.05  # low, so that weak boxes are judged by the scoring instead


def model_points(settings: dict) -> list[str]:
    """Our models' points in order, also for a model that was made with older names."""
    return [canonical_name(name) or name for name in settings["metadata"]["bodyparts"]]


def to_table[Key: (str, int)](
    output: Mapping[Key, dict],
    image_ids: Mapping[Key, str | int],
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
    # as objects, or every row gets its own copy of the name
    result["keypoint"] = np.tile(np.array(keypoints, object), len(image_ids))
    result["confidence"] = result.confidence.fillna(0.0)
    result["model_id"] = model_id
    return result


def use_one_thread(settings) -> None:
    """Turn off DeepLabCut's two-thread inference, for the finder and the pose model.

    Its threads change the same lists without a lock (seen in 3.0.3), so a frame's box
    can be lost, and later frames are then matched with the wrong box.
    """
    for part in filter(None, (settings, settings["detector"])):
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


def open_runners(
    config: Path, pose: Path, finder: Path, device: str, batch_size: int, boxes: int
) -> tuple:
    """DeepLabCut's runners for the pose and the finder, and the model's settings.

    ``boxes`` is how many the finder may return for an image.
    """
    import deeplabcut.pose_estimation_pytorch as dlc
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig

    import rat_pose.scene  # noqa: F401, makes its backbone known to DeepLabCut

    settings = PoseConfig.from_any(config)
    settings["detector"]["model"]["box_score_thresh"] = MIN_BOX_SCORE
    use_one_thread(settings)
    common = dict(model_config=settings, device=device, batch_size=batch_size)
    return (
        dlc.get_pose_inference_runner(snapshot_path=pose, max_individuals=1, **common),
        dlc.get_detector_inference_runner(
            snapshot_path=finder, max_individuals=boxes, **common
        ),
        settings,
    )


def model_images(images: pd.DataFrame, config: Path, data: Path) -> pd.DataFrame:
    """The dataset's images as this model reads them, with the scene channel or not."""
    if not uses_scene(yaml.safe_load(config.read_text())):
        return images
    from rat_pose.scene import scene_images

    return scene_images(images, data)


def run_shared(
    images: pd.DataFrame, config: Path, pose: Path, finder: Path, device: str
) -> pd.DataFrame:
    """Find the rat in each whole image, then its keypoints.

    ``pose`` and ``finder`` are saved versions of the two parts, and ``config`` is the
    settings file of the pose model, which describes both. The images must be as the
    pose model reads them, see ``model_images``.
    """
    from rat_pose.scene import show_scene

    pose_runner, finder_runner, settings = open_runners(
        config, pose, finder, device, batch_size=1, boxes=1
    )
    if uses_scene(settings):
        show_scene(pose_runner)
    files = images.path.tolist()
    boxes = finder_runner.inference(images=files)
    found = pose_runner.inference(list(zip(files, boxes, strict=True)))
    output = dict(zip(files, found, strict=True))
    paths = dict(zip(images.path, images.image_id, strict=True))
    names = model_points(settings)
    return to_table(output, paths, names, f"{pose.stem}+{finder.stem}")


MARGIN = 64  # pixels of empty picture around a whole image


def add_margin(runner) -> None:
    """Make a DeepLabCut runner see an empty margin around every image.

    A whole-image model is unsure of a light at the very edge of the picture. With the
    margin it is as sure as elsewhere. The points stay in the image's own pixels.
    """
    import cv2
    from deeplabcut.pose_estimation_pytorch.data.preprocessor import Preprocessor

    class Margin(Preprocessor):
        def __call__(self, image, context):
            image = cv2.copyMakeBorder(
                image, MARGIN, MARGIN, MARGIN, MARGIN, cv2.BORDER_CONSTANT
            )
            return image, {**context, "offsets": (-MARGIN, -MARGIN), "scales": (1, 1)}

    runner.preprocessor.components.insert(1, Margin())  # after the image is loaded


def open_whole(config: Path, pose: Path, device: str, batch_size: int) -> tuple:
    """DeepLabCut's runner for a whole-image model, and the model's settings.

    DeepLabCut pads an image to a size the network takes, at a random place unless told
    otherwise, so that the points of a rat sitting still move from frame to frame.
    """
    import deeplabcut.pose_estimation_pytorch as dlc
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig

    settings = PoseConfig.from_any(config)
    use_one_thread(settings)
    settings["data"]["inference"]["auto_padding"]["position"] = "top_left"
    runner = dlc.get_pose_inference_runner(
        model_config=settings,
        snapshot_path=pose,
        max_individuals=1,
        device=device,
        batch_size=batch_size,
    )
    add_margin(runner)
    return runner, settings


def run_whole(
    images: pd.DataFrame, config: Path, pose: Path, device: str
) -> pd.DataFrame:
    """Keypoints from a model that looks at the whole image, without a rat finder.

    The same table as ``run_shared``, with no box.
    """
    runner, settings = open_whole(config, pose, device, batch_size=1)
    files = images.path.tolist()
    output = dict(zip(files, runner.inference(images=files), strict=True))
    paths = dict(zip(images.path, images.image_id, strict=True))
    return to_table(output, paths, model_points(settings), pose.stem)


def open_video(video: Path):
    """A DeepLabCut video that starts again by opening the file anew.

    DeepLabCut reads a video once to find the animal and once more for its pose, and
    rewinds in between. Rewinding a video that was cut without encoding it again can
    skip its first frames, so that each box is used on a later frame.

    It also swaps the colours of whole frames much faster than DeepLabCut does, and
    does not crop or shrink them.
    """
    import cv2
    from deeplabcut.pose_estimation_pytorch import VideoIterator

    class Reopened(VideoIterator):
        video: cv2.VideoCapture

        def reset(self) -> None:
            self.video.release()
            self.video = cv2.VideoCapture(str(self.video_path))

        def read_frame(self, shrink=1, crop=False) -> np.ndarray | None:  # noqa: FBT002
            read, frame = self.video.read()
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if read else None

    return Reopened(video)


def count_frames(video: Path, recording: Path | None = None) -> int:
    """Number of frames, counted by going through the whole video.

    ``recording`` is the file to name in the error if ``video`` is a copy of it.

    Raises
    ------
    ValueError
        If the video says it has another number, as after a cut without encoding again
        or a broken copy. Frame numbers would then not match the recording's times.
    """
    import cv2

    film, counted = cv2.VideoCapture(str(video)), 0
    while film.grab():
        counted += 1
    stated = int(film.get(cv2.CAP_PROP_FRAME_COUNT))
    if counted != stated or not counted:
        recording = recording or video
        rate = "-framerate FPS " if recording.suffix == ".h264" else ""
        raise ValueError(
            f"{recording} should have {stated} frames, but {counted} can be read. Use "
            "the original recording, or encode this one again: "
            f"ffmpeg {rate}-i {recording} -c:v libx264 -crf 17 NEW.mp4"
        )
    return counted


def follow_rat(found: list[dict]) -> list[dict]:
    """Keep the one box per frame that belongs to the moving rat, or none.

    Boxes drawn in short gaps get a score of 0.
    """
    boxes, scores = ([frame[k] for frame in found] for k in ("bboxes", "bbox_scores"))
    kept = np.full((len(found), 5), np.nan)
    for frame, choice in enumerate(choose_boxes(boxes, scores)):
        if choice >= 0:
            kept[frame] = *boxes[frame][choice], scores[frame][choice]
    kept[:, :4] = fill_boxes(kept[:, :4])
    kept[:, 4] = np.nan_to_num(kept[:, 4])
    rows = [row[None] if np.isfinite(row[0]) else np.empty((0, 5)) for row in kept]
    return [{"bboxes": row[:, :4], "bbox_scores": row[:, 4]} for row in rows]


def _video_table(output: list[dict], settings: dict, model_id: str) -> pd.DataFrame:
    """``to_table`` for all frames of a video, whose image id is their number."""
    frames = {i: i for i in range(len(output))}
    names = model_points(settings)
    table = to_table(dict(enumerate(output)), frames, names, model_id)
    return table.astype({"image_id": int})


def track_video(
    video: Path, config: Path, pose: Path, finder: Path, device: str, batch_size: int
) -> pd.DataFrame:
    """Find the rat and its keypoints in every frame of a video.

    The box follows one moving rat through the video; the keypoints are not smoothed.

    ``image_id`` in the result is the frame's number, from 0. The video needs a
    container with a frame count, such as MP4; a bare .h264 stream will not do.
    For a model that looks at the empty scene, ``attrs["frames_without_scene"]`` of the
    result counts the frames in a light too rare to have one.
    """
    import deeplabcut.pose_estimation_pytorch as dlc

    from rat_pose.scene import EmptyScene, show_scene, spread_frames

    pose_runner, finder_runner, settings = open_runners(
        config, pose, finder, device, batch_size, BOXES
    )
    loader = None
    if uses_scene(settings):
        loader = show_scene(pose_runner, EmptyScene(spread_frames(video)))
    film = open_video(video)
    film.set_context(follow_rat(finder_runner.inference(images=film)))
    output = dlc.video_inference(film, pose_runner=pose_runner)
    table = _video_table(output, settings, f"{pose.stem}+{finder.stem}")
    if loader:
        table.attrs["frames_without_scene"] = loader.unknown
    return table


def track_whole(
    video: Path, config: Path, pose: Path, device: str, batch_size: int
) -> pd.DataFrame:
    """Keypoints in every frame of a video from a model that looks at the whole image.

    The same table as ``track_video``, with no box. Each frame is read on its own:
    nothing makes the points stay with one moving rat.
    """
    import deeplabcut.pose_estimation_pytorch as dlc

    runner, settings = open_whole(config, pose, device, batch_size)
    output = dlc.video_inference(open_video(video), pose_runner=runner)
    return _video_table(output, settings, pose.stem)
