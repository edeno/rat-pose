"""Track a recording with a trained model, and say how well that went."""

import json
from pathlib import Path

import cv2

from rat_pose.clip import CORE, choose_moments, write_clip
from rat_pose.model import Model
from rat_pose.recordings import is_damaged, result_files, rewindable
from rat_pose.tracks import SURE, body_length, clean, to_dlc

CLIP_SECONDS = 10


def track(
    model: Model,
    video: Path,
    out: Path,
    device: str,
    *,
    batch: int = 16,
    clip: bool = True,
    fps: float | None = None,
) -> dict[str, Path]:
    """Track one video and write the results to the folder ``out``.

    ``fps`` is needed for a raw ``.h264`` recording, which does not say how fast it was
    filmed. For other videos it takes the place of the rate they state.

    Returns
    -------
    dict
        ``raw``, every point with its confidence, and ``filtered``, with unsure points
        and brief jumps left out and short gaps filled, both as DeepLabCut H5 files.
        ``doubts`` lists the stretches to look at, ``summary`` has the shares of frames
        found and the model's version, and ``clip`` shows three pieces of the video.

    Raises
    ------
    ValueError
        If the video cannot be read, or ``out`` has the results of another video with
        the same file name.
    """
    from rat_pose.predict import count_frames, track_video

    raw = video.suffix == ".h264"
    if raw and not fps:
        raise ValueError(f"{video} does not say how fast it was filmed: give --fps")
    out.mkdir(parents=True, exist_ok=True)
    scorer = f"RatPose_{model.version}"
    files = result_files(out / f"{video.stem}{scorer}")
    if files["summary"].exists():
        before = json.loads(files["summary"].read_text())["video"]
        if before != str(video.resolve()):
            raise ValueError(
                f"{out} has the results of {before}, which has the same file name as "
                f"{video}: give another --out"
            )
    with rewindable(video, fps, out) as playable:
        film = cv2.VideoCapture(str(playable))
        size = (
            int(film.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(film.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        fps = fps or film.get(cv2.CAP_PROP_FPS)
        film.release()
        frames = count_frames(playable, video)
        table = track_video(
            playable, model.config, model.pose, model.finder, device, batch
        )
        if table.image_id.nunique() != frames:
            raise RuntimeError(f"tracked {table.image_id.nunique()} of {frames} frames")
        tracks, doubts, summary = clean(table, size, fps)
        h5 = dict(key="df_with_missing", format="table", mode="w")
        to_dlc(table, scorer).to_hdf(files["raw"], **h5)
        to_dlc(tracks, scorer).to_hdf(files["filtered"], **h5)
        doubts.to_csv(files["doubts"], index=False)
        details = {
            "video": str(video.resolve()),
            "model": model.info,
            "version": model.version,
            "frames": frames,
            "fps": fps,
            "damaged": raw and is_damaged(video),
            "sure": SURE,
            "points": summary.set_index("keypoint").round(4).to_dict("index"),
            **table.attrs,
        }
        files["summary"].write_text(json.dumps(details, indent=1))
        if clip:
            wide = tracks.pivot(index="image_id", columns="keypoint", values=["x", "y"])
            length = round(CLIP_SECONDS * fps)
            moments = choose_moments(doubts, frames, length)
            body = body_length(wide["x"], wide["y"], size)
            write_clip(
                files["clip"],
                playable,
                tracks,
                moments,
                length=length,
                fps=fps,
                body=body,
            )
        else:
            del files["clip"]
    return files


def report(files: dict[str, Path]) -> str:
    """A few lines on how well the main points were found, and where to look."""
    details = json.loads(files["summary"].read_text())
    frames, fps = details["frames"], details["fps"]
    minutes, seconds = divmod(round(frames / fps), 60)
    lines = [
        f"{details['video']}: {frames} frames, {minutes}:{seconds:02} at {fps:g} "
        f"frames a second, {details['version']}"
    ]
    if details["damaged"]:
        lines.append(
            "  DAMAGED: parts of this recording cannot be read, so frames may be lost "
            "and later ones have too low a number. Compare the number of frames with "
            "the recording's times before using them"
        )
    for k in CORE:
        p = details["points"][k]
        lines.append(
            f"  {k:10s} found {p['found']:6.1%}  filled {p['filled']:6.1%}  "
            f"missing {p['missing']:6.1%}  jumps {p['jumps']:.0f}"
        )
    dark = details.get("frames_without_scene")
    if dark:
        lines.append(
            f"  empty scene unknown in {dark} frames, where the light was rare"
        )
    return "\n".join([*lines, *(f"  {what}: {path}" for what, path in files.items())])
