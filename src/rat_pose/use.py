"""What people run on their own recordings: track, pick frames to label, adapt."""

import json
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from rat_pose.adaptation import adapt_finder, adapt_pose, finder_entries, mix_frames
from rat_pose.clip import COLORS, CORE, choose_moments, count_doubts, write_clip
from rat_pose.coco import body_lengths, to_coco
from rat_pose.keypoints import KEYPOINTS, name_points
from rat_pose.model import Model, check_name, save_model
from rat_pose.sources import read_project
from rat_pose.tracks import SURE, body_length, clean, to_dlc
from rat_pose.train import hide_led_blanks, uses_scene

STEPS, RATE = 500, 3e-5  # of adapting; see docs/notes.md
FINDER_STEPS, FINDER_RATE = 300, 3e-5  # the same for the rat finder
CLIP_SECONDS = 10
DRAFTED = "drafted.json"  # when each draft was written
APART_SECONDS = 5  # between two frames picked for labelling


@contextmanager
def rewindable(video: Path, fps: float | None, folder: Path) -> Iterator[Path]:
    """The video itself, or a copy in ``folder`` while a raw ``.h264`` one is in use.

    A raw recording has no index, so single frames cannot be looked up in it.
    """
    if video.suffix != ".h264":
        yield video
        return
    with tempfile.TemporaryDirectory(dir=folder) as work:
        copy = Path(work) / f"{video.stem}.mp4"
        command = ["ffmpeg", "-y", "-v", "error", "-framerate", str(fps or 30)]
        command += ["-i", str(video), "-c", "copy", str(copy)]
        subprocess.run(command, check=True)
        yield copy


def track(
    model: Model,
    video: Path,
    out: Path,
    device: str,
    batch: int = 16,
    clip: bool = True,
    fps: float | None = None,
) -> dict[str, Path]:
    """Track one video and write the results to the folder ``out``.

    ``fps`` is needed for a raw ``.h264`` recording, which does not say how fast it was
    filmed. Other videos say so themselves.

    Returns
    -------
    dict
        ``raw``, every point with its confidence, and ``filtered``, with unsure points
        and brief jumps left out and short gaps filled, both as DeepLabCut H5 files.
        ``doubts`` lists the stretches to look at, ``summary`` has the shares of frames
        found and the model's version, and ``clip`` shows three pieces of the video.
    """
    from rat_pose.predict import count_frames, track_video

    raw = video.suffix == ".h264"
    if raw and not fps:
        raise ValueError(f"{video} does not say how fast it was filmed: give --fps")
    out.mkdir(parents=True, exist_ok=True)
    scorer = f"RatPose_{model.version}"
    stem = out / f"{video.stem}{scorer}"
    files = {
        "raw": Path(f"{stem}.h5"),
        "filtered": Path(f"{stem}_filtered.h5"),
        "doubts": Path(f"{stem}_doubts.csv"),
        "summary": Path(f"{stem}_summary.json"),
        "clip": Path(f"{stem}_clip.mp4"),
    }
    with rewindable(video, fps, out) as playable:
        film = cv2.VideoCapture(str(playable))
        size = (
            int(film.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(film.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        # the copy of a raw recording can still say another rate than the one given
        fps = fps if raw else film.get(cv2.CAP_PROP_FPS)
        film.release()
        frames = count_frames(playable)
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
            write_clip(files["clip"], playable, tracks, moments, length, fps, body)
        else:
            del files["clip"]
    return files


def report(files: dict[str, Path]) -> str:
    """A few lines on how well the main points were found, and where to look."""
    details = json.loads(files["summary"].read_text())
    lines = [f"{details['video']}: {details['frames']} frames, {details['version']}"]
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


def choose_label_frames(
    doubts: pd.DataFrame, n_frames: int, fps: float, n: int, seed: int = 0
) -> list[int]:
    """Frames worth labelling: half from doubtful moments and half spread at random.

    Doubtful means that a ``CORE`` point is missing, filled or jumping. Frames are at
    least ``APART_SECONDS`` apart, so short videos may give fewer than ``n``.
    """
    rng = np.random.default_rng(seed)
    doubtful = count_doubts(doubts, n_frames) > 0
    apart = APART_SECONDS * fps
    chosen: list[int] = []
    for pool, wanted in (
        (np.flatnonzero(doubtful), n // 2),
        (np.arange(n_frames), n),
    ):
        for frame in rng.permutation(pool):
            if len(chosen) >= wanted:
                break
            if all(abs(frame - other) >= apart for other in chosen):
                chosen.append(int(frame))
    return sorted(chosen)


def pick_frames(tracked: list[Path], project: Path, n: int, seed: int = 0) -> int:
    """Make a DeepLabCut project with frames to label, drafted by the model.

    Parameters
    ----------
    tracked : list of Path
        The ``_summary.json`` files that ``track`` wrote.
    project : Path
        New folder. Labels are stored under the name "draft" until a person corrects
        them in DeepLabCut.
    n : int
        Number of frames over all videos together.

    Returns
    -------
    int
        Number of frames written.
    """
    project = Path(project).resolve()
    project.mkdir(parents=True)
    names = [k for k in KEYPOINTS if k in COLORS]
    total, videos, drafted = 0, {}, {}
    for i, file in enumerate(tracked):
        details = json.loads(Path(file).read_text())
        stem = str(file).removesuffix("_summary.json")
        doubts = pd.read_csv(f"{stem}_doubts.csv")
        drafts = pd.read_hdf(f"{stem}_filtered.h5").droplevel("scorer", axis=1)
        share = n // len(tracked) + (i < n % len(tracked))
        frames = choose_label_frames(
            doubts, details["frames"], details["fps"], share, seed + i
        )
        video = Path(details["video"])
        folder = project / "labeled-data" / video.stem
        folder.mkdir(parents=True)
        images = _save_images(video, frames, folder)
        xy = drafts.loc[frames, pd.IndexSlice[names, ["x", "y"]]]
        table = pd.DataFrame(
            xy.to_numpy(),
            index=pd.MultiIndex.from_tuples(
                [("labeled-data", video.stem, image) for image in images]
            ),
            columns=pd.MultiIndex.from_product(
                [["draft"], names, ["x", "y"]], names=["scorer", "bodyparts", "coords"]
            ),
        )
        table.to_csv(folder / "CollectedData_draft.csv")
        table.to_hdf(folder / "CollectedData_draft.h5", key="df_with_missing", mode="w")
        drafted[video.stem] = (folder / "CollectedData_draft.csv").stat().st_mtime_ns
        videos[str(video)] = {"crop": "0, 10000, 0, 10000"}
        total += len(frames)
    config = {
        "Task": project.name,
        "scorer": "draft",
        "date": "",
        "multianimalproject": False,
        "identity": None,
        "project_path": str(project),
        "engine": "pytorch",
        "video_sets": videos,
        "bodyparts": names,
        "start": 0,
        "stop": 1,
        "numframes2pick": n,
        "skeleton": [],
        "skeleton_color": "black",
        "pcutoff": SURE,
        "dotsize": 6,
        "alphavalue": 0.7,
        "colormap": "rainbow",
        "TrainingFraction": [0.95],
        "iteration": 0,
        "default_net_type": "resnet_50",
        "default_augmenter": "default",
        "snapshotindex": -1,
        "batch_size": 8,
    }
    (project / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (project / DRAFTED).write_text(json.dumps(drafted))
    return total


def unchecked(project: Path) -> list[str]:
    """Videos whose drafted labels nobody has saved since ``pick_frames`` made them."""
    file = project / DRAFTED
    written = json.loads(file.read_text()) if file.exists() else {}
    labels = {
        v: project / "labeled-data" / v / "CollectedData_draft.csv" for v in written
    }
    return [
        video
        for video, path in labels.items()
        if path.exists() and path.stat().st_mtime_ns == written[video]
    ]


def _save_images(video: Path, frames: list[int], folder: Path) -> list[str]:
    """Save these frames as PNG by reading from the start, which is always exact."""
    film, names, wanted = cv2.VideoCapture(str(video)), [], set(frames)
    for number in range(max(frames, default=-1) + 1):
        if not film.grab():
            raise ValueError(f"{video} ends before frame {number}")
        if number in wanted:
            names.append(f"img{number:07}.png")
            cv2.imwrite(str(folder / names[-1]), film.retrieve()[1])
    return names


def read_labels(projects: list[Path], animal: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the labels of one animal from DeepLabCut projects.

    Returns
    -------
    images, points : pd.DataFrame
        With the columns that ``rat_pose.coco.to_coco`` needs.

    Raises
    ------
    ValueError
        If drafts were not checked, or if a label could not be used, because a person's
        work should not be dropped without a word.
    """
    sources = []
    for project in (Path(p).resolve() for p in projects):
        if videos := unchecked(project):
            raise ValueError(
                f"nobody has checked the drafted labels of {videos} in {project}: "
                "correct and save them in DeepLabCut, or delete their folders"
            )
        table, problems = read_project(project)
        if len(problems):
            raise ValueError(f"cannot use every label:\n{problems.to_string()}")
        if table.empty:
            raise ValueError(f"no labels in {project}")
        sources.append(table)
    table = name_points(pd.concat(sources, ignore_index=True))
    twice = table.duplicated(["image_id", "keypoint"])
    if twice.any():
        raise ValueError(f"a point is labelled twice in {table.path[twice].iloc[0]}")
    images = table.drop_duplicates("image_id")[
        ["image_id", "path", "width", "height", "folder"]
    ].rename(columns={"folder": "video"})
    images = images.assign(animal=animal, environment=None).reset_index(drop=True)
    points = table[["image_id", "keypoint", "x", "y"]].assign(state="placed")
    return images, points.reset_index(drop=True)


def add_empty_scene(images: pd.DataFrame, folder: Path) -> tuple[pd.DataFrame, int]:
    """Save each labelled frame with its scene channel.

    The empty scene comes from the recording, which the project lists under
    ``video_sets`` in its ``config.yaml``.

    Returns
    -------
    images : pd.DataFrame
        The same frames with their new paths.
    unknown : int
        How many are in a light too rare to have an empty scene. Their channel is blank.

    Raises
    ------
    ValueError
        If a recording is not listed, is missing, or has another size than its frames.
    """
    from rat_pose.scene import EmptyScene, save_with_scene, spread_frames

    unknown = 0
    for labelled, group in images.groupby(images.path.map(lambda p: Path(p).parent)):
        settings = labelled.parents[1] / "config.yaml"
        listed = yaml.safe_load(settings.read_text()).get("video_sets") or {}
        films = [Path(v) for v in listed if Path(v).stem == labelled.name]
        if not films or not films[0].exists():
            raise ValueError(
                f"this model looks at the empty scene, so it needs the recording of "
                f"{labelled.name}: give its path under video_sets in {settings}"
            )
        with rewindable(films[0], None, folder) as film:
            scene = EmptyScene(spread_frames(film))
        pairs = zip(group.image_id, group.path, strict=True)
        frames = {image_id: cv2.imread(path) for image_id, path in pairs}
        sizes = {frame.shape for frame in frames.values()}
        sizes |= {typical.shape for *_, typical in scene.states}
        if len(sizes) > 1:
            raise ValueError(
                f"the frames of {labelled.name} are not as large as {films[0]}"
            )
        unknown += save_with_scene(frames, folder, scene)
    paths = [str(Path(folder) / f"{image_id}.png") for image_id in images.image_id]
    return images.assign(path=paths), unknown


def adapt(
    model: Model,
    projects: list[Path],
    animal: str,
    out: Path,
    device: str,
    seed: int = 0,
    keep_finder: bool = False,
) -> Model:
    """Make a new version of ``model`` that also learned one animal's labelled frames.

    ``model`` itself is not changed. The rat finder learns the frames too, which a
    rig it has not seen needs, unless ``keep_finder`` is set or the labels are on the
    head alone.

    Parameters
    ----------
    projects : list of Path
        DeepLabCut projects with corrected labels.
    out : Path
        New model folder. Its name becomes the name of the version.
    """
    out = Path(out).resolve()
    check_name(out.name)
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    images, points = read_labels(projects, animal)
    nothing = pd.DataFrame({"image_id": [], "keypoint": []})
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f"{out.name}-") as work:
        shown, notes = images, {}
        if uses_scene(yaml.safe_load(model.config.read_text())):
            (Path(work) / "scene").mkdir()
            shown, unknown = add_empty_scene(images, Path(work) / "scene")
            notes["frames_without_scene"] = unknown
        lengths = body_lengths(images, points)
        new = to_coco(
            shown, hide_led_blanks(images, points, nothing), lengths, tail_room=True
        )
        mixed = mix_frames(new, None, STEPS, 0, seed)
        pose = adapt_pose(
            Path(work) / "pose",
            mixed,
            model.config,
            model.pose,
            RATE,
            seed,
            device=device,
        )
        finder, boxes = model.finder, None
        if not keep_finder:
            boxes = finder_entries(images, points, lengths, FINDER_STEPS, seed)
        if boxes:
            finder = adapt_finder(
                Path(work) / "finder",
                boxes,
                model.config,
                model.finder,
                FINDER_RATE,
                seed,
                device=device,
            )
        settings = {"steps": STEPS, "rate": RATE, "seed": seed}
        settings |= {"finder_steps": FINDER_STEPS if boxes else 0}
        settings |= {"finder_rate": FINDER_RATE}
        return save_model(
            out,
            out.name,
            model.config,
            pose,
            finder,
            parent=model.version,
            animal=animal,
            labels=[str(Path(p).resolve()) for p in projects],
            frames=sorted(images.image_id),
            settings=settings,
            **notes,
        )
