"""Make a new version of a model that learned one animal or rig."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from rat_pose.adaptation import adapt_finder, adapt_pose, finder_entries, mix_frames
from rat_pose.coco import BodyLengths, body_lengths, to_coco
from rat_pose.labelling import outdated, read_labels
from rat_pose.model import Model, check_name, save_model
from rat_pose.recordings import (
    files_beside,
    load_picture,
    recording,
    require_one_each,
    rewindable,
    save_images,
    shares,
)
from rat_pose.tracks import SURE, confirmed
from rat_pose.train import uses_scene
from rat_pose.training_data import hide_led_blanks

STEPS, RATE = 500, 3e-5  # of adapting; see docs/notes.md
FINDER_STEPS, FINDER_RATE = 300, 3e-5  # the same for the rat finder
FINDER_FRAMES = 50  # of its own tracks; 300 taught the rat finder no more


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
        frames = {image_id: load_picture(path) for image_id, path in pairs}
        sizes = {frame.shape for frame in frames.values()}
        sizes |= {typical.shape for *_, typical in scene.states}
        if len(sizes) > 1:
            raise ValueError(
                f"the frames of {labelled.name} are not as large as {films[0]}"
            )
        unknown += save_with_scene(frames, folder, scene)
    paths = [str(Path(folder) / f"{image_id}.png") for image_id in images.image_id]
    return images.assign(path=paths), unknown


def new_folder(out: Path) -> Path:
    """Full path of a model folder to make, whose name must be valid and not taken."""
    out = Path(out).resolve()
    check_name(out.name)
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    return out


def teach_boxes(
    model: Model,
    images: pd.DataFrame,
    points: pd.DataFrame,
    lengths: BodyLengths,
    work: Path,
    *,
    device: str,
    seed: int,
) -> tuple[Path, int]:
    """Continue the model's rat finder on these frames.

    Returns
    -------
    finder : Path
        The new weights, or the model's own if no frame says how far the rat reaches.
    learned : int
        How many of the frames do.
    """
    boxes = finder_entries(images, points, lengths, steps=FINDER_STEPS, seed=seed)
    if not boxes:
        return model.finder, 0
    finder = adapt_finder(
        work / "finder",
        boxes,
        model.config,
        model.finder,
        FINDER_RATE,
        seed=seed,
        device=device,
    )
    return finder, len({image["file_name"] for image in boxes["images"]})


def adapt(
    model: Model,
    projects: list[Path],
    animal: str,
    out: Path,
    device: str,
    *,
    seed: int = 0,
    keep_finder: bool = False,
    checked: bool = False,
    new_hips: bool = False,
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
    checked : bool
        Drafts in which nothing was changed were looked at, see ``read_labels``.
    new_hips : bool
        The hips are on the haunch in every project, see ``outdated``.
    """
    out = new_folder(out)
    images, points = read_labels(projects, animal, checked=checked)
    untaught = outdated(points, new_hips=new_hips)
    nothing = pd.DataFrame({"image_id": [], "keypoint": []})
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f"{out.name}-") as folder:
        work, shown, notes = Path(folder), images, {}
        if uses_scene(yaml.safe_load(model.config.read_text())):
            (work / "scene").mkdir()
            shown, unknown = add_empty_scene(images, work / "scene")
            notes["frames_without_scene"] = unknown
        lengths = body_lengths(images, points)
        new = to_coco(
            shown,
            hide_led_blanks(images, points, nothing),
            lengths,
            tail_room=True,
            untaught=untaught,
        )
        mixed = mix_frames(new, None, STEPS, 0, seed=seed)
        pose = adapt_pose(
            work / "pose",
            mixed,
            model.config,
            model.pose,
            RATE,
            seed=seed,
            device=device,
        )
        finder, learned = model.finder, 0
        if not keep_finder:
            finder, learned = teach_boxes(
                model, images, points, lengths, work, device=device, seed=seed
            )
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
            frames_as_drafted=int(images.as_drafted.sum()),
            finder_frames=learned,
            left_out=untaught.keypoint.value_counts().sort_index().to_dict(),
            settings={
                "steps": STEPS,
                "rate": RATE,
                "seed": seed,
                "finder_steps": FINDER_STEPS if learned else 0,
                "finder_rate": FINDER_RATE,
            },
            **notes,
        )


def confirmed_frames(
    tracked: Path, animal: str, n: int, folder: Path, *, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Save up to ``n`` frames of one tracked video in which the model found the rat.

    Parameters
    ----------
    tracked : Path
        A ``_summary.json`` that ``track`` wrote. The tracks beside it are read as the
        model made them, before any cleaning.

    Returns
    -------
    images, points : pd.DataFrame
        With the columns that ``rat_pose.coco.to_coco`` needs. The points are the
        model's own, where it was sure of them.
    share : float
        Of all frames, how many ``rat_pose.tracks.confirmed`` accepts.
    """
    details = json.loads(Path(tracked).read_text())
    video = recording(details)
    raw = pd.read_hdf(files_beside(tracked)["raw"]).droplevel("scorer", axis=1)
    x, y, c = (raw.xs(v, axis=1, level="coords") for v in ("x", "y", "likelihood"))
    found = confirmed(x, y, c)
    wanted = found[found].sample(min(n, int(found.sum())), random_state=seed)
    frames = sorted(wanted.index)
    names = save_images(video, frames, folder)
    ids = [f"{video.stem}_{frame}" for frame in frames]
    height, width = load_picture(folder / names[0]).shape[:2] if names else (0, 0)
    images = pd.DataFrame(
        {
            "image_id": ids,
            "path": [str(folder / name) for name in names],
            "width": width,
            "height": height,
            "video": video.stem,
            "animal": animal,
            "environment": None,
        }
    )
    placed = (c.loc[frames] >= SURE).to_numpy()
    at = np.nonzero(placed)
    points = pd.DataFrame(
        {
            "image_id": np.array(ids, dtype=object)[at[0]],
            "keypoint": c.columns.to_numpy()[at[1]],
            "x": x.loc[frames].to_numpy()[placed],
            "y": y.loc[frames].to_numpy()[placed],
            "state": "placed",
        }
    )
    return images, points, float(found.mean())


def teach_finder(
    model: Model,
    tracked: list[Path],
    animal: str,
    out: Path,
    device: str,
    *,
    n: int = FINDER_FRAMES,
    seed: int = 0,
) -> Model:
    """Make a new version of ``model`` whose rat finder learned a rig from its tracks.

    Nobody labels anything: the finder learns the frames in which the pose model was
    sure of the rat, with a box around the points placed there. That is enough where
    the finder is on the rat in some frames and on equipment in the others. The pose
    model is not changed, because learning from its own points made it worse elsewhere.

    Parameters
    ----------
    tracked : list of Path
        The ``_summary.json`` files that ``track`` wrote with ``model``.
    out : Path
        New model folder. Its name becomes the name of the version.
    n : int
        Number of frames over all videos together. A video gives fewer than its share
        if the model was sure of the rat in fewer.

    Raises
    ------
    ValueError
        If the model was sure of the rat in no frame, so that there is nothing to learn,
        if another version made the tracks, or for the reasons of ``require_one_each``.
    """
    out = new_folder(out)
    results = [json.loads(Path(file).read_text()) for file in tracked]
    for details in results:
        if details["version"] != model.version:
            raise ValueError(
                f"{details['video']} was tracked with {details['version']}: give "
                f"the results of this model, {model.version}"
            )
    require_one_each(results, "give only one of them")
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f"{out.name}-") as folder:
        work, parts, sure = Path(folder), [], {}
        given = zip(tracked, results, shares(n, len(tracked)), strict=True)
        for i, (summary, details, share) in enumerate(given):
            pictures = work / f"frames{i}"
            pictures.mkdir()
            *tables, found = confirmed_frames(
                summary, animal, share, pictures, seed=seed
            )
            parts.append(tables)
            sure[details["video"]] = round(found, 4)
        images, points = (
            pd.concat(t, ignore_index=True) for t in zip(*parts, strict=True)
        )
        if images.empty:
            raise ValueError(
                "the model is sure of the rat in no frame of these videos, so the rat "
                "finder has nothing to learn from: label frames for it (pick-frames)"
            )
        lengths = body_lengths(images, points)
        finder, _ = teach_boxes(
            model, images, points, lengths, work, device=device, seed=seed
        )
        return save_model(
            out,
            out.name,
            model.config,
            model.pose,
            finder,
            parent=model.version,
            animal=animal,
            tracks=[str(Path(p).resolve()) for p in tracked],
            frames=sorted(images.image_id),
            confirmed=sure,
            settings={
                "steps": 0,
                "seed": seed,
                "finder_steps": FINDER_STEPS,
                "finder_rate": FINDER_RATE,
            },
        )
