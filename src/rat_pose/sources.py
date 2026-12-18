"""Read human labels from DeepLabCut projects without changing them."""

import hashlib
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image

_REPORT_COLUMNS = ["path", "problem", "detail"]


def parse_dlc_csv(path: Path) -> pd.DataFrame:
    """Read the placed points from a ``CollectedData_*.csv``.

    DeepLabCut writes the image path in either one column or three.

    Returns
    -------
    pd.DataFrame
        Columns image_name, source_keypoint, x, y. Blank points have no row.
    """
    table = pd.read_csv(path, header=None, dtype=str, low_memory=False)
    labels = table[0].tolist()
    if "bodyparts" not in labels or "coords" not in labels:
        raise ValueError("no bodyparts or coords header")
    if "individuals" in labels:
        raise ValueError("multi-animal labels are not supported")
    coords_row = labels.index("coords")
    coords = table.iloc[coords_row]
    first = int((coords == "x").to_numpy().argmax())
    names = table.iloc[labels.index("bodyparts"), first:].tolist()
    if coords[first:].tolist() != ["x", "y"] * (len(names) // 2):
        raise ValueError("coords header is not x, y pairs")

    body = table.iloc[coords_row + 1 :]
    images = body[first - 1].str.replace("\\", "/").str.rsplit("/", n=1).str[-1]
    values = body.iloc[:, first:].astype(float).to_numpy()
    points = pd.DataFrame(
        {
            "image_name": images.repeat(len(names) // 2).to_numpy(),
            "source_keypoint": names[::2] * len(body),
            "x": values[:, ::2].ravel(),
            "y": values[:, 1::2].ravel(),
        }
    )
    return points.dropna(subset=["x", "y"]).reset_index(drop=True)


def find_projects(roots: Iterable[Path]) -> list[Path]:
    """List project folders one or two levels below each root.

    Raises
    ------
    FileNotFoundError
        If a root is absent. Building without a disk that is not mounted would drop its
        labels from the dataset.
    """
    roots = [Path(root) for root in roots]
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"label folder {root} is missing")
    found = {
        config.parent
        for root in roots
        for pattern in ("*/config.yaml", "*/*/config.yaml")
        for config in root.glob(pattern)
    }
    return sorted(found)


def _unreadable_folders(roots: Iterable[Path]) -> list[Path]:
    """Project and label folders we may not open. ``glob`` skips them silently."""
    levels = ("*", "*/*", "*/labeled-data/*", "*/*/labeled-data/*")
    folders = {f for root in roots for level in levels for f in Path(root).glob(level)}
    return sorted(
        f for f in folders if os.path.isdir(f) and not os.access(f, os.R_OK | os.X_OK)
    )


def read_image(path: Path) -> dict:
    """Size, path and id of an image file. The id is the MD5 of the file."""
    data = path.read_bytes()
    with Image.open(BytesIO(data)) as image:
        width, height = image.size
    return {
        "image_id": hashlib.md5(data).hexdigest(),
        "width": width,
        "height": height,
        "path": str(path),
    }


def read_project(project: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every label in one project. See ``read_sources`` for the two tables."""
    tables, problems = [], []
    for h5 in sorted(project.glob("labeled-data/*/CollectedData_*.h5")):
        if not h5.with_suffix(".csv").exists():
            problems.append((str(h5), "labels only in h5", ""))
    for csv in sorted(project.glob("labeled-data/*/CollectedData_*.csv")):
        try:
            points = parse_dlc_csv(csv)
        except (OSError, ValueError, pd.errors.ParserError) as error:
            problems.append((str(csv), "unreadable csv", repr(error)))
            continue
        images = {}
        for name in points.image_name.unique():
            try:
                images[name] = read_image(csv.parent / name)
            except FileNotFoundError:
                problems.append((str(csv.parent / name), "missing image", ""))
            except OSError as error:
                problems.append(
                    (str(csv.parent / name), "unreadable image", repr(error))
                )
        points = points[points.image_name.isin(images)]
        if points.empty:
            continue
        details = pd.DataFrame.from_dict(images, orient="index")
        points = points.join(details, on="image_name")
        inside = points.x.between(0, points.width) & points.y.between(0, points.height)
        for p in points[~inside].itertuples():
            detail = f"{p.source_keypoint} at ({p.x:.0f}, {p.y:.0f})"
            problems.append((p.path, "point outside image", detail))
        tables.append(
            points[inside].assign(
                source_project=str(project),
                folder=csv.parent.name,
                labeler=csv.stem.removeprefix("CollectedData_"),
            )
        )
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return table, pd.DataFrame(problems, columns=_REPORT_COLUMNS)


def read_sources(
    roots: Iterable[Path], workers: int = 12
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every label in every project.

    Returns
    -------
    sources : pd.DataFrame
        One row per placed point per project.
    report : pd.DataFrame
        Files and points that could not be used, with the reason.
    """
    roots = list(roots)
    projects = find_projects(roots)
    closed = pd.DataFrame({"path": map(str, _unreadable_folders(roots))})
    closed = closed.assign(problem="folder not readable", detail="")
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(read_project, projects))
    tables = [t for t, _ in results if not t.empty]
    report = pd.concat([closed, *(r for _, r in results)], ignore_index=True)
    return pd.concat(tables, ignore_index=True), report
