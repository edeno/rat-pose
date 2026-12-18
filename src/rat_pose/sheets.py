"""Contact sheets: labelled frames drawn side by side for checking by eye."""

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

COLORS = {
    "greenLED": "lime",
    "redLED_C": "red",
    "tailBase": "yellow",
    "nose": "magenta",
    "head": "cyan",
    "back": "orange",
}


def contact_sheet(
    images: pd.DataFrame, points: pd.DataFrame, columns: int = 6, tile: int = 300
) -> Image.Image:
    """Draw each image with its placed points. ``images`` may have a ``title``."""
    rows = -(-len(images) // columns)
    height = tile + 16
    sheet = Image.new("RGB", (columns * tile, rows * height))
    draw = ImageDraw.Draw(sheet)
    placed = points[points.state == "placed"]
    by_image = dict(iter(placed.groupby("image_id")))
    for i, row in enumerate(images.itertuples()):
        left, top = (i % columns) * tile, (i // columns) * height
        with Image.open(row.path) as image:
            frame = image.convert("RGB")
        frame.thumbnail((tile - 4, tile - 4))
        scale = frame.width / row.width
        sheet.paste(frame, (left, top + 14))
        draw.text((left + 2, top + 1), str(getattr(row, "title", row.video))[:48])
        for p in by_image.get(row.image_id, placed.iloc[:0]).itertuples():
            x, y = left + p.x * scale, top + 14 + p.y * scale
            color = COLORS.get(p.keypoint, "white")
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], outline=color, width=2)
    return sheet


def video_sheets(
    images: pd.DataFrame, points: pd.DataFrame, out: Path, per_sheet: int = 48
) -> list[Path]:
    """Write sheets showing one frame from every video, grouped by project."""
    out.mkdir(parents=True, exist_ok=True)
    first = images.assign(project=images.source_projects.str[0])
    first = first.sort_values(["project", "video", "image_id"])
    first = first.drop_duplicates("video").reset_index(drop=True)
    first["title"] = first.index.astype(str) + " " + first.video
    paths = []
    for start in range(0, len(first), per_sheet):
        path = out / f"videos_{start:04d}.png"
        sheet = contact_sheet(first.iloc[start : start + per_sheet], points, columns=8)
        sheet.save(path)
        paths.append(path)
    columns = ["title", "project", "environment", "view"]
    first[columns].to_csv(out / "index.csv", index_label="number")
    return paths
