"""Prepare frames for Claude to label, and read the labels back."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from rat_pose.keypoints import KEYPOINTS


@dataclass(frozen=True)
class Crop:
    """A square of an image, drawn ``size`` pixels wide.

    ``x`` and ``y`` are the square's top left corner and ``side`` its width, in original
    image pixels. Labels refer to pixel centres, so pixel 0 covers -0.5 to 0.5.
    """

    x: float
    y: float
    side: float
    size: int = 800

    def from_image(self, xy: np.ndarray) -> np.ndarray:
        """Original pixels to crop pixels. Both are ``(n_points, 2)``."""
        corner = np.array([self.x, self.y])
        return (np.asarray(xy, float) + 0.5 - corner) * self.size / self.side - 0.5

    def to_image(self, xy: np.ndarray) -> np.ndarray:
        """Crop pixels to original pixels. Both are ``(n_points, 2)``."""
        corner = np.array([self.x, self.y])
        return (np.asarray(xy, float) + 0.5) * self.side / self.size + corner - 0.5

    def render(self, image: Image.Image, *, brighten: bool = True) -> Image.Image:
        """Draw the crop with a ruler mark every 100 pixels.

        Brightening shows a dark rat, but hides the shape of its lights.
        """
        corners = (self.x, self.y, self.x + self.side, self.y + self.side)
        scale = self.side / self.size
        picture = image.convert("RGB").transform(
            (self.size, self.size),
            Image.Transform.AFFINE,
            (scale, 0, corners[0], 0, scale, corners[1]),
            Image.Resampling.BICUBIC,
        )
        if brighten:
            pixels = np.asarray(picture, float)
            white = max(np.percentile(pixels, 99), 1)
            pixels = np.clip(pixels / white, 0, 1) ** 0.55 * 255
            picture = Image.fromarray(pixels.astype(np.uint8))
        draw = ImageDraw.Draw(picture)
        for mark in range(100, self.size, 100):
            draw.line([mark, 0, mark, 8], fill="yellow")
            draw.line([0, mark, 8, mark], fill="yellow")
            draw.text((mark + 2, 0), str(mark), fill="yellow")
            draw.text((10, mark - 5), str(mark), fill="yellow")
        return picture


def choose_crop(
    xy: np.ndarray, body_length: float, rng: np.random.Generator, size: int = 800
) -> Crop:
    """A crop that holds all points ``(n_points, 2)``, with the rat off centre.

    The random offset keeps the crop itself from giving the labels away.
    """
    xy = np.asarray(xy, float)
    span = max(np.ptp(xy, axis=0).max() * 1.5, body_length * 1.8)
    middle = (xy.min(0) + xy.max(0)) / 2 + rng.uniform(-0.15, 0.15, 2) * span
    x, y = middle - span / 2
    return Crop(x, y, side=span, size=size)


def parse_draft(text: str, crops: dict[str, Crop]) -> pd.DataFrame:
    """Read drafted labels and return them in original image pixels.

    Parameters
    ----------
    text
        JSON: ``{"frames": {frame: {keypoint: {"state", "x", "y", "confidence"}}}}``,
        in crop pixels. ``state`` is "placed" or "hidden"; hidden points need no x, y.
    crops
        Crop of each frame that must be in the draft.
    """
    frames = json.loads(text)["frames"]
    if set(frames) != set(crops):
        raise ValueError(f"frames differ: {sorted(set(frames) ^ set(crops))}")
    rows = []
    for frame, labels in frames.items():
        for name, label in labels.items():
            if name not in KEYPOINTS:
                raise ValueError(f"{frame}: unknown keypoint {name}")
            x = y = np.nan
            if label["state"] == "placed":
                if "x" not in label or "y" not in label:
                    raise ValueError(f"{frame}: {name} has no coordinates")
                last = crops[frame].size - 1
                if not (0 <= label["x"] <= last and 0 <= label["y"] <= last):
                    raise ValueError(f"{frame}: {name} is outside the crop")
                x, y = crops[frame].to_image(np.array([[label["x"], label["y"]]]))[0]
            elif label["state"] != "hidden":
                raise ValueError(f"{frame}: {name} has state {label['state']}")
            rows.append((frame, name, label["state"], x, y, label["confidence"]))
    columns = ["image_id", "keypoint", "state", "x", "y", "confidence"]
    return pd.DataFrame(rows, columns=columns)


def choose_trial_frames(
    images: pd.DataFrame, points: pd.DataFrame, n: int, seed: int = 0
) -> list[str]:
    """Pick ``n`` training frames spread over keypoints, animals and videos.

    Each step takes the frame whose keypoints, animal and video have been picked least.
    """
    frames = images[images.split == "train"].sort_values("image_id")
    frames = frames.sample(frac=1, random_state=seed).reset_index(drop=True)
    has = pd.crosstab(points.image_id, points.keypoint).reindex(frames.image_id)
    has = (has.fillna(0) > 0).to_numpy(float)
    animal = pd.factorize(frames.animal)[0]
    video = pd.factorize(frames.video)[0]
    keypoints = np.zeros(has.shape[1])
    animals, videos = np.zeros(animal.max() + 1), np.zeros(video.max() + 1)
    available = np.ones(len(frames), bool)
    chosen = []
    for _ in range(n):
        value = has @ (1 / (1 + keypoints))
        value = value / (1 + animals[animal]) / (1 + videos[video])
        best = int(np.where(available, value, -1).argmax())
        available[best] = False
        keypoints += has[best]
        animals[animal[best]] += 1
        videos[video[best]] += 1
        chosen.append(frames.image_id[best])
    return chosen
