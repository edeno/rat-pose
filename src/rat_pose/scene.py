"""Show the pose model what differs from the scene without the rat.

Tubes, cables and track edges can look like a tail in one picture, but they do not move.
The typical picture of a video hardly shows the rat, and each frame's difference from it
is given to the pose model as a fourth channel beside the colours. An all-zero channel
means that the empty scene is not known.

Importing this module makes ``HRNetWithScene`` known to DeepLabCut.
"""

import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from deeplabcut.pose_estimation_pytorch.data.preprocessor import LoadImage
from deeplabcut.pose_estimation_pytorch.models.backbones.base import BACKBONES
from deeplabcut.pose_estimation_pytorch.models.backbones.hrnet import HRNet
from deeplabcut.pose_estimation_pytorch.task import Task

MIN_FRAMES = 5  # fewer still show the rat in their median
LIGHT_STEP = 1.15  # a larger jump in brightness is another state of the room's light
FORGET = 0.1  # share of training pictures shown without the empty scene
VIDEO_FRAMES = 60  # spread over a video to find its empty scene


class EmptyScene:
    """The typical picture of a video, for each state of the light.

    Parameters
    ----------
    frames : np.ndarray
        Shape (n_frames, height, width, 3), 8 bit, spread over the video.
    """

    def __init__(self, frames: np.ndarray) -> None:
        light = np.array([self._light(frame) for frame in frames])
        order = np.argsort(light)
        jumps = np.flatnonzero(light[order][1:] > LIGHT_STEP * light[order][:-1]) + 1
        self.states = []  # darkest, brightest, and the median rounded down and up
        for g in np.split(order, jumps):
            if len(g) >= MIN_FRAMES:
                typical = np.median(frames[g], axis=0)
                around = [
                    edge(typical).astype(np.uint8) for edge in (np.floor, np.ceil)
                ]
                self.states.append((light[g].min(), light[g].max(), *around))

    @staticmethod
    def _light(frame: np.ndarray) -> float:
        # the mean, much faster than numpy's; the 1 keeps noise in black frames small
        return sum(cv2.sumElems(frame)) / frame.size + 1

    def difference(self, frame: np.ndarray) -> np.ndarray:
        """Largest difference over the colours, shape (height, width), 8 bit.

        All zero when the frame's light was not seen often enough.
        """
        light = self._light(frame)
        for low, high, down, up in self.states:
            if low / LIGHT_STEP <= light <= high * LIGHT_STEP:
                # subtracting stops at 0, so this is the distance, rounded down
                gap = cv2.max(cv2.subtract(frame, up), cv2.subtract(down, frame))
                red, green, blue = cv2.split(gap)
                return cv2.max(cv2.max(red, green), blue)
        return np.zeros(frame.shape[:2], np.uint8)


def spread_frames(video: Path, n: int = VIDEO_FRAMES) -> np.ndarray:
    """Up to ``n`` RGB frames evenly spread over a video."""
    film = cv2.VideoCapture(str(video))
    total, frames = int(film.get(cv2.CAP_PROP_FRAME_COUNT)), []
    for index in np.unique(np.linspace(0, total - 1, n).astype(int)):
        film.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = film.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not frames:
        raise ValueError(f"no frame of {video} can be read")
    return np.stack(frames)


def save_with_scene(
    frames: dict[str, np.ndarray], folder: Path, scene: EmptyScene
) -> int:
    """Write pictures with their scene channel as ``folder/NAME.png``.

    Parameters
    ----------
    frames : dict
        Pictures as OpenCV reads them, by name.

    Returns
    -------
    int
        How many have no known scene.
    """
    unknown = 0
    for name, frame in frames.items():
        difference = scene.difference(frame[..., ::-1])
        unknown += not difference.any()
        cv2.imwrite(str(Path(folder) / f"{name}.png"), np.dstack([frame, difference]))
    return unknown


def load_with_scene(path: str | Path, color_mode: str = "RGB") -> np.ndarray:
    """Read a picture that has its difference from the empty scene as alpha channel."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f"{path} is not a picture with a scene channel")
    return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA) if color_mode == "RGB" else image


class SceneTransform:
    """Give the colours all image changes, and the scene channel only the movements.

    Parameters
    ----------
    transform : albumentations.Compose
    forget : float
        How often the scene channel is blanked, so that a model in training also learns
        to do without.
    """

    def __init__(self, transform, forget: float = 0.0) -> None:
        self.transform, self.forget = transform, forget

    def __call__(self, image: np.ndarray, **targets) -> dict:
        scene = image[..., 3]
        if random.random() < self.forget:
            scene = np.zeros_like(scene)
        result = self.transform(image=image[..., :3], mask=scene, **targets)
        # the root spreads out the small differences of dark videos
        scene = 4 * np.sqrt(result.pop("mask").astype(np.float32) / 255)
        result["image"] = np.dstack([result["image"].astype(np.float32), scene])
        return result


@BACKBONES.register_module
class HRNetWithScene(HRNet):
    """HRNet with a fourth input channel, which starts without any influence."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        colour = self.model.conv1
        wider = torch.nn.Conv2d(
            4,
            colour.out_channels,
            colour.kernel_size,
            colour.stride,
            colour.padding,
            bias=colour.bias is not None,
        )
        wider.load_state_dict(self._widen(colour.state_dict(), "weight"))
        self.model.conv1 = wider
        self.register_load_state_dict_pre_hook(
            lambda module, state, prefix, *_: self._widen(
                state, f"{prefix}model.conv1.weight"
            )
        )

    @staticmethod
    def _widen(state: dict, name: str) -> dict:
        weight = state.get(name)
        if weight is not None and weight.shape[1] == 3:
            state[name] = torch.cat([weight, torch.zeros_like(weight[:, :1])], dim=1)
        return state


class LoadWithScene(LoadImage):
    """Prepare frames for the pose model, with their scene channel.

    Files must have the channel already; frames of a video get it from ``scene``.
    """

    def __init__(self, scene: EmptyScene | None = None) -> None:
        super().__init__("RGB")
        self.scene = scene
        self.unknown = 0  # video frames so far whose light the scene does not know

    def __call__(self, image, context):
        if isinstance(image, (str, Path)):
            image = load_with_scene(image)
        elif self.scene is None:
            raise TypeError("a video frame needs the empty scene of its video")
        else:
            difference = self.scene.difference(image)
            self.unknown += not difference.any()
            image = cv2.merge([image, difference])
        return super().__call__(image, context)


def show_scene(pose_runner, scene: EmptyScene | None = None) -> LoadWithScene:
    """Let a DeepLabCut pose runner prepare its input with the scene channel.

    Returns the step that adds the channel, which counts the frames without one.
    """
    steps = pose_runner.preprocessor.components
    steps[0] = LoadWithScene(scene)
    for step in steps:
        if hasattr(step, "transform"):
            step.transform = SceneTransform(step.transform)
    return steps[0]


def scene_images(images: pd.DataFrame, data: Path) -> pd.DataFrame:
    """The same images, read from the copies with a scene channel."""
    folder = Path(data).resolve() / "with_scene"
    paths = [str(folder / f"{image_id}.png") for image_id in images.image_id]
    missing = [path for path in paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing, such as {missing[0]}")
    return images.assign(path=paths)


def train_with_scene(loader, config, device: str, transform, **options) -> None:
    """DeepLabCut's pose training, on images that have the scene channel.

    Parameters
    ----------
    transform : albumentations.Compose
        Image changes for training.
    options
        Passed on to DeepLabCut's ``train``.
    """
    from deeplabcut.pose_estimation_pytorch.apis.training import train
    from deeplabcut.pose_estimation_pytorch.data import dataset
    from deeplabcut.pose_estimation_pytorch.data.transforms import build_transforms

    plain = build_transforms(config["data"]["inference"])
    usual, dataset.load_image = dataset.load_image, load_with_scene
    try:
        train(
            loader,
            config,
            Task.TOP_DOWN,
            device=device,
            transform=SceneTransform(transform, FORGET),
            inference_transform=SceneTransform(plain),
            **options,
        )
    finally:
        dataset.load_image = usual
