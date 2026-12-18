"""A model that is ready to use: one folder with the weights, settings and origin."""

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

INFO, CONFIG, POSE, FINDER = "model.json", "pytorch_config.yaml", "pose.pt", "finder.pt"


@dataclass(frozen=True)
class Model:
    """Files of a saved model and what is known about it."""

    folder: Path
    info: dict

    @property
    def config(self) -> Path:
        return self.folder / CONFIG

    @property
    def pose(self) -> Path:
        return self.folder / POSE

    @property
    def finder(self) -> Path:
        return self.folder / FINDER

    @property
    def version(self) -> str:
        """The name and a checksum of both parts' weights, to save with every track."""
        md5 = self.info["md5"]
        both = hashlib.md5((md5[POSE] + md5[FINDER]).encode()).hexdigest()
        return f"{self.info['name']}-{both[:8]}"


def _md5(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest()


def check_name(name: str) -> None:
    """Refuse a model name that would not work inside file names."""
    if not name or not all(c.isalnum() or c in "-." for c in name):
        raise ValueError(f"model name {name!r} may only have letters, digits, - and .")


def save_model(
    folder: Path, name: str, config: Path, pose: Path, finder: Path, **notes
) -> Model:
    """Copy a trained model into a new folder.

    Parameters
    ----------
    name : str
        Letters, digits, ``-`` and ``.`` only, because it becomes part of file names.
    config, pose, finder : Path
        Settings of the pose model, and the saved versions of both parts.
    **notes
        Anything worth keeping about where it came from. Must fit in JSON.
    """
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig

    check_name(name)
    folder = Path(folder).resolve()
    folder.mkdir(parents=True)
    shutil.copyfile(pose, folder / POSE)
    shutil.copyfile(finder, folder / FINDER)
    settings = PoseConfig.from_any(config)
    # paths on the computer that trained it
    settings["metadata"]["project_path"] = ""
    settings["metadata"]["pose_config_path"] = ""
    for part in (settings, settings["detector"]):
        part["train_settings"]["weight_init"] = None
    settings.to_yaml(folder / CONFIG, overwrite=True)
    md5 = {file: _md5(folder / file) for file in (POSE, FINDER)}
    info = {"name": name, "md5": md5, **notes}
    (folder / INFO).write_text(json.dumps(info, indent=1))
    return Model(folder, info)


def load_model(folder: Path) -> Model:
    """Open a model folder.

    Raises
    ------
    ValueError
        If the weights are not the ones that were saved, so that a track never names a
        version that did not make it.
    """
    folder = Path(folder).resolve()
    info = json.loads((folder / INFO).read_text())
    for file, expected in info["md5"].items():
        if _md5(folder / file) != expected:
            raise ValueError(f"{folder / file} was changed after it was saved")
    return Model(folder, info)
