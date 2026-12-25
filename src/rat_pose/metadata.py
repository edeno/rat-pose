"""Work out the animal, video and environment of each labelled image."""

import re

import pandas as pd

VideoKey = tuple[str, str, int]

_VIDEO = re.compile(r"((?:19|20)\d{6})_([A-Za-z]+\d*)_(\d+)")
_SESSION = re.compile(r"([A-Za-z]+\d*)((?:19|20)\d{6})")

_SPELLINGS = {
    "sleepbox": "sleep-box",
    "lineartrack": "linear-track",
    "msaze": "maze",
}


def parse_video(folder: str) -> VideoKey | None:
    """Return (date, animal, epoch) from a name like ``20230101_ratA_02_r1``."""
    match = _VIDEO.search(folder)
    return (match[1], match[2].lower(), int(match[3])) if match else None


def unify_environment(name: str | None) -> str | None:
    """Give the many spellings of one environment a single name.

    ``SleepBox``, ``sleep box`` and ``Sleep-box`` all become ``sleep-box``. The
    database entry "none" means the environment was not recorded.
    """
    if not isinstance(name, str):
        return None
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", "-", name.strip())
    unified = re.sub(r"[\s_-]+", "-", words).lower()
    unified = _SPELLINGS.get(unified, unified)
    return None if unified in ("", "none") else unified


def environment_lookup(epochs: pd.DataFrame) -> dict[VideoKey, str]:
    """Map each video to its environment, leaving out ambiguous ones."""
    found: dict[VideoKey, set[str | None]] = {}
    for row in epochs.itertuples():
        match = _SESSION.match(row.nwb_file_name)
        if match:
            key = (match[2], match[1].lower(), int(row.epoch))
            found.setdefault(key, set()).add(unify_environment(row.task_environment))
    return {
        key: name
        for key, names in found.items()
        for name in names
        if len(names) == 1 and name is not None
    }
