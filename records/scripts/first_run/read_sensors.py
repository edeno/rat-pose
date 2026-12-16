"""Save gyroscope, accelerometer, port events and frame times of the validation recordings.

Separates the two signals where the gyroscope channels hold both (sensor_interleaved.py).
Run with: uv run --with h5py python read_sensors.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from rat_pose.lab import lab_settings

GYRO, ACCEL = 0.061, 6.1e-5  # deg/s and g per count
OUT = Path("runs/sensors")
NAMES = ["RS4520250729_", "RS4520250804_", "SC13120251116_", "SC14220260526_"]
BLOCK = 20_000_000


def changes(stamps, data, interleaved):
    """Return time, gyroscope and accelerometer at each new sample of one block."""
    if not interleaved:
        new = np.flatnonzero((np.diff(data, axis=0) != 0).any(axis=1)) + 1
        return stamps[new], data[new, 3:] * GYRO, data[new, :3] * ACCEL
    at = np.flatnonzero((data[:, 3:] != 0).any(axis=1))
    t, v = stamps[at], data[at, 3:]
    gap = np.diff(t, prepend=-np.inf, append=np.inf)
    first = np.flatnonzero((gap[:-1] > 0.005) & (gap[1:] < 0.005))
    return t[first + 1], v[first + 1] * GYRO, v[first] * ACCEL


def row(stamps, time):
    """First row at or after ``time``."""
    low, high = 0, len(stamps)
    while low < high:
        mid = (low + high) // 2
        low, high = (mid + 1, high) if stamps[mid] < time else (low, mid)
    return low


def read(name):
    """Save one recording; only the first run of the very long ones."""
    out, lines = {}, [name]
    with h5py.File(f"{lab_settings()['raw']}/{name}.nwb", "r") as h:
        series = h["processing/analog/analog/analog"]
        stamps, start, n = series["timestamps"], 0, len(series["timestamps"])
        if n > 1e9:
            start = row(stamps, h["intervals/epochs/start_time"][1] - 5)
            n = row(stamps, h["intervals/epochs/stop_time"][1] + 5)
        parts = []
        interleaved = None
        for a in range(start, n, BLOCK):
            data = series["data"][a : min(a + BLOCK, n), 12:18]
            stamps = series["timestamps"][a : min(a + BLOCK, n)]
            zero = not data[:, :3].any()
            if interleaved is None:
                interleaved = zero
            elif interleaved != zero:
                lines.append(f"  storage differs in the block at {a}")
            parts.append(changes(stamps, data, zero))
        t, gyro, accel = (np.concatenate(p) for p in zip(*parts, strict=True))
        out |= {"t": t, "gyro": gyro, "accel": accel}
        epochs = h["intervals/epochs"]
        out["epochs"] = np.c_[epochs["start_time"][:], epochs["stop_time"][:]]
        for i, (a, b) in enumerate(out["epochs"]):
            k = (t >= a) & (t <= b)
            if k.sum() < 100:
                lines.append(f"  epoch {i + 1}: {k.sum()} samples")
                continue
            size = np.linalg.norm(accel[k], axis=1)
            lines.append(
                f"  epoch {i + 1}: {k.sum() / (b - a):.0f}/s"
                f" size {np.percentile(size, [5, 50, 95]).round(2)} g,"
                f" up {np.median(accel[k], axis=0).round(2)},"
                f" gyro offset {np.median(gyro[k], axis=0).round(1)}"
                f" std {gyro[k].std(axis=0).round(0)}"
            )
        videos = h["processing/video_files/video"]
        for k in videos:
            out[f"video:{k}"] = videos[k]["timestamps"][:]
        events = h["processing/behavior/behavioral_events"]
        for k in events:
            if 20 < events[k]["data"].shape[0] < 20000:
                out[f"event:{k}"] = np.c_[
                    events[k]["timestamps"][:], events[k]["data"][:]
                ]
    np.savez_compressed(OUT / f"{name}.npz", **out)
    return "\n".join(lines)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for text in pool.map(read, sys.argv[1:] or NAMES):
            print(text, flush=True)
