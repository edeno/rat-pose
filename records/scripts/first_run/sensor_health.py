"""Is the headstage motion sensor usable? Second epoch (a run) of each validation recording.

Units and held-sample removal follow https://github.com/edeno/trodestrack (3f70939):
gyroscope 0.061 deg/s and accelerometer 0.000061 g per count, refreshed at about 104 Hz.
Run with: uv run --with h5py python sensor_health.py
"""

import h5py
import numpy as np

from rat_pose.lab import lab_settings

NAMES = ["RS4520250729_", "RS4520250804_", "SC13120251116_", "SC14220260526_"]
for name in [*NAMES, "SC14220260527_"]:
    with h5py.File(f"{lab_settings()['raw']}/{name}.nwb", "r") as h:
        series = h["processing/analog/analog/analog"]
        stamps, data = series["timestamps"], series["data"]
        start = h["intervals/epochs/start_time"][1] + 60
        low, high = 0, len(stamps)
        while low < high:
            mid = (low + high) // 2
            low, high = (mid + 1, high) if stamps[mid] < start else (low, mid)
        rate = 1 / np.median(np.diff(stamps[low : low + 1000]))
        part = slice(low, low + int(300 * rate))
        x, t = data[part, 12:18].astype(float), stamps[part]
    print(
        f"{name} {t[-1] - t[0]:.0f} s at {rate:.0f} Hz, largest gap {np.diff(t).max():.4f} s"
    )
    for label, v, scale in (
        ("gyro deg/s", x[:, 3:], 0.061),
        ("accel g", x[:, :3], 6.1e-5),
    ):
        change = np.flatnonzero((np.diff(v, axis=0) != 0).any(axis=1)) + 1
        if len(change) < 10:
            print(f"   {label}: never changes, value {v[0].tolist()}")
            continue
        held = np.diff(t[change])
        u = v[change] * scale
        full = (np.abs(v[change]) >= 32700).any(axis=1).mean()
        print(
            f"   {label}: {len(change) / 300:.0f} updates/s, longest hold {held.max():.2f} s,"
            f" median {np.median(u, axis=0).round(2).tolist()}"
            f" std {u.std(axis=0).round(2).tolist()} largest {np.abs(u).max():.2f}"
            f" at the limit {full:.4f}"
        )
