"""Test whether the gyroscope channels of rs45 and sc131 also hold the accelerometer.

Run with: uv run --with h5py python sensor_interleaved.py
"""

import h5py
import numpy as np

from rat_pose.lab import lab_settings

for name in ("RS4520250729_", "RS4520250804_", "SC13120251116_"):
    with h5py.File(f"{lab_settings()['raw']}/{name}.nwb", "r") as h:
        series = h["processing/analog/analog/analog"]
        stamps, data = series["timestamps"], series["data"]
        start = h["intervals/epochs/start_time"][1] + 60
        low, high = 0, len(stamps)
        while low < high:
            mid = (low + high) // 2
            low, high = (mid + 1, high) if stamps[mid] < start else (low, mid)
        rate = 1 / np.median(np.diff(stamps[low : low + 1000]))
        part = slice(low, low + int(120 * rate))
        g, t = data[part, 15:18].astype(float), stamps[part]
    at = np.flatnonzero((g != 0).any(axis=1))
    g, t = g[at], t[at]
    print(
        name,
        len(g),
        "samples, spacing ms",
        np.percentile(np.diff(t) * 1e3, [1, 50, 99]).round(2),
    )
    gap = np.diff(t, prepend=-np.inf, append=np.inf)
    first = (gap[:-1] > 0.005) & (gap[1:] < 0.005)  # sample that opens a pair
    first = np.flatnonzero(first)
    print("  pairs", len(first), "samples outside pairs", len(g) - 2 * len(first))
    for label, v in (("first", g[first]), ("second", g[first + 1])):
        size = np.linalg.norm(v, axis=1) * 6.1e-5
        smooth = [np.corrcoef(v[:-1, i], v[1:, i])[0, 1].round(2) for i in range(3)]
        print(
            f"  {label} of pair: smoothness {np.array(smooth)},"
            f" size as g 5/50/95% {np.percentile(size, [5, 50, 95]).round(2)},"
            f" median as g {(np.median(v, axis=0) * 6.1e-5).round(2)},"
            f" std as deg/s {(v.std(axis=0) * 0.061).round(0)},"
            f" median as deg/s {(np.median(v, axis=0) * 0.061).round(1)}"
        )
