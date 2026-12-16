"""Compare turning speed from the tracked LEDs with the headstage gyroscope.

Needs runs/sensors (read_sensors.py) and runs/tracks/first (scripts/track_video.py).
"""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

VIDEOS = {
    "20250729_RS45_02_r1": "RS4520250729_",
    "20250804_RS45_02_r1": "RS4520250804_",
    "20251116_SC131_02_r1": "SC13120251116_",
    "20260526_SC142_02_r1": "SC14220260526_",
}
FOLDER = sys.argv[1] if len(sys.argv) > 1 else "first"
SMOOTH = 0.1  # s, both signals
LAGS = np.arange(-0.5, 0.501, 0.01)


def led_turning(track, times, sure=0.5):
    """Turning speed (deg/s, image axes) per frame, NaN where LEDs are unsure."""
    wide = track.pivot(index="image_id", columns="keypoint")
    dx = wide.x.greenLED - wide.x.redLED
    dy = wide.y.greenLED - wide.y.redLED
    good = wide.confidence[["greenLED", "redLED"]].min(axis=1).to_numpy() >= sure
    n = min(len(times), len(good))
    good, angle = good[:n].copy(), np.arctan2(dy, dx).to_numpy()[:n]
    if good.sum() < 100:
        return times[:n], np.full(n, np.nan), good
    frames = np.arange(n)
    unwrapped = np.interp(frames, frames[good], np.unwrap(angle[good]))
    step = np.median(np.diff(times))
    rate = np.gradient(gaussian_filter1d(unwrapped, SMOOTH / step), times[:n])
    # keep only frames with sure LEDs for 0.3 s on both sides
    reach = int(0.3 / step)
    near = np.convolve(~good, np.ones(2 * reach + 1), "same") == 0
    return times[:n], np.where(near, np.degrees(rate), np.nan), good


def sensor(data, a, b):
    """Sensor signals on an even 100 Hz grid, smoothed, and gravity's direction."""
    grid = np.arange(a, b, 0.01)
    part = np.flatnonzero((data["t"] >= a) & (data["t"] <= b))
    part = part[np.argsort(data["t"][part], kind="stable")]  # some times step back
    t = data["t"][part]
    even = [
        np.column_stack([np.interp(grid, t, v[part, i]) for i in range(3)])
        for v in (data["gyro"], data["accel"])
    ]
    gyro = gaussian_filter1d(even[0], SMOOTH / 0.01, axis=0)
    up = gaussian_filter1d(even[1], 0.5 / 0.01, axis=0)
    after = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    gyro[t[after] - t[after - 1] > 0.1] = np.nan  # lost samples
    return grid, gyro, up / np.linalg.norm(up, axis=1, keepdims=True)


def fit(x, y):
    """Correlation and slope of y on x."""
    return np.corrcoef(x, y)[0, 1], np.polyfit(x, y, 1)[0]


def compare(video, name):
    data = np.load(f"runs/sensors/{name}.npz")
    times = data[f"video:{video}.1.h264"]
    track = pd.read_parquet(f"runs/tracks/{FOLDER}/{video}.parquet")
    print(f"== {video}: {track.image_id.nunique()} frames, {len(times)} times")
    t, led, good = led_turning(track, times)
    back = np.flatnonzero(np.diff(t) < 0)
    if len(back):  # frames before the last backward step have wrong times
        print(f"  frame times step back {np.diff(t)[back].round(1)} s at {back}")
        led[: back[-1] + 1] = np.nan
    start = t[back[-1] + 1] if len(back) else t[0]
    grid, gyro, up = sensor(data, start - 1, t[-1] + 1)
    lost = [
        np.isnan(np.interp(t + s, grid, gyro[:, 0])) for s in (LAGS[0], 0, LAGS[-1])
    ]
    lost = np.convolve(np.any(lost, axis=0), np.ones(41), "same") > 0
    keep = np.isfinite(led) & ~lost
    gyro = gyro - np.nanmedian(gyro, axis=0)
    yaw = (gyro * up).sum(axis=1)
    print(f"  sure LEDs {good.mean():.2f}, compared {keep.mean():.2f},", end=" ")
    print(f"LED turning std {led[keep].std():.0f} deg/s")
    r = [fit(np.interp(t[keep] + s, grid, yaw), led[keep])[0] for s in LAGS]
    lag = LAGS[np.argmax(np.abs(r))]
    at = np.interp(t + lag, grid, yaw)
    corr, slope = fit(at[keep], led[keep])
    print(f"  around gravity: r {corr:.3f} slope {slope:.2f} lag {lag * 1e3:.0f} ms")
    for i, axis in enumerate("XYZ"):
        one = np.interp(t[keep] + lag, grid, gyro[:, i])
        print(f"  Gyro{axis} alone r {fit(one, led[keep])[0]:.2f}", end=";")
    three = np.column_stack(
        [np.interp(t[keep] + lag, grid, gyro[:, i]) for i in range(3)]
    )
    w, *_ = np.linalg.lstsq(three, led[keep], rcond=None)
    print(f"\n  best axis from the LEDs {(w / np.linalg.norm(w)).round(2)}", end=" ")
    print(f"size {np.linalg.norm(w):.2f}, median up {np.median(up, axis=0).round(2)}")
    for part in np.array_split(np.flatnonzero(keep), 4):
        r = [fit(np.interp(t[part] + s, grid, yaw), led[part])[0] for s in LAGS]
        best = np.argmax(np.abs(r))
        print(f"  quarter: r {r[best]:.2f} lag {LAGS[best] * 1e3:.0f} ms", end=";")
    error = led - slope * at
    print(f"\n  difference std {np.nanstd(error):.0f} deg/s,", end=" ")
    print(f"share over 200 deg/s {np.mean(np.abs(error[keep]) > 200):.4f}")
    return pd.DataFrame({"t": t, "led": led, "sensor": slope * at, "sure": good})


if __name__ == "__main__":
    for video, name in VIDEOS.items():
        try:
            table = compare(video, name)
        except FileNotFoundError as error:
            print(video, "missing", error.filename)
            continue
        table.to_parquet(f"runs/sensors/turning_{video}.parquet")
