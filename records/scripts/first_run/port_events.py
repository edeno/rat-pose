"""Flicker of the reward ports, and camera pulses against saved video frames.

Run with: uv run --with h5py python port_events.py
"""

import h5py
import numpy as np

from rat_pose.lab import lab_settings

PORTS = {
    "RS4520250729_": ["din2", "din17", "din18"],
    "SC13120251116_": ["left", "right", "center", "handle"],
    "SC14220260526_": ["left", "right", "center", "handle"],
}
TICKS = {"RS4520250729_": ["din15", "din16"], "RS4520250804_": ["din15", "din16"]}
RUN_CAMERA = ["HaightRight_HaightLeft_camera camera ticks"]
PUMPS = {"RS4520250729_": {"din2": "dout9", "din17": "dout26", "din18": "dout12"}}
NAMES = ["RS4520250729_", "RS4520250804_", "SC13120251116_", "SC14220260526_"]

for name in NAMES:
    print("##", name)
    with h5py.File(f"{lab_settings()['raw']}/{name}.nwb", "r") as h:
        events = h["processing/behavior/behavioral_events"]

        def ons(key):
            return events[key]["timestamps"][:][events[key]["data"][:] == 1]

        def offs(key):
            return events[key]["timestamps"][:][events[key]["data"][:] == 0]

        starts = h["intervals/epochs/start_time"][:]
        stops = h["intervals/epochs/stop_time"][:]
        tags = [np.atleast_1d(t)[0] for t in h["intervals/epochs/tags"][:]]
        tags = [t.decode() if isinstance(t, bytes) else t for t in tags]
        for port in PORTS.get(name, []):
            key = port if port.startswith("din") else f"HaightRight_poke_{port}"
            on, off = ons(key), offs(key)
            off = off[np.minimum(np.searchsorted(off, on), len(off) - 1)]
            dark = on[1:] - off[:-1]  # beam clear between two breaks
            dark = dark[(dark > 0) & (dark < 600)]
            visits = [1 + int((dark > s).sum()) for s in (0.1, 0.25, 0.5, 1, 2, 5)]
            asleep = [
                f"{t} {((on >= a) & (on <= b)).sum()}"
                for a, b, t in zip(starts, stops, tags, strict=True)
                if "_r" not in t and ((on >= a) & (on <= b)).any()
            ]
            pump = PUMPS.get(name, {}).get(port, f"HaightRight_pump_{port}")
            paid = ons(pump) if pump in events else np.array([])
            since = [p - on[on <= p].max() for p in paid if (on <= p).any()]
            print(
                f"  {port}: breaks {len(on)}, visits if gaps under"
                f" .1/.25/.5/1/2/5 s are merged {visits}, outside runs {asleep},"
                f" pump {len(paid)},"
                f" s from last break {np.percentile(since, [5, 50, 95]).round(2) if since else ''}"
            )
        videos = h["processing/video_files/video"]
        stamps = {k: videos[k]["timestamps"][:] for k in videos if "_r" in k}
        for tick in TICKS.get(name, RUN_CAMERA):
            on = ons(tick)
            for k, t in list(stamps.items())[:3]:
                inside = on[(on >= t[0] - 0.05) & (on <= t[-1] + 0.05)]
                if len(inside) < 100:
                    continue
                near = np.abs(
                    inside[np.clip(np.searchsorted(inside, t), 0, len(inside) - 1)] - t
                )
                gap = np.diff(t)
                print(
                    f"  {tick[:12]} {k}: pulses {len(inside)} frames {len(t)},"
                    f" frame gap ms median {np.median(gap) * 1e3:.1f}"
                    f" max {gap.max() * 1e3:.0f}, gaps over 1.5 frames"
                    f" {(gap > 1.5 * np.median(gap)).sum()},"
                    f" to next pulse ms {np.percentile(near * 1e3, [5, 50, 95]).round(1)}"
                )
