import h5py, numpy as np

from rat_pose.lab import lab_settings

for n in (
    "RS4520250729_",
    "RS4520250804_",
    "SC13120251116_",
    "SC14220260526_",
    "SC14220260527_",
):
    with h5py.File(f"{lab_settings()['raw']}/{n}.nwb", "r") as h:
        V = h["processing/video_files/video"]
        e = h["processing/behavior/behavioral_events"]
        pulses = {}
        for k in ("din15", "din16", "HaightRight_HaightLeft_camera camera ticks"):
            if k in e:
                pulses[k[:6]] = e[k]["timestamps"][:][e[k]["data"][:] == 1]
        for v in V:
            T = V[v]["timestamps"][:]
            g = np.diff(T)
            b = np.flatnonzero(g < 0)
            if "_r" not in v and not len(b):
                continue
            c = {
                k: int(((x >= T.min() - 1) & (x <= T.max() + 1)).sum())
                for k, x in pulses.items()
            }
            best = max(c, key=c.get)
            x = pulses[best]
            x = x[(x >= T.min() - 1) & (x <= T.max() + 1)]
            off = None
            if abs(len(x) - len(T)) <= 2:
                m = min(len(x), len(T))
                off = np.median(T[:m] - x[:m]).round(3)
            print(
                v,
                "frames",
                len(T),
                "pulses",
                best,
                len(x),
                "steps back",
                [(int(i), round(float(g[i]), 2)) for i in b],
                "frame time minus pulse time",
                off,
            )
