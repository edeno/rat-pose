"""Save the lab's stored DeepLabCut tracks and final positions for four recordings.

Only reads: SELECT queries and NWB files opened for reading.

    uv run --with "datajoint<0.15" --with h5py \
        --with pandas --with pyarrow records/scripts/first_run/read_lab_tracks.py
"""

from pathlib import Path

import datajoint as dj
import h5py
import numpy as np
import pandas as pd

from rat_pose.lab import lab_settings

VIDEOS = {
    "RS4520250729_.nwb": "20250729_RS45_02_r1",
    "RS4520250804_.nwb": "20250804_RS45_02_r1",
    "SC13120251116_.nwb": "20251116_SC131_02_r1",
    "SC14220260526_.nwb": "20260526_SC142_02_r1",
}
OUT = Path("runs/lab_tracks")


def query(text):
    return dj.conn().query(text, as_dict=True).fetchall()


def series(name, ids):
    """Time series of one analysis file by object id."""
    root = Path(lab_settings()["analysis"])
    folder = root / name.rsplit("_", 1)[0]
    file = folder / name if (folder / name).exists() else root / name
    found = {}
    with h5py.File(file, "r") as h:

        def visit(_, obj):
            if obj.attrs.get("object_id") in ids and isinstance(obj, h5py.Group):
                inner = (
                    [obj] if "data" in obj else [g for g in obj.values() if "data" in g]
                )
                found[obj.attrs["object_id"]] = [
                    (
                        g.name.split("/")[-1],
                        g["timestamps"][:],
                        g["data"][:],
                        g["data"].attrs.get("conversion"),
                        g["data"].attrs.get("unit"),
                        g.attrs.get("description"),
                    )
                    for g in inner
                ]

        h.visititems(visit)
    return found


OUT.mkdir(parents=True, exist_ok=True)
for nwb, video in VIDEOS.items():
    rows = query(
        "SELECT * FROM position_v1_dlc_pose_estimation.__d_l_c_pose_estimation__body_part "
        f"WHERE nwb_file_name='{nwb}' AND epoch=2"
    )
    for model in sorted({r["project_name"] for r in rows}):
        tables = []
        for r in (r for r in rows if r["project_name"] == model):
            a, b = (
                r["dlc_pose_estimation_position_object_id"],
                r["dlc_pose_estimation_likelihood_object_id"],
            )
            got = series(r["analysis_file_name"], {a, b})
            (_, t, xy, scale, unit, _), p = got[a][0], got[b][0][2]
            tables.append(
                pd.DataFrame(
                    {
                        "keypoint": r["bodypart"],
                        "t": t,
                        "x": xy[:, 0],
                        "y": xy[:, 1],
                        "confidence": np.ravel(p if p.ndim == 1 else p[:, 0]),
                    }
                )
            )
        table = pd.concat(tables)
        table.to_parquet(OUT / f"{video}--{model}.parquet")
        print(
            video,
            model,
            "frames",
            table.t.nunique(),
            "unit",
            unit,
            scale,
            "x to",
            table.x.max(),
            "likelihood shape",
            p.shape,
            flush=True,
        )
    for r in query(
        f"SELECT * FROM position_v1_dlc_selection.__d_l_c_pos_v1 WHERE nwb_file_name='{nwb}' AND epoch=2"
    ):
        got = series(
            r["analysis_file_name"],
            {r[f"{k}_object_id"] for k in ("position", "orientation", "velocity")},
        )
        for k in ("position", "orientation", "velocity"):
            for n, t, d, scale, unit, about in got[r[f"{k}_object_id"]]:
                np.savez(OUT / f"{video}--final-{n}.npz", t=t, d=d)
                print(
                    "  final",
                    n,
                    d.shape,
                    unit,
                    scale,
                    str(about)[:120],
                    d[1000] if len(d) > 1000 else "",
                )
