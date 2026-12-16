"""Save the lab's stored tracks for the recordings searched for hard moments.

Only reads: SELECT queries and NWB files opened for reading. Positions are in pixels.

    uv run --with "datajoint<0.15" --with h5py \
        --with pandas --with pyarrow python records/scripts/hard_500/read_lab_drafts.py
"""

from pathlib import Path

import datajoint as dj
import h5py
import numpy as np
import pandas as pd

from rat_pose.lab import lab_settings

OUT = Path("runs/lab_drafts")
ANALYSIS = Path(lab_settings()["analysis"])
QUERY = """
    SELECT b.*, e.meters_per_pixel
    FROM position_v1_dlc_pose_estimation.__d_l_c_pose_estimation__body_part b
    JOIN position_v1_dlc_pose_estimation.__d_l_c_pose_estimation e
    USING (nwb_file_name, epoch, video_file_num, project_name, dlc_model_name,
           dlc_model_params_name)
"""


def read(file, ids):
    """Data of the first time series under each object id."""
    found = {}
    with h5py.File(file, "r") as h:

        def visit(_, obj):
            if isinstance(obj, h5py.Group) and obj.attrs.get("object_id") in ids:
                g = (
                    obj
                    if "data" in obj
                    else next(g for g in obj.values() if "data" in g)
                )
                found[obj.attrs["object_id"]] = (
                    g["data"][:],
                    g["data"].attrs.get("conversion", 1.0),
                )

        h.visititems(visit)
    return found


OUT.mkdir(parents=True, exist_ok=True)
videos = pd.read_csv("runs/mining/videos.csv").set_index("video")
rows = pd.DataFrame(dj.conn().query(QUERY, as_dict=True).fetchall())
parts = rows.nwb_file_name.str.extract(r"^(?P<rat>.*?)(?P<date>20\d{6})")
rows["video"] = parts.date + "_" + parts.rat.str.lower() + "_" + rows.epoch.astype(str)
rows = rows[rows.video.isin(videos.index)]
print("of", len(videos), "recordings,", rows.video.nunique(), "have stored tracks")
for (video, model), g in rows.groupby(["video", "dlc_model_name"]):
    target = OUT / f"{video}--{model}.parquet"
    if target.exists():
        continue
    tables, problem = [], None
    for r in g.itertuples():
        ids = (
            r.dlc_pose_estimation_position_object_id,
            r.dlc_pose_estimation_likelihood_object_id,
        )
        nested = (
            ANALYSIS / r.analysis_file_name.rsplit("_", 1)[0] / r.analysis_file_name
        )
        file = nested if nested.exists() else ANALYSIS / r.analysis_file_name
        try:
            got = read(file, set(ids))
            (xy, scale), (p, _) = got[ids[0]], got[ids[1]]
        except (OSError, KeyError) as error:
            problem = f"{type(error).__name__}: {error}"[:90]
            continue
        xy = xy * scale / r.meters_per_pixel
        tables.append(
            pd.DataFrame(
                {
                    "keypoint": r.bodypart,
                    "row": np.arange(len(xy)),
                    "x": xy[:, 0],
                    "y": xy[:, 1],
                    "confidence": p.reshape(len(p), -1)[:, 0],
                }
            )
        )
    if tables:
        t = pd.concat(tables)
        t.to_parquet(target)
        print(
            video,
            model,
            "rows",
            t.row.nunique(),
            "points",
            t.keypoint.nunique(),
            "x to",
            round(t.x.max()),
            problem or "",
            flush=True,
        )
    else:
        print(video, model, "unreadable", problem)
