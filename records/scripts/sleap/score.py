"""Score a SLEAP model on the validation rats, new rats and new rigs.

usage: score.py LABELS NAME MODEL_FOLDER [MODEL_FOLDER]

LABELS is a folder of scripts/sleap_labels.py; one model folder is a whole-frame model,
two are the centre model and the crop model. Predictions go to
runs/sleap/LABELS/scores/NAME/SPLIT, and the DeepLabCut model that was scored
(`final_both`, pose 30 with finder 10 of `room`) is scored on the same frames and
points beside it. The new rats and rigs were already looked at for DeepLabCut, so
these looks are after the fact.

SLEAP drops points whose peak is under --peak_threshold (0.2 by default). It is set
low here so that the threshold is chosen by our measure, as for DeepLabCut.

SLEAP's own evaluation is added for the SLEAP model (columns ``sleap_``), from a second
prediction at its default threshold: distance in pixels of the original image, the
share of points within a few pixels (PCK), its overall score (OKS) and how well it
tells a visible point from a hidden one.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import sleap_io as sio
from sleap_nn.evaluation import Evaluator

from rat_pose.metrics import match_rate_at_wrong
from rat_pose.report import common_points, score_run, summarize_at
from rat_pose.sleap.predict import to_table

labels, name, models = sys.argv[1], sys.argv[2], sys.argv[3:]
data, folder = Path("data-final"), Path("runs/sleap") / labels
dlc = {
    "val": "runs/shared/final_both/val/pose030_finder010_room",
    "test_new_animal": "runs/shared/final_both/test/pose030_finder010_room",
    "test_new_rig": "runs/shared/final_both/test/pose030_finder010_room",
}


def predict(labels: Path, out: Path, *options: str) -> sio.Labels:
    """Run the model on a label file's frames."""
    command = ["sleap-nn", "predict", "-i", str(labels), "-o", str(out), *options]
    for model in models:
        command += ["-m", model]
    command += ["--max_instances", "1"] if len(models) > 1 else []
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    return sio.load_slp(str(out))


def their_measures(truth: Path, predicted: sio.Labels) -> dict[str, float]:
    """SLEAP's evaluation of predictions against a label file."""
    found = Evaluator(sio.load_slp(str(truth)), predicted).evaluate()
    distance, seen = found["distance_metrics"], found["visibility_metrics"]
    return {
        "sleap_px_50": distance["p50"],
        "sleap_px_90": distance["p90"],
        "sleap_px_95": distance["p95"],
        "sleap_pck": found["pck_metrics"]["mPCK"],
        "sleap_oks": found["mOKS"]["mOKS"],
        "sleap_oks_map": found["voc_metrics"]["oks_voc.mAP"],
        "sleap_visible_precision": seen["precision"],
        "sleap_visible_recall": seen["recall"],
    }


rows = []
for split, dlc_run in dlc.items():
    held = pd.read_parquet(folder / f"{split}.parquet")
    if held.empty:
        continue
    out = folder / "scores" / name / split
    out.mkdir(parents=True, exist_ok=True)
    truth = folder / f"{split}.slp"
    theirs = their_measures(truth, predict(truth, out / "at_default.slp"))
    low = predict(truth, out / "predictions.slp", "--peak_threshold", "0.02")
    made = to_table(low, held, name)
    made.to_parquet(out / "predictions.parquet")
    points = made.keypoint.unique()
    for model, run in ((name, out), ("final_both", Path(dlc_run))):
        scored = common_points(score_run(run, data, held))
        scored = scored[scored.keypoint.isin(points)]
        at_5 = match_rate_at_wrong(scored, 0.05)
        half = summarize_at(scored, 0.5, draws=200).set_index("keypoint")
        row = {"split": split, "model": model, "frames": len(held)}
        row |= {"usable_at_5_wrong": at_5.usable, "threshold": at_5.threshold}
        row |= {f"usable_0.5_{k}": half.usable[k] for k in half.index}
        row |= {"wrong_0.5_all": half.wrong["all"]}
        row |= theirs if model == name else {}
        rows.append(row)
        print(row, flush=True)
pd.DataFrame(rows).to_csv(folder / "scores" / name / "scores.csv", index=False)
