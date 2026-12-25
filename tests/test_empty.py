import pandas as pd

from rat_pose.empty import staying


def test_a_rat_that_rests_spends_most_frames_in_one_place():
    centres = pd.DataFrame(
        {"x": [0, 5, 8, 300, 0, 200, 400, 600], "y": [0, 0, 4, 0, 0, 0, 0, 0]},
        index=list("abcdefgh"),
    )
    videos = pd.Series(["rests"] * 4 + ["runs"] * 4, index=list("abcdefgh"))
    reach = pd.Series({"rests": 50.0, "runs": 50.0})

    share = staying(centres, videos, reach)

    assert share.to_dict() == {"rests": 0.75, "runs": 0.25}
