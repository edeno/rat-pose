from pathlib import Path

import pandas as pd
import pytest

from rat_pose import adaptation
from rat_pose.adaptation import choose_frames, load_adaptation_videos


def image_table():
    videos = ["a"] * 30 + ["b"] * 30 + ["c"] * 30 + ["d"] * 5
    return pd.DataFrame(
        {
            "image_id": [f"i{i:03}" for i in range(len(videos))],
            "animal": "r1",
            "environment": ["box"] * 90 + ["maze"] * 5,
            "video": videos,
            "all_videos": [[v] for v in videos],
        }
    )


def test_frames_are_spread_and_nested():
    images = image_table()
    ten = choose_frames(images, ["a", "b"], 10)
    fifty = choose_frames(images, ["a", "b"], 50)
    counts = images.set_index("image_id").video[fifty].value_counts()
    assert counts.to_dict() == {"a": 25, "b": 25}
    assert len(set(fifty)) == 50
    assert set(ten) <= set(fifty)
    assert ten != choose_frames(images, ["a", "b"], 10, seed=1)


def test_unknown_video_raises():
    with pytest.raises(ValueError, match="nope"):
        choose_frames(image_table(), ["a", "nope"], 10)


def test_only_the_animals_own_frames_are_tested():
    images = image_table()
    images.loc[60:69, "animal"] = "r2"
    test = adaptation.test_frames(images, "r1", ["a", "b"])
    assert set(test.animal) == {"r1"} and len(test) == 20


def test_no_shared_video():
    images = image_table()
    images.at[60, "all_videos"] = ["c", "a"]  # one frame also filed under video a
    test = adaptation.test_frames(images, "r1", ["a", "b"])
    assert set(test.video) == {"c"}  # not d, an environment that supplied nothing
    assert len(test) == 29


DATA = Path(__file__).parents[1] / "data/images.parquet"


@pytest.mark.slow
@pytest.mark.skipif(not DATA.exists(), reason="dataset not built")
def test_real_sets_leave_frames_to_test_on():
    images = pd.read_parquet(DATA)
    for animal, videos in load_adaptation_videos().items():
        mine = images[images.animal == animal]
        assert set(mine.split) <= {"test_new_animal", "val"}
        assert len(choose_frames(mine, videos, 50)) >= 49
        test = adaptation.test_frames(images, animal, videos)
        rigs = mine.environment[mine.video.isin(videos)]
        assert set(test.environment) == set(rigs)
        assert len(test) >= 50
