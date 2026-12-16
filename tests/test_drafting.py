import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from rat_pose.drafting import Crop, choose_crop, choose_trial_frames, parse_draft


@pytest.mark.parametrize("centre", [(5, 5), (320, 200), (638, 478)])
def test_crop_roundtrip(centre):
    crop = Crop(x=centre[0] - 100.5, y=centre[1] - 100.5, side=201.0, size=800)
    xy = np.array([centre, (centre[0] + 30, centre[1] - 40)], float)
    np.testing.assert_allclose(crop.to_image(crop.from_image(xy)), xy, atol=1e-6)


def test_crop_picture_matches_its_coordinates():
    image = np.zeros((480, 640, 3), np.uint8)
    image[100, 600] = 255  # near the edge, so the crop runs off the image
    crop = Crop(x=520.0, y=20.0, side=160.0, size=800)
    picture = np.asarray(crop.render(Image.fromarray(image)).convert("L")).astype(float)
    picture[:40], picture[:, :40] = 0, 0  # ruler
    y, x = (np.argwhere(picture > 128).mean(0)).tolist()
    # a pixel's centre is drawn half a pixel right of and below its corner
    np.testing.assert_allclose(crop.to_image([[x, y]])[0], [600, 100], atol=0.5)


@pytest.mark.parametrize("corner", [(100, 100), (100, 900)])
def test_crop_holds_the_rat_but_does_not_centre_it(corner):
    xy = np.array([[0.0, 0], [80, 40]]) + corner
    rng = np.random.default_rng(0)
    crops = [choose_crop(xy, 100, rng) for _ in range(50)]
    inside = [c.from_image(xy) for c in crops]
    assert all(
        (p > 0).all() and (p < c.size).all() for p, c in zip(inside, crops, strict=True)
    )
    middle = np.array([p.mean(0) for p in inside])
    assert middle.std(0).min() > 20


def draft(**points):
    return json.dumps({"frames": {"f1": points}})


def test_draft_parsing():
    crop = Crop(x=10, y=20, side=100, size=800)
    good = {"state": "placed", "x": 80, "y": 160, "confidence": 0.9}
    text = draft(nose=good, earL={"state": "hidden", "confidence": 0.7})
    table = parse_draft(text, {"f1": crop}).set_index("keypoint")
    assert table.loc["nose", "x"] == 10 + 80.5 / 8 - 0.5
    assert table.loc["nose", "y"] == 20 + 160.5 / 8 - 0.5
    assert table.loc["earL", "state"] == "hidden"
    assert np.isnan(table.loc["earL", "x"])
    for bad, message in [
        (draft(nose=good | {"x": 900}), "outside"),
        (draft(nose=good | {"x": 799.5}), "outside"),  # Keypoint Draft refuses it
        (draft(snout=good), "snout"),
        (draft(nose=good | {"state": "maybe"}), "maybe"),
        (draft(nose={"state": "placed", "confidence": 1}), "coordinates"),
        (json.dumps({"frames": {}}), "f1"),
    ]:
        with pytest.raises(ValueError, match=message):
            parse_draft(bad, {"f1": crop})


def test_trial_frames_are_training_frames_spread_over_animals():
    n = 400
    images = pd.DataFrame(
        {
            "image_id": [f"i{k:03d}" for k in range(n)],
            "animal": np.where(np.arange(n) < 340, "a", "b"),
            "video": [f"v{k % 20}" for k in range(n)],
            "split": np.where(np.arange(n) % 4 == 0, "val", "train"),
        }
    )
    points = pd.DataFrame({"image_id": images.image_id, "keypoint": "tailBase"})
    rare = points[::10].assign(keypoint="nose")
    chosen = choose_trial_frames(images, pd.concat([points, rare]), 40, seed=0)
    assert len(chosen) == len(set(chosen)) == 40
    table = images.set_index("image_id").loc[chosen]
    assert (table.split == "train").all()
    assert table.animal.value_counts()["b"] >= 15
    has_nose = rare.image_id.isin(chosen).sum()
    assert has_nose >= 10  # rare keypoints are sought out
