import pytest

from rat_pose.model import CONFIG, check_name, load_model, save_model
from rat_pose.train import build_config

pytestmark = pytest.mark.usefixtures("dlc")


@pytest.fixture
def parts(tmp_path):
    build_config(tmp_path / "run", 10, 0, None)
    (tmp_path / "a.pt").write_bytes(b"pose")
    (tmp_path / "b.pt").write_bytes(b"finder")
    return tmp_path / "run/train/pytorch_config.yaml", *(
        tmp_path / n for n in ("a.pt", "b.pt")
    )


def test_saved_model_opens_and_names_its_version(parts, tmp_path):
    saved = save_model(tmp_path / "m-1", "m-1", *parts, parent="m-0")
    opened = load_model(tmp_path / "m-1")
    assert opened.version == saved.version and opened.version.startswith("m-1-")
    assert opened.info["parent"] == "m-0"
    assert opened.pose.read_bytes() == b"pose"
    assert str(tmp_path) not in (tmp_path / "m-1" / CONFIG).read_text()


def test_the_version_changes_with_either_part(parts, tmp_path):
    config, pose, finder = parts
    other = tmp_path / "c.pt"
    other.write_bytes(b"other")
    first = save_model(tmp_path / "m", "m", config, pose, finder).version
    assert save_model(tmp_path / "n/m", "m", config, pose, other).version != first
    assert save_model(tmp_path / "o/m", "m", config, other, finder).version != first
    assert save_model(tmp_path / "p/m", "m", config, pose, finder).version == first


def test_changed_weights_are_refused(parts, tmp_path):
    save_model(tmp_path / "m", "m", *parts).pose.write_bytes(b"other")
    with pytest.raises(ValueError, match="changed"):
        load_model(tmp_path / "m")


def test_an_existing_model_is_never_replaced(parts, tmp_path):
    save_model(tmp_path / "m", "m", *parts)
    with pytest.raises(FileExistsError):
        save_model(tmp_path / "m", "m", *parts)


@pytest.mark.parametrize("name", ["", "a b", "a/b", "a_b"])
def test_names_must_fit_in_file_names(name):
    with pytest.raises(ValueError, match="letters"):
        check_name(name)
