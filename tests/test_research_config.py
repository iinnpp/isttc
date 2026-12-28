"""Path lookup tests use temporary configuration, never the user's datasets."""

import os

import pytest

yaml = pytest.importorskip("yaml")

from config.load_config import folder, get_path


def test_independent_roots_and_optional_overrides(tmp_path, monkeypatch):
    results = tmp_path / "results with spaces"
    backup = tmp_path / "backup"
    config = tmp_path / "config.yaml"
    settings = {
        "mice": {"results": str(results), "statistics": str(backup)},
        "allen_mice": {"results": str(tmp_path / "allen")},
        "monkey": {"data": None},
    }
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    monkeypatch.chdir(tmp_path.parent)
    assert get_path("mice", "results", "a.csv", config_file=config) == results / "a.csv"
    assert get_path("mice", "results", config_file=config, override="statistics") == backup
    assert get_path("allen_mice", "results", config_file=config, override="statistics") == tmp_path / "allen"
    assert folder("mice", "results", config_file=config) == str(results) + os.sep
    assert not results.exists()


def test_missing_config_explains_setup(tmp_path):
    with pytest.raises(FileNotFoundError, match="config.example.yaml"):
        get_path("mice", "data", config_file=tmp_path / "config.yaml")


@pytest.mark.parametrize("value", [None, "", "relative/data", 123])
def test_invalid_requested_path_names_the_setting(tmp_path, value):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"mice": {"data": value}}), encoding="utf-8")
    with pytest.raises(ValueError, match="mice.data"):
        get_path("mice", "data", config_file=config)
    with pytest.raises(ValueError, match="monkey"):
        get_path("monkey", "data", config_file=config)
