"""Read machine-specific research directories without depending on iSTTC."""

import os
from pathlib import Path

import yaml


CONFIG_FILE = Path(__file__).with_name("config.yaml")


def get_path(dataset, key, *parts, config_file=CONFIG_FILE, override=None):
    """Resolve one configured directory and optional relative path components.

    An override selects an alternate base directory for a specific analysis
    when that key is present. Unrelated datasets may be absent or offline.
    """
    path = Path(config_file)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Copy config/config.example.yaml to config/config.yaml "
            "and edit the paths for this machine."
        )
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    section = config.get(dataset) if isinstance(config, dict) else None
    if not isinstance(section, dict):
        raise ValueError(f"Missing dataset '{dataset}' in {path}")
    if override is not None and override in section:
        key = override
    root = section.get(key)
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise ValueError(f"Expected an absolute path for '{dataset}.{key}' in {path}")
    return Path(root).joinpath(*parts)


def folder(dataset, key, *parts, **kwargs):
    """Return a directory string with a trailing separator for existing scripts."""
    return os.path.join(get_path(dataset, key, *parts, **kwargs), "")
