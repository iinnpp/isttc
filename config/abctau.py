"""Load abcTau releases that import sibling modules by their bare names."""

import sys
from importlib.util import find_spec
from pathlib import Path


spec = find_spec("abcTau")
if spec is not None and spec.origin:
    package_dir = str(Path(spec.origin).parent)
    if package_dir not in sys.path:
        sys.path.append(package_dir)

import abcTau

__all__ = ["abcTau"]
