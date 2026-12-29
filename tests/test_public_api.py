import subprocess
import sys
from pathlib import Path


def test_plain_import_exposes_public_modules():
    # Other tests import submodules during collection, masking missing root imports.
    check = """
import isttc

assert set(isttc.__all__) == {"acfunc", "tau", "spike_utils"}
for name in isttc.__all__:
    assert getattr(isttc, name).__name__ == f"isttc.{name}"
"""
    subprocess.run(
        [sys.executable, "-E", "-B", "-c", check],
        cwd=Path(__file__).resolve().parents[1] / "src",
        check=True,
    )
