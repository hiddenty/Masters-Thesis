"""Keep the test suite away from the tracked files in outputs/.

Modules that write results hold module-level paths into <repo>/outputs:
OUT for the directory, or a constant for a single file (preconditions.py's
ARTEFACT, for example). Before each test, the fixture below re-roots every
such path in the loaded src and test modules onto a per-session copy of
outputs/. Tests still read the committed tables, and whatever they write
lands in the copy instead of the repository.

A test that runs a script in a child process is out of reach: the child
writes wherever that script's own paths point.

A test marked real_outputs opts out and works on the real directory. Use
it only for a test that exercises the real layout on purpose and puts
everything back itself, such as test_gate's missing-input test.
"""
import os
import shutil
import sys
from pathlib import Path

# The tests read the pilot's committed outputs. A shell set up for the main
# study (THESIS_DATA=study) must not move them onto study/.
os.environ.pop("THESIS_DATA", None)

import pytest

REPO = Path(__file__).resolve().parent.parent
REAL_OUT = (REPO / "outputs").resolve()
SCOPES = (REPO / "src", REPO / "tests")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "real_outputs: the test works on the real outputs/ directory itself")


@pytest.fixture(scope="session")
def outputs_copy(tmp_path_factory):
    dst = tmp_path_factory.mktemp("outputs")
    shutil.copytree(REAL_OUT, dst, dirs_exist_ok=True)
    return dst


def _repo_modules():
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None) if mod is not None else None
        if not f or mod.__name__ == __name__:
            continue
        path = Path(f).resolve()
        if any(path.is_relative_to(scope) for scope in SCOPES):
            yield mod


@pytest.fixture(autouse=True)
def _redirect_outputs(request, outputs_copy, monkeypatch):
    if request.node.get_closest_marker("real_outputs"):
        return
    real = REAL_OUT
    for mod in _repo_modules():
        for name, value in list(vars(mod).items()):
            if not isinstance(value, Path):
                continue
            try:
                rel = value.resolve().relative_to(real)
            except (ValueError, OSError, RuntimeError):
                continue
            monkeypatch.setattr(mod, name, outputs_copy / rel)
