"""Fixtures for the tProc V2 / Strumento prototype (``multimode``). Run in the v2 env:
``pixi run -e v2 pytest tests/v2``. In the default (V1) env these tests are skipped."""

import importlib.util
from pathlib import Path

import pytest
import yaml

if importlib.util.find_spec("strumento") is None:  # the default (V1) env
    collect_ignore_glob = ["test_*.py"]

DATA = Path(__file__).parent / "data"


@pytest.fixture(autouse=True)
def _data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("MM_DATA_ROOT", str(tmp_path))


@pytest.fixture
def model():
    from multimode.device import load_v1

    hw = yaml.safe_load((DATA / "hardware_config.yml").read_text(encoding="utf-8"))
    return load_v1(hw, (DATA / "man1_storage_swap.csv").read_text(encoding="utf-8"),
                   (DATA / "floquet_storage_swap.csv").read_text(encoding="utf-8"))


@pytest.fixture
def dev(model):
    from multimode.pack import build_device

    return build_device(model)


@pytest.fixture
def soc(dev):
    from multimode.toy import ToySoc

    return ToySoc(dev.soccfg_snapshot, seed=1)
