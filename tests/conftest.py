"""Shared pytest fixtures for the test suite.

conftest.py is special: pytest auto-discovers it (no import anywhere) and makes
every @pytest.fixture defined here injectable BY NAME into any test under this
directory. A test that wants a fixture just names it as a parameter:

    def test_something(station):     # pytest builds `station` and passes it in
        ...

The prize here is `station`: a lightweight stand-in for the heavy, real
MultimodeStation (the global rig-state holder). The characterization- and
sweep-runner tests both need a station to drive their runners. They used to each
copy-paste their own ~80-line MockStation -- which is exactly how the
.soc -> .soccfg rename slipped past in two places at once. Now there is ONE
definition; an API change is a one-line fix here, not a suite-wide hunt.
"""

import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

import pytest
from slab import AttrDict


class MockStation:
    """Minimal stand-in for MultimodeStation: temp dirs + a fake config, no real
    device.yaml and no Pyro proxy. Always reports is_mock=True, so the runner's
    render/log paths short-circuit (no display, no lab-notebook writes).

    The hardware_cfg here is a deliberate SUPERSET that satisfies both runner
    test files at once: characterization reads device.qubit.pulses, sweep reads
    device.manipulate / device.multiphoton, and both need device.storage to
    exist (run_local stashes dataset handles into device.storage._ds_*). Keeping
    it broad means neither test file needs its own station variant.
    """

    def __init__(self, temp_dir: str = None):
        self.temp_dir = temp_dir or tempfile.mkdtemp()

        self.data_path = Path(self.temp_dir) / "data"
        self.data_path.mkdir(parents=True, exist_ok=True)

        self.hardware_config_file = Path(self.temp_dir) / "device.yaml"
        self.hardware_config_file.touch()

        # Mock QickConfig (.soccfg, NOT the old .soc) and the instrument manager
        # the runner assigns onto each experiment.
        self.soccfg = MagicMock()
        self.im = {"soc": MagicMock()}

        self._is_mock = True
        self.user = "test_user"
        # Real MultimodeStation always has one (yymmdd_name); the queue path
        # records it in station_config, so a queued execute() needs it.
        self.experiment_name = "260914_test"

        self.hardware_cfg = AttrDict({
            "device": {
                "readout": {"relax_delay": [1000]},
                "qubit": {
                    "f_ge": [5000],
                    "pulses": {
                        "pi_ge": {"gain": [4500], "sigma": [0.05]},
                        "hpi_ge": {"gain": [2250], "sigma": [0.05]},
                        "pi_ef": {"gain": [4000], "sigma": [0.05]},
                        "hpi_ef": {"gain": [2000], "sigma": [0.05]},
                    },
                },
                "manipulate": {"f0g1_freq": [2000]},
                "multiphoton": {"pi": {"fn-gn+1": {"frequency": [2000]}}},
                "storage": {"_ds_storage": None, "_ds_floquet": None},
            },
            "expt": {},
        })

        # Dataset handles the runner threads into cfg, plus the per-run dataset
        # the sweep postprocessor test pokes at.
        # `.df` is a real DataFrame, not a MagicMock attribute: the queue
        # path serializes it with `to_dict(orient='records')` and then
        # json.dumps, which a MagicMock does not survive.
        self.ds_storage = MagicMock()
        self.ds_storage.df = pd.DataFrame({"mode": ["M1"], "freq": [5000.0]})
        # Real MultimodeStation sets this beside ds_storage; they are a pair.
        self.storage_man_file = "storage_man_swap_dataset.csv"
        self.ds_floquet = None
        self.ds_thisrun = MagicMock()
        self.ds_thisrun.get_freq = MagicMock(return_value=5000)
        self.ds_thisrun.get_gain = MagicMock(return_value=8000)

    @property
    def is_mock(self) -> bool:
        return self._is_mock

    def cleanup(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)


@pytest.fixture
def station():
    """A fresh MockStation per test.

    Function scope (the default) means this runs once per test, so each test gets
    its own object -- mutations in one test can't leak into the next. The teardown
    after `yield` removes the temp directory, which Python's garbage collector
    would otherwise leak (it frees the object, not the folder on disk).
    """
    st = MockStation()
    yield st
    st.cleanup()


def _qick_has_tproc_v2() -> bool:
    """tests/labdev ports run on qick 0.2.450 (tProc v2). The repo env usually has ../qick at v1 (0.2.291)."""
    try:
        # WriteLabel: the first v2 name that mmlab needs and v1 lacks.
        from qick.asm_v2 import WriteLabel  # noqa: F401
    except ImportError:
        return False
    return True


# In the repo env, skip tests/labdev; run it with `uv run tools/test_labdev.py` (the engine's env).
collect_ignore = [] if _qick_has_tproc_v2() else ["labdev"]


def _needs_absent_data(excinfo) -> bool:
    """The test stopped on a data file (DataPathError, also when a subprocess printed it) and no data root is mounted."""
    error = excinfo.value
    if type(error).__name__ != "DataPathError" and "DataPathError: " not in str(error):
        return False
    from experiments.data_paths import mounted_roots
    # A root that holds only mock_data is not data: tests made C:/experiments/mock_data on other Windows machines.
    return not [root for root in mounted_roots() if {p.name for p in root.iterdir()} - {"mock_data"}]


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Tests on real data files skip on a machine with none of the data roots (MULTIMODE_DATA_ROOTS in .env, else
    C:/experiments) mounted. Where a root is mounted, a missing file stays a failure."""
    report = yield
    if report.failed and call.excinfo is not None and _needs_absent_data(call.excinfo):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0,
                           "Skipped: needs data files, and no data root is mounted (MULTIMODE_DATA_ROOTS in .env)")
    return report


@pytest.fixture(scope="session", autouse=True)
def _mock_data_per_xdist_worker():
    """Under pytest-xdist (`-n 8`), one mock-data folder per worker: mock jobs are numbered per process, so workers
    sharing .tmp/mock_data/<date>_experiment/data would open the same HDF5 file."""
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if not worker:
        yield
        return
    from experiments import station
    default = station.MOCK_DATA_ROOT
    station.MOCK_DATA_ROOT = default / worker
    yield
    station.MOCK_DATA_ROOT = default


@pytest.fixture(scope="session", autouse=True)
def _jobs_db_per_xdist_worker(tmp_path_factory):
    """Under pytest-xdist, one job database per worker. Without it, every worker opens the checkout's
    job_server/jobs.db, and on a fresh file two workers race in `create_all` ("table config_versions already exists";
    tests/test_acquire_golden.py errored at setup). A MULTIMODE_JOBS_DB set by the caller wins."""
    from job_server.runtime_paths import JOBS_DB_VAR
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if not worker or os.environ.get(JOBS_DB_VAR):
        yield
        return
    os.environ[JOBS_DB_VAR] = str(tmp_path_factory.mktemp("jobs_db") / "jobs.db")
    yield
    os.environ.pop(JOBS_DB_VAR, None)
