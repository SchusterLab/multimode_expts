"""job_server.runtime_paths: where the config archive, the job DB and the worker lock are.

And the guards: on the measurement PC a missing default DB or archive is an error, not a new
empty one. No real paths are touched: the hostname check and the variables are patched.
"""
from pathlib import Path

import pytest

from job_server import config_versioning, database, runtime_paths
from job_server.config_versioning import ConfigType, ConfigVersionManager
from job_server.database import Database
from job_server.models import ConfigVersion

VARS = (runtime_paths.CONFIG_ARCHIVE_VAR, runtime_paths.JOBS_DB_VAR, runtime_paths.WORKER_LOCK_VAR)


@pytest.fixture
def no_vars(monkeypatch):
    monkeypatch.setattr(runtime_paths, "load_env", dict)  # no .env of this checkout
    for var in VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.mark.parametrize("prod", [True, False])
def test_defaults(no_vars, monkeypatch, prod):
    monkeypatch.setattr(runtime_paths, "is_production_pc", lambda: prod)
    if prod:
        assert runtime_paths.config_archive() == Path("C:/experiments/config_versions")
        assert runtime_paths.jobs_db() == Path("C:/experiments/job_server/jobs.db")
        assert runtime_paths.worker_lock() == Path("C:/experiments/job_server/worker.lock")
    else:
        root = runtime_paths.REPO_ROOT
        assert runtime_paths.config_archive() == root / "configs" / "versions"
        assert runtime_paths.jobs_db() == root / "job_server" / "jobs.db"
        assert runtime_paths.worker_lock() == root / "job_server" / "worker.lock"


def test_variable_wins_on_pippin(no_vars, monkeypatch, tmp_path):
    monkeypatch.setattr(runtime_paths, "is_production_pc", lambda: True)
    monkeypatch.setenv(runtime_paths.CONFIG_ARCHIVE_VAR, str(tmp_path / "a"))
    monkeypatch.setenv(runtime_paths.JOBS_DB_VAR, str(tmp_path / "j.db"))
    monkeypatch.setenv(runtime_paths.WORKER_LOCK_VAR, str(tmp_path / "w.lock"))
    assert runtime_paths.config_archive() == tmp_path / "a"
    assert runtime_paths.jobs_db() == tmp_path / "j.db"
    assert runtime_paths.worker_lock() == tmp_path / "w.lock"


def test_missing_default_db_on_pippin_raises(monkeypatch, tmp_path):
    missing = tmp_path / "job_server" / "jobs.db"
    monkeypatch.setattr(database, "is_production_pc", lambda: True)
    monkeypatch.setattr(database, "jobs_db", lambda: missing)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        Database()
    assert not missing.parent.exists()  # nothing was made


def test_missing_default_db_off_pippin_is_created(monkeypatch, tmp_path):
    path = tmp_path / "job_server" / "jobs.db"
    monkeypatch.setattr(database, "is_production_pc", lambda: False)
    monkeypatch.setattr(database, "jobs_db", lambda: path)
    db = Database()
    db.create_tables()
    assert path.exists()
    db.engine.dispose()


def test_missing_default_archive_on_pippin_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(config_versioning, "is_production_pc", lambda: True)
    monkeypatch.setattr(config_versioning, "config_archive", lambda: tmp_path / "config_versions")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        ConfigVersionManager(Path("configs"))
    assert not (tmp_path / "config_versions").exists()


def test_reused_version_gives_the_local_path(tmp_path):
    """A version recorded with an absolute path from the old location resolves to the archive."""
    db = Database(tmp_path / "jobs.db")
    db.create_tables()
    archive = tmp_path / "config_versions"
    manager = ConfigVersionManager(archive_dir=archive)
    source = tmp_path / "hardware_config.yml"
    source.write_text("a: 1\n")
    with db.session() as session:
        version_id, first = manager.snapshot_config(source, ConfigType.HARDWARE_CONFIG, session)
        record = session.query(ConfigVersion).filter_by(version_id=version_id).one()
        record.snapshot_path = rf"C:\python\multimode_expts\configs\versions\hardware_config\{first.name}"
        session.flush()
        again_id, again = manager.snapshot_config(source, ConfigType.HARDWARE_CONFIG, session)
    assert again_id == version_id
    assert again == archive / "hardware_config" / first.name
    db.engine.dispose()
