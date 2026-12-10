"""The write rule of a rebuild (experiments.assembled_data.replace_in_roots). Temp roots only."""
from datetime import datetime
from pathlib import Path

import pytest

from experiments import assembled_data


@pytest.fixture
def roots(tmp_path, monkeypatch):
    nas, live = tmp_path / "nas", tmp_path / "live"   # data_roots order: the live root last
    tail = Path("expt/assembled_data/scan.h5")
    for root in (nas, live):
        (root / tail).parent.mkdir(parents=True)
        (root / tail).write_text(f"old {root.name}")
    monkeypatch.setattr(assembled_data, "mounted_roots", lambda: [nas, live])
    monkeypatch.setattr(assembled_data, "relative", lambda path: tail)
    new = tmp_path / "new.h5"
    new.write_text("new")
    return nas, live, tail, new


def test_every_root_gets_the_new_file_live_first_and_keeps_the_old(roots):
    nas, live, tail, new = roots
    written = assembled_data.replace_in_roots(new, "any/expt/assembled_data/scan.h5")
    assert written == [live / tail, nas / tail]
    old = f"assembled_data_old_{datetime.now():%Y%m%d}"
    for root in (nas, live):
        assert (root / tail).read_text() == "new"
        assert (root / "expt" / old / "scan.h5").read_text() == f"old {root.name}"


def test_a_second_rebuild_on_the_same_day_changes_nothing(roots):
    nas, live, tail, new = roots
    assembled_data.replace_in_roots(new, tail)
    newer = new.with_name("newer.h5")
    newer.write_text("newer")
    with pytest.raises(FileExistsError):
        assembled_data.replace_in_roots(newer, tail)
    assert (live / tail).read_text() == "new" and (nas / tail).read_text() == "new"
    assembled_data.replace_in_roots(newer, tail, retire=False)
    assert (live / tail).read_text() == "newer"
    old = live / "expt" / f"assembled_data_old_{datetime.now():%Y%m%d}" / "scan.h5"
    assert old.read_text() == "old live"
