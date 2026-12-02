"""Data set notes in the vault (experiments/vault_datasets.py, docs/dataset_notes.md).

Synthetic: a saved fake AGP scan and a temp vault. No test reads the real vault.
"""
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from experiments import vault_datasets as vd  # noqa: E402
from experiments.assembled_data import contents, decoded_attrs  # noqa: E402
from experiments.qsim import agp  # noqa: E402
from experiments.vault import PLACEHOLDER  # noqa: E402
from tests.test_agp_scans import acquired  # noqa: E402

USER, PROJECT = "Tester", "AGP"


@pytest.fixture
def saved(tmp_path):
    """-> (manifest path, vault root) of a fake scan saved as ``fake_scan``, with a day file."""
    scan = acquired(tmp_path / "expt", strengths=(0, 30), name="fake_scan")
    vault = tmp_path / "vault"
    day = vault / "Lab" / USER / PROJECT / "2099" / "01" / "2099-01-01.md"
    day.parent.mkdir(parents=True)
    day.write_text("---\ndate: '2099-01-01'\n---\n", encoding="utf-8")
    return scan.manifest_path, vault


def test_make_note_writes_the_stub(saved):
    manifest, vault = saved
    note, made = vd.make_note(manifest, USER, PROJECT, root=vault)
    assert made
    assert note == vault / "Lab" / "datasets" / PROJECT / "fake_scan.md"
    props, body = vd.read_note(note)
    assert props["type"] == "dataset" and props["status"] == "new"
    assert props["class"] == "CentralBosonAGPDisorderScan"
    assert props["project"] == PROJECT and props["user"] == USER
    assert props["dates"] == [date(2099, 1, 1)]
    assert props["day_notes"] == [f"[[{USER}/{PROJECT}/2099/01/2099-01-01]]"]
    assert props["jobs"] > 0 and props["job_first"] <= props["job_last"]
    assert props["W_khz"] == [0, 30] and props["W_max_khz"] == 30
    assert props["directions"] == ["S7"] and props["N"] == 2 and props["patterns"] == 1
    assert props["cycles_max"] == 10
    assert props["kerr_khz"] is None and props["aliases"] == []
    assert body.startswith("# fake_scan") and body.count(PLACEHOLDER) == 3


def test_make_note_never_changes_an_existing_note(saved):
    manifest, vault = saved
    note, _ = vd.make_note(manifest, USER, PROJECT, root=vault)
    text = note.read_text(encoding="utf-8").replace(PLACEHOLDER, "Written by a person.", 1)
    note.write_text(text, encoding="utf-8")
    again, made = vd.make_note(manifest, USER, PROJECT, root=vault)
    assert again == note and not made
    assert note.read_text(encoding="utf-8") == text


def test_a_renamed_note_is_found_by_its_alias(saved):
    manifest, vault = saved
    note, _ = vd.make_note(manifest, USER, PROJECT, key="short", root=vault)
    assert note.stem == "short"
    assert vd.read_note(note)[0]["aliases"] == ["fake_scan"]
    assert vd.find_note("fake_scan", root=vault) == note
    assert vd.make_note(manifest, USER, PROJECT, root=vault) == (note, False)
    assert vd.manifest_path("short", root=vault) == manifest


def test_refresh_keeps_the_body_and_the_fields_people_fill_in(saved):
    manifest, vault = saved
    note, _ = vd.make_note(manifest, USER, PROJECT, root=vault)
    props, body = vd.read_note(note)
    props.update(status="current", kerr_khz=28, jobs=-1, extra="kept")
    body = body.replace(PLACEHOLDER, "Purpose text.", 1)
    renamed = note.with_name("short.md")
    renamed.write_text(vd.note_text("short", props, body), encoding="utf-8")
    note.unlink()
    # A rename by hand without an alias: the old name no longer finds it; refresh adds it.
    with pytest.raises(vd.DatasetNoteError):
        vd.find_note("fake_scan", root=vault)
    assert vd.refresh_note("short", root=vault) == renamed
    new, new_body = vd.read_note(renamed)
    assert new["status"] == "current" and new["kerr_khz"] == 28 and new["extra"] == "kept"
    assert new["jobs"] > 0
    assert new["aliases"] == ["fake_scan"]
    assert new_body == body


def test_a_key_on_two_notes_is_an_error(saved):
    manifest, vault = saved
    note, _ = vd.make_note(manifest, USER, PROJECT, root=vault)
    other = vault / "Lab" / "datasets" / "MBR" / "x.md"
    other.parent.mkdir(parents=True)
    other.write_text("---\ntype: dataset\naliases: [fake_scan]\n---\n", encoding="utf-8")
    with pytest.raises(vd.DatasetNoteError, match="names 2 notes"):
        vd.find_note("fake_scan", root=vault)
    with pytest.raises(vd.DatasetNoteError, match="no data set note"):
        vd.find_note("nothing", root=vault)


def test_no_vault_root_is_an_error(monkeypatch):
    monkeypatch.setenv(vd.VAULT_ROOT_ENV, "")
    assert vd.vault_root() is None
    with pytest.raises(vd.DatasetNoteError, match="MULTIMODE_VAULT_ROOT"):
        vd.datasets_dir()


def test_check_finds_stubs_and_manifests_without_a_note(saved):
    manifest, vault = saved
    folder = manifest.parent.parent
    assert vd.check(PROJECT, [folder], root=vault)["without_note"] == [str(manifest)]
    vd.make_note(manifest, USER, PROJECT, root=vault)
    result = vd.check(PROJECT, [folder], root=vault)
    assert result == {"to_fill": ["fake_scan"], "missing_manifest": [], "without_note": []}
    table = vd.dataset_notes(PROJECT, root=vault)
    assert list(table["key"]) == ["fake_scan"] and not table["filled"][0]


@pytest.mark.parametrize("text, key", [
    ("[[seq_ens_k28]]", "seq_ens_k28"),
    ("[[Jonginn/AGP/2026/11/2026-11-19]]", "2026-11-19"),
    ("[[a/b#Heading|shown]]", "b"),
    ("not a link", None),
    (None, None),
])
def test_link_key(text, key):
    assert vd.link_key(text) == key


def test_agp_properties_of_an_ensemble_manifest():
    """The ensemble classes are not on this branch; their parameters still give the properties."""
    parameters = dict(disorder_khz=[0.0, 20.0, 120.0], photon_sector_number=3, directions=[0, 4, 7],
                      cycles=[0, 4, 1596], disorder_patterns=[[0.1, -0.1]] * 500)
    first = dict(derived_params=dict(couplings_MHz=[0.02036, 0.02036]),
                 datasets={"avgi": (200,), "herald_keep": (200, 500)})
    props = agp.vault_properties(parameters, first)
    assert props["directions"] == ["M1", "S4", "S7"] and props["patterns"] == 500
    assert props["W_khz"] == [0, 20, 120] and props["cycles_max"] == 1596
    assert props["herald"] and props["g_khz"] == pytest.approx(20.36)
    assert not agp.vault_properties(parameters, dict(datasets={"avgi": (200,)}))["herald"]
    # The ensemble pilot has no patterns in its manifest; the job file has them.
    pilot = dict(parameters, direction=0)
    del pilot["disorder_patterns"], pilot["directions"]
    props = agp.vault_properties(pilot, dict(datasets={"disorder_detunings_mhz": (500, 4), "kept_fraction": (200,)}))
    assert props["patterns"] == 500 and props["herald"] and props["directions"] == ["M1"]
    assert agp.vault_properties(pilot, {})["patterns"] == 1
    assert "CentralBosonAGPSequentialEnsembleDisorderScan" in agp.VAULT_PROPERTY_CLASSES


def test_section_gives_the_first_paragraph():
    body = "# k\n\n## Purpose\n\nFirst line\nsame paragraph.\n\nSecond.\n\n## Caveats\n\nNone.\n"
    assert vd.section(body, "Purpose") == "First line\nsame paragraph."
    assert vd.section(body, "Caveats") == "None."
    assert vd.section(body, "Results") == ""


def test_registered_scans_and_load_scan_read_the_notes(saved, monkeypatch):
    manifest, vault = saved
    monkeypatch.setenv(vd.VAULT_ROOT_ENV, str(vault))
    note, _ = vd.make_note(manifest, USER, PROJECT)
    props, body = vd.read_note(note)
    vd._write(note, vd.note_text(note.stem, dict(props, status="current"),
                                 body.replace(PLACEHOLDER, "A fake scan.", 1)))
    # A part, and a current note of a class this branch cannot load: not registered.
    for key, status, cls in (("a_part", "part", agp.SCAN_CLASS),
                             ("an_ensemble", "current", "CentralBosonAGPSequentialEnsembleDisorderScan")):
        vd._write(note.with_name(f"{key}.md"), vd.note_text(key, dict(props, status=status, **{"class": cls})))
    entries = agp.registered_scans()
    assert list(entries) == ["fake_scan"] and entries["fake_scan"]["label"] == "A fake scan."
    assert set(agp.registered_scans(statuses=None, classes=None)) == {"fake_scan", "a_part", "an_ensemble"}
    assert agp.scan_manifest("fake_scan") == manifest
    assert agp.scan_manifest(str(manifest)) == manifest
    assert [part.disorder_khz for part in agp.load_scan("fake_scan").children] == [0, 30]
    assert list(agp.load_scans()) == ["fake_scan"]
    with pytest.raises(vd.DatasetNoteError, match="no data set note"):
        agp.load_scan("not_a_key")


class Saved:
    """A stand-in data set class: records how ``load`` made it."""

    @classmethod
    def from_h5file(cls, path):
        return ("h5", Path(path).name)

    @classmethod
    def from_manifest(cls, path):
        return ("manifest", Path(path).name)


def test_load_uses_the_class_of_the_manifest(saved, monkeypatch):
    manifest, vault = saved
    monkeypatch.setenv(vd.VAULT_ROOT_ENV, str(vault))
    vd.make_note(manifest, USER, PROJECT)
    scan = vd.load("fake_scan")
    assert type(scan) is agp.CentralBosonAGPDisorderScan
    assert [part.disorder_khz for part in scan.children] == [0, 30]
    assert isinstance(scan.attrs["parameters"], dict) and "C1" in scan.data
    # jobs=True re-assembles from the job files; data is empty until analyze().
    from_jobs = vd.load("fake_scan", jobs=True)
    assert len(from_jobs.children) == 2 and not from_jobs.data
    # Another class: the one the manifest names, from the HDF5 it names.
    other = manifest.with_name("Saved_other.yaml")
    text = manifest.read_text(encoding="utf-8")
    other.write_text(text.replace(f"class: {agp.SCAN_CLASS}", "class: Saved")
                     .replace("module: experiments.qsim.agp", f"module: {__name__}"), encoding="utf-8")
    vd.make_note(other, USER, PROJECT, key="other")
    assert vd.load("other") == ("h5", manifest.with_suffix(".h5").name)
    manifest.with_suffix(".h5").unlink()
    assert vd.load("other") == ("manifest", other.name)


def test_contents_and_decoded_attrs():
    table = contents({"b": np.zeros((3, 400)), "a": np.array([1.23456, 2.]), "s": np.array([b"M1", b"S4"]),
                      "t": np.array([True, False]), "n": np.array(3)})
    assert list(table.key) == ["a", "b", "n", "s", "t"]
    assert table.set_index("key").value.to_dict() == {
        "a": [1.2346, 2.0], "b": None, "n": [3], "s": ["M1", "S4"], "t": [True, False]}
    assert decoded_attrs({"p": '{"x": [1]}', "c": "name", "n": 3}) == {"p": {"x": [1]}, "c": "name", "n": 3}
