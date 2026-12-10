"""AssembledExperiment.from_h5file: a saved data set from its HDF5 and manifest alone.

Synthetic: a small assembled class saves to a temp folder; then its job files are
deleted, so a load that reads them fails. No vault, no real data.
"""
import os

import numpy as np
import pytest

from experiments.assembled_data import AssembledExperiment


class _Job:
    def __init__(self, fname, value):
        self.fname = str(fname)
        self.value = value


class _Set(AssembledExperiment):
    child_class = _Job

    def __init__(self, cycles, label, notes=""):
        super().__init__(notes=notes)
        self.cycles = list(cycles)
        self.label = label

    @classmethod
    def from_children(cls, children, job_ids=(), notes=""):
        raise AssertionError("from_h5file must not load the jobs")

    def analyze(self):
        self.data = {"trace": np.array([[child.value * c for c in self.cycles] for child in self.children]),
                     "complex_A": np.array([1 + 2j, 3 - 1j])}
        return self.data

    def manifest_parameters(self):
        return dict(cycles=self.cycles, label=self.label, analyze="not a method")

    def assembled_arrays(self):
        return dict(self.data)

    def assembled_attrs(self):
        return dict(mode_labels=["M1", "S2"], floquet_cycle_us=0.41)


class _Other(_Set):
    pass


@pytest.fixture
def saved(tmp_path):
    data = tmp_path / "expt" / "data"
    data.mkdir(parents=True)
    jobs = []
    for index, value in enumerate((1.0, 2.0)):
        path = data / f"JOB-20260101-0000{index}_x.h5"
        path.write_bytes(b"")
        jobs.append(_Job(path, value))
    dataset = _Set([0, 10, 20], "pilot", notes="two fake jobs")
    dataset.children = jobs
    dataset.job_ids = ["JOB-20260101-00000+JOB-20260101-00001", "JOB-20260101-00002"]
    dataset.analyze()
    manifest = dataset.save("pilot", directory=tmp_path / "expt" / "assembled_data")
    for job in jobs:
        os.remove(job.fname)
    return dataset, manifest


def test_loads_arrays_attrs_and_manifest_without_job_files(saved):
    dataset, manifest = saved
    loaded = _Set.from_h5file(manifest.with_suffix(".h5"))
    assert isinstance(loaded, _Set)
    assert loaded.children == []
    assert set(loaded.data) == {"trace", "complex_A"}
    np.testing.assert_array_equal(loaded.data.trace, dataset.data["trace"])
    np.testing.assert_array_equal(loaded.data["complex_A"], dataset.data["complex_A"])
    assert loaded.attrs["mode_labels"] == ["M1", "S2"]
    assert loaded.attrs["floquet_cycle_us"] == pytest.approx(0.41)
    assert loaded.attrs["class"] == "_Set"
    assert loaded.manifest_path == manifest
    assert loaded.fname == str(manifest.with_suffix(".h5"))
    assert loaded.job_ids == dataset.job_ids
    assert loaded.notes == "two fake jobs"
    assert loaded.parameters == {"cycles": [0, 10, 20], "label": "pilot", "analyze": "not a method"}
    assert loaded.cycles == [0, 10, 20] and loaded.label == "pilot"
    assert callable(loaded.analyze), "a parameter must not replace a method"


def test_without_manifest_gives_the_arrays_only(saved):
    _, manifest = saved
    manifest.unlink()
    loaded = _Set.from_h5file(manifest.with_suffix(".h5"))
    assert loaded.job_ids == [] and loaded.parameters == {} and loaded.notes == ""
    assert loaded.data.trace.shape == (2, 3)


def test_refuses_the_manifest_of_another_class(saved):
    _, manifest = saved
    with pytest.raises(ValueError, match="_Set manifest"):
        _Other.from_h5file(manifest.with_suffix(".h5"))
