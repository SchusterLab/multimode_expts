"""Gate for MBRHamTomoExperiment.

docs/qsim/mbr_redesign.md, section 7, step 5. Code organization, not physics:
on converted fixture data (the August N=1 propagator set, through
``tools/migrate_mbr_jobs.py``), ``from_manifest``, ``analyze``, ``display``
and ``save`` finish, and the outputs have the expected shape and dtype. The
tomography itself is pinned on synthetic data in
``test_propagator_dynamics.py``; the matrices are compared
with the old ``reconstruct_propagator`` on the same raw files.

Run:  pixi run python -m pytest tests/test_mbr_ham_tomo.py -v
"""
from pathlib import Path

import matplotlib
import numpy as np
import pytest

from experiments import assembled_data
from experiments.qsim.deprecated.legacy_mbr import MBRPropagatorExperiment as LegacyPropagator
from experiments.qsim.mbr_ham_tomo import MBRHamTomoExperiment
from experiments.qsim.mbr_orthogonality import MBROrthogonalityExperiment
from experiments.qsim.deprecated.saved_jobs import load_job
from tests.mbr_reference import PROPAGATOR_IDS, converted_propagator

matplotlib.use("Agg")


@pytest.fixture(scope="module")
def august(tmp_path_factory):
    return converted_propagator(tmp_path_factory.mktemp("propagator"))


def test_converted_set_is_two_orthogonality_parts(august):
    assert august.cycles == [0, 20]
    assert len(august.occupations) == 5
    for part, cycle in zip(august.children, august.cycles):
        assert isinstance(part, MBROrthogonalityExperiment)
        assert part.cycle == cycle
        assert len(part.children) == 5
        assert part.manifest_path is not None
    # The old jobs left the Stark correction to analysis; only q > 0 feels it.
    columns = august.children[1].children
    assert all(np.any(child.analysis_phase_per_cycle_deg) for child in columns)


def test_analyze_display_save(august, tmp_path):
    data = august.analyze()
    assert data.matrices.shape == (2, 5, 5)
    assert data.matrices.dtype == complex
    assert data.raw_matrices.shape == (2, 5, 5)
    np.testing.assert_array_equal(data.matrices[0], data.raw_matrices[0])
    assert "eigenphase" not in data, "no calibration set, so no tomography"
    assert data.floquet_cycle_us > 0
    assert august.display() is not None

    manifest = august.save("august", directory=tmp_path)
    reloaded = MBRHamTomoExperiment.from_manifest(manifest)
    assert reloaded.cycles == august.cycles
    assert reloaded.occupations == august.occupations
    assert reloaded.job_ids == august.job_ids
    np.testing.assert_array_equal(reloaded.analyze().matrices, data.matrices)
    arrays, attrs = assembled_data.read_assembled_h5(
        Path(manifest).with_suffix(".h5"))
    assert arrays["matrices"].shape == (2, 5, 5)
    assert attrs["class"] == "MBRHamTomoExperiment"


def test_the_top_level_file_alone_gives_every_stage(august, tmp_path, monkeypatch):
    """from_h5file rebuilds the matrices and each part's readout from the HDF5 only (no part
    or job file), so the stage figures work; a file whose matrices do not follow from its Pe
    is refused."""
    import shutil

    import h5py

    data = august.analyze()
    manifest = Path(august.save("alone", directory=tmp_path / "saved"))
    alone = tmp_path / "alone"
    alone.mkdir()
    for path in (manifest, manifest.with_suffix(".h5")):
        shutil.copy(path, alone / path.name)
    h5 = alone / manifest.with_suffix(".h5").name

    opened, real_file = [], h5py.File
    monkeypatch.setattr(h5py, "File", lambda name, *a, **k: opened.append(Path(name).name) or real_file(name, *a, **k))
    loaded = MBRHamTomoExperiment.from_h5file(h5)
    assert opened == [h5.name]
    monkeypatch.setattr(h5py, "File", real_file)

    assert loaded.cycles == august.cycles
    for key in ("raw_matrices", "matrices", "analysis_phase_per_cycle_deg"):
        np.testing.assert_array_equal(loaded.data[key], data[key])
    np.testing.assert_array_equal(loaded.data.readout.Pe[1, 2], august.children[1].children[2].data["Pe"])
    assert MBRHamTomoExperiment.rebuild_settings(loaded) == {}
    names = [name for name, _, _ in loaded.stage_figures()]
    assert names == ["readout", "matrix_q0", "matrix_q20", "theory", "display"]

    with h5py.File(h5, "a") as handle:
        handle["analysis_phase_per_cycle_deg"][...] = handle["analysis_phase_per_cycle_deg"][()] + 1.
    with pytest.raises(ValueError, match="matrices"):
        MBRHamTomoExperiment.from_h5file(h5)


def test_the_n1_theory_propagator_is_the_bright_mode_rotation():
    """N = 1, zero detuning, two storage modes: H is the star Hamiltonian, and M1 returns as
    cos(2 pi |g| t)."""
    from slab import AttrDict

    from experiments.qsim.mbr_stage_figures import theory_hamiltonian, theory_propagator

    g = np.array([0.03, 0.04])  # |g| = 0.05 MHz
    data = AttrDict(dict(occupations=[(1, 0, 0), (0, 1, 0), (0, 0, 1)], detunings=None,
                         hardware=AttrDict(dict(couplings_MHz=g, physical_kerr_MHz=None))))
    hamiltonian, energies = theory_hamiltonian(data)
    np.testing.assert_allclose(np.abs(hamiltonian[0, 1:]), g, rtol=1e-12)
    np.testing.assert_allclose(energies, [-0.05, 0., 0.05], atol=1e-12)
    t_us = 2.5                  # 2 pi |g| t = pi / 4
    U = theory_propagator(hamiltonian, [0, 10], t_us / 10)
    np.testing.assert_allclose(U[0], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(U[1][0, 0], abs(np.cos(2 * np.pi * 0.05 * t_us)), rtol=1e-12)
    np.testing.assert_allclose(U[1][1, 0], abs(np.sin(2 * np.pi * 0.05 * t_us)) * 0.6, rtol=1e-12)


def test_the_tomography_is_checked_from_the_top_level_file(tmp_path, monkeypatch):
    """With a calibration (synthetic: the q = 0 self-returns), the file keeps the self-returns;
    from_h5file runs the tomography again from the file alone and refuses a changed result."""
    import shutil

    import h5py

    tomo = synthetic_tomography(tmp_path, monkeypatch)
    data = tomo.analyze()
    manifest = Path(tomo.save("tomo", directory=tmp_path / "saved"))
    alone = tmp_path / "alone"
    alone.mkdir()
    for path in (manifest, manifest.with_suffix(".h5")):
        shutil.copy(path, alone / path.name)
    h5 = alone / manifest.with_suffix(".h5").name

    loaded = MBRHamTomoExperiment.from_h5file(h5)
    np.testing.assert_allclose(loaded.data.eigenphase.eigenfrequencies_MHz,
                               data.eigenphase.eigenfrequencies_MHz, rtol=1e-12)
    np.testing.assert_allclose(loaded.data.finite_difference.effective_hamiltonian_MHz,
                               data.finite_difference.effective_hamiltonian_MHz, rtol=1e-12)
    assert MBRHamTomoExperiment.rebuild_settings(loaded) == dict(
        eigenphase_cycle=10, finite_difference_cycles=[0, 10, 20])
    names = [name for name, _, _ in loaded.stage_figures()]
    assert names == ["matrix_q0", "matrix_q10", "matrix_q20", "theory", "endpoint", "spectrum", "display"]

    with h5py.File(h5, "a") as handle:
        handle["calibration_self_returns"][...] = handle["calibration_self_returns"][()] * 1.02
    with pytest.raises(ValueError, match="endpoint_normalized_matrices"):
        MBRHamTomoExperiment.from_h5file(h5)


def synthetic_tomography(tmp_path, monkeypatch):
    """-> a tomography of the N = 1 star Hamiltonian (3 modes), from saved Orthogonality-like
    parts: built in memory, without jobs (a stand-in with the attributes ``analyze`` reads)."""
    from scipy.linalg import expm
    from slab import AttrDict

    from experiments.qsim.mbr_stage_figures import theory_hamiltonian

    g, cycle_us, cycles = np.array([0.03, 0.04]), 0.3, [0, 10, 20]
    occupations = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    hardware = AttrDict(dict(floquet_cycle_us=cycle_us, couplings_MHz=g, physical_kerr_MHz=-0.003,
                             source="synthetic"))
    hamiltonian, _ = theory_hamiltonian(AttrDict(dict(occupations=occupations, detunings=None,
                                                      hardware=hardware)))
    contrast = np.array([0.7, 0.65, 0.6])

    class Part:
        def __init__(self, q):
            matrix = contrast[:, None] ** 0.5 * expm(-2j * np.pi * hamiltonian * q * cycle_us) \
                * contrast[None, :] ** 0.5
            self.cycle, self.children, self.detunings = q, [], [0., 0.]
            self.manifest_path = tmp_path / f"part{q}.yaml"
            self.data = AttrDict(dict(raw_matrix=matrix, matrix=matrix, mode_labels=["M1", "S2", "S3"],
                                      analysis_phase_per_cycle_deg=np.zeros((3, 3)), hardware=hardware))

    calibration = AttrDict(dict(manifest_path=None))
    monkeypatch.setattr("experiments.qsim.mbr_ham_tomo.endpoint_calibration", lambda _: AttrDict(dict(
        mode_labels=["M1", "S2", "S3"], hardware=hardware,
        results=[AttrDict(dict(occupation=list(o), physical_cycles=np.array([0, 2]),
                               complex_return=np.array([c, 0.9 * c])))
                 for o, c in zip(occupations, 1.01 * contrast)])))
    tomo = MBRHamTomoExperiment(cycles, occupations, swap_stors=[2, 3])
    tomo.children = [Part(q) for q in cycles]
    tomo._check_children = lambda: None
    tomo.calibration = calibration
    return tomo


def test_unsaved_parts_are_refused_by_save(august, tmp_path):
    part = MBROrthogonalityExperiment.from_children(august.children[0].children)
    tomo = MBRHamTomoExperiment.from_parts([part])
    tomo.analyze()
    with pytest.raises(ValueError, match="save"):
        tomo.save("unsaved_parts", directory=tmp_path)


def test_acquire_is_not_offered(august):
    with pytest.raises(NotImplementedError, match="from_parts"):
        august.acquire(runner=None)


def test_parts_must_share_occupations(august):
    first, second = august.children
    shuffled = MBROrthogonalityExperiment.from_children(second.children)
    shuffled.occupations = shuffled.occupations[::-1]
    with pytest.raises(ValueError, match="occupations"):
        MBRHamTomoExperiment.from_parts([first, shuffled])


def test_a_saved_name_is_never_overwritten(august, tmp_path):
    part = august.children[0]
    first = part.save("cycle0", directory=tmp_path)
    with pytest.raises(FileExistsError):
        part.save("cycle0", directory=tmp_path)
    assert first.exists() and first.name == "MBROrthogonalityExperiment_cycle0.yaml"


def test_matrices_match_the_old_reconstruction(august):
    old = LegacyPropagator.reconstruct_propagator(
        [load_job(job_id) for job_id in PROPAGATOR_IDS])
    assert [tuple(o) for o in old.occupations] == august.occupations
    assert list(old.cycles) == august.cycles
    data = august.analyze()
    np.testing.assert_allclose(data.raw_matrices, old.raw_matrices, rtol=0, atol=1e-12)
    np.testing.assert_allclose(data.matrices, old.matrices, rtol=0, atol=1e-12)


def test_fit_shared_step_recovers_a_known_transfer_matrix():
    """M_q = F^(q/s) M_0 exactly -> the fit returns F's eigenfrequencies, zero residuals."""
    from fitting.qsim.mbr_propagator import fit_shared_step

    rng = np.random.default_rng(3)
    step, cycle_us = 10, 0.4
    frequencies_MHz = np.array([-0.1, 0.02, 0.09])  # inside the zone +-1/(2 s T) = +-0.125 MHz
    vectors = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    F = vectors @ np.diag(np.exp(-2j * np.pi * frequencies_MHz * step * cycle_us)) @ np.linalg.inv(vectors)
    M0 = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    matrices = [M0, F @ M0, F @ F @ M0]

    fit = fit_shared_step(matrices, [0, step, 2 * step], step, cycle_us)

    np.testing.assert_allclose(fit["frequencies_MHz"], np.sort(frequencies_MHz), atol=1e-9)
    np.testing.assert_allclose(fit["pole_radii"], 1., atol=1e-9)
    assert fit["recurrence_residual"] < 1e-9
    assert fit["semigroup_residual"] < 1e-9
