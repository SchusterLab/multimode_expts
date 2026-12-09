# -*- coding: utf-8 -*-
"""Convert old MBR job HDF5s to the new job layout, one dataset at a time.

docs/qsim/mbr_redesign.md, section 6. The new job classes read only the new
layout; old data reaches them only through this script. Raw files are never
changed: converted job files go to ``<experiment root>/converted_data/``, and
the assembled output -- written by the new assembled class's own ``save()``
-- to ``<experiment root>/assembled_data/``.

The input is a hand-written list of the old job IDs of **one dataset**, as a
YAML (or JSON) file::

    dataset: september_N3          # a label, for the manifest notes
    kind: stark_cal                # which conversion
    notes: N=3 sector, preload_flattop swaps, 65 cycle pairs
    job_ids: [JOB-20260905-00075, JOB-20260905-00076, ...]
    calibration_job_ids: [...]     # kinds spectrum and disorder, optional

Do not guess the grouping of jobs into datasets. If no list exists for a
dataset, build it from the lab's OneNote logs.

Kinds
-----
``stark_cal``
    Old ``EntireFloquetCyclePhaseCalibrationProgram`` jobs, two per
    occupation (analyzer phase 0 and 90) -> one ``MBRStarkCalExperiment``
    file per occupation, then one ``MBRCalibrationSetExperiment`` manifest and
    assembled HDF5. Example: 70 files (35 occupations x 2) -> 35 + 1 + 1.
``spectrum``
    Old diagonal ``NPhotonHamiltonianSpectroscopyProgram`` jobs: per
    occupation, analyzer phase 0 and 90, each possibly in time chunks -> one
    ``MBRTimeTraceExperiment`` file per occupation, then one
    ``MBRSpectrumExperiment`` manifest and assembled HDF5. The optional
    ``calibration_job_ids`` are converted first, as ``stark_cal``, and become
    the spectrum's calibration set.
``disorder``
    Old diagonal disorder jobs, given as ``realizations: {index: [job IDs]}``
    in place of ``job_ids`` -> one ``spectrum`` conversion per realization,
    all sharing the calibration set of the optional ``calibration_job_ids``
    (or of an already converted set, ``calibration_manifest``),
    then one ``MBRDisorderEnsembleExperiment`` over them. The realization
    records come from the jobs' ``disorder_*`` (August) or
    ``diagonal_disorder_*`` (7-1) keys.
``pairs`` (function :func:`migrate_pairs`, driven per realization by
    ``tools/convert_mbr_catalog.py``)
    Old notebook section 7-2 ("D72") pair jobs, ``EncodingPropagatorProgram``
    sweeping (cycle, decoder, analyzer phase) for one (initial, decoder) pair,
    possibly in time chunks -> one ``MBRTimeTraceExperiment`` file per pair.
    About 2/3 of these pairs are diagonal (decoder == initial); those form a
    Spectrum like any diagonal trace. The off-diagonal ones are kept as
    converted traces only (docs/qsim/mbr_step7_plan.md, decision 2).
``orthogonality``
    Old ``EncodingOrthogonalityProgram`` jobs, one per initial occupation,
    each sweeping every decoder at analyzer phase 0 and 90 (``q = 0``) -> one
    ``MBROrthoColumnExperiment`` file per job, then one
    ``MBROrthogonalityExperiment`` manifest and assembled HDF5.
    Example: 35 files -> 35 + 1 + 1.
``propagator``
    Old ``EncodingPropagatorProgram`` jobs, one per initial occupation, each
    sweeping cycles x decoders x analyzer phase 0/90 -> one
    ``MBROrthoColumnExperiment`` file per job and cycle, one
    ``MBROrthogonalityExperiment`` per cycle, then one
    ``MBRHamTomoExperiment`` over them. Example: 5 files at q = 0, 20 ->
    10 columns, 2 + 2 orthogonality files, 1 + 1 tomography files.

Each converted file records the old job IDs and file paths it came from
(``converted_from``) and its new job class (``job_class``), and carries the
Floquet timing as a ``derived_params`` attribute, so it loads without the
provenance sidecar.

Usage::

    pixi run python tools/migrate_mbr_jobs.py JOBS.yaml [--out-root DIR] [--no-shots]
"""
import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from slab import AttrDict  # noqa: E402
from slab.experiment import NpEncoder  # noqa: E402

from experiments import assembled_data  # noqa: E402
from experiments.data_paths import resolve_job_paths  # noqa: E402
from experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment  # noqa: E402
from experiments.qsim.mbr_ham_tomo import MBRHamTomoExperiment  # noqa: E402
from experiments.qsim.mbr_ortho_column import MBROrthoColumnExperiment  # noqa: E402
from experiments.qsim.mbr_orthogonality import MBROrthogonalityExperiment  # noqa: E402
from experiments.qsim.mbr_spectrum import MBRSpectrumExperiment  # noqa: E402
from experiments.qsim.mbr_stark_cal import (  # noqa: E402
    RAMSEY_PHASES,
    MBRStarkCalExperiment,
)
from experiments.qsim.mbr_time_trace import MBRTimeTraceExperiment  # noqa: E402
from legacy_saved_jobs import job_records, load_job  # noqa: E402

TOOL = "tools/migrate_mbr_jobs.py"

# Point-by-point arrays of the old 2D sweep, shape (n_cycles, 2 prep phases).
POINT_KEYS = ("avgi", "avgq", "amps", "phases")
# Per-shot arrays, one row per point in sweep order (cycle-major, prep inner).
SHOT_KEYS = ("idata", "qdata")
# The config key that differs between the two analyzer-phase jobs of a trace.
ANALYZER_KEY = "spectroscopy_analyzer_phase"


def read_job_list(path):
    """-> the job-list file as a dict (YAML or JSON)."""
    with open(path, encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    if not content.get("job_ids"):
        raise ValueError(f"{path} lists no job_ids")
    return content


def write_job_file(path, cfg, data, attrs):
    """Write one job file in the layout ``Experiment.save_data`` produces."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs["config"] = json.dumps(cfg, cls=NpEncoder)
        for key, value in attrs.items():
            handle.attrs[key] = value if isinstance(value, str) else json.dumps(value, cls=NpEncoder)
        for key, value in data.items():
            handle.create_dataset(key, data=np.asarray(value))
    return path


def _config_versions(job):
    """-> the config version IDs of an old job: its own attribute, else the sidecar."""
    raw = job.data.get("attrs", {}).get("config_versions")
    if raw is not None:
        return json.loads(raw) if isinstance(raw, (str, bytes)) else dict(raw)
    record = job_records(required=False).get(job.job_id, {})
    names = {"hardware_config_version_id": "hardware_config",
             "multiphoton_config_version_id": "multiphoton_config",
             "man1_storage_version_id": "man1_storage_swap",
             "floquet_storage_version_id": "floquet_storage_swap"}
    return {new: record[old] for old, new in names.items() if record.get(old)}


def _derived_params(job, converted_job_class):
    """-> the ``derived_params`` attribute for a converted file."""
    prog = job.prog
    cycle_us = float(prog.calculate_floquet_cycle_us())
    pi_fracs = [int(frac) for frac in prog.m1s_pi_fracs]
    return dict(floquet_cycle_us=cycle_us,
                m1s_pi_fracs=pi_fracs,
                couplings_MHz=[1. / (4. * frac * cycle_us) for frac in pi_fracs],
                source=f"converted to {converted_job_class} from {prog.source}")


# --------------------------------------------------------------------------
# Shared: merge the analyzer-phase jobs (and time chunks) of one trace
# --------------------------------------------------------------------------


def _strip(cfg, keys):
    """-> a copy of ``cfg`` without ``keys`` in cfg.expt or at the top level.

    Old configs also carry a stray top-level copy of the swept keys.
    """
    cfg = deepcopy(cfg)
    for key in keys:
        cfg.expt.pop(key, None)
        cfg.pop(key, None)
    return cfg


def group_phase_jobs(jobs, state_of):
    """-> {state: {0.: [jobs], 90.: [jobs]}}, states in first-seen order."""
    grouped = {}
    for job in jobs:
        phi = float(job.cfg.expt[ANALYZER_KEY])
        if phi not in (0., 90.):
            raise ValueError(f"{job.job_id}: analyzer phase {phi}; expected 0 or 90")
        grouped.setdefault(state_of(job), {0.: [], 90.: []})[phi].append(job)
    return grouped


def _joined(phase_jobs, key, shots):
    """-> (sorted cycles, rows of ``key``) from the time chunks of one phase."""
    cycles = np.concatenate([np.asarray(job.data["ypts"]) for job in phase_jobs])
    order = np.argsort(cycles, kind="stable")
    shape = (2, -1) if shots else (2,)
    rows = np.concatenate([np.asarray(job.data[key]).reshape(len(job.data["ypts"]), *shape)
                           for job in phase_jobs])
    return cycles[order], rows[order]


def merge_phase_jobs(phi0_jobs, phi90_jobs, cycle_key, swept_cycle):
    """-> (cfg, data) of one new-layout trace from its old jobs.

    ``phi0_jobs``/``phi90_jobs`` are the old jobs at analyzer phase 0 and 90;
    several per phase are time chunks of one trace. Each job's ``ypts`` are
    its cycles and ``cfg.expt[cycle_key]`` their config list. The chunks are
    joined and sorted by cycle; both phases must cover the same cycles. The
    new inner sweep is :data:`RAMSEY_PHASES`: [prep, analyzer] = [0,0],
    [180,0], [0,90], [180,90], i.e. the phi=0 columns, then phi=90's.
    """
    jobs = list(phi0_jobs) + list(phi90_jobs)
    if not phi0_jobs or not phi90_jobs:
        raise ValueError(f"{[job.job_id for job in jobs]}: need both analyzer phases")
    for job in jobs:
        ecfg = job.cfg.expt
        if ecfg.get("phase_unwrap_mode", "pair") != "pair":
            raise ValueError(f"{job.job_id}: phase_unwrap_mode "
                             f"{ecfg.phase_unwrap_mode!r} has no new-layout equivalent")
        if not np.allclose(job.data["xpts"], [0., 180.]):
            raise ValueError(f"{job.job_id}: preparation phases {job.data['xpts']}")
        if not np.array_equal(job.data["ypts"], ecfg[cycle_key]):
            raise ValueError(f"{job.job_id}: saved cycles do not match its config")
    reference = json.dumps(_strip(jobs[0].cfg, (ANALYZER_KEY, cycle_key)),
                           cls=NpEncoder, sort_keys=True)
    for job in jobs[1:]:
        if json.dumps(_strip(job.cfg, (ANALYZER_KEY, cycle_key)),
                      cls=NpEncoder, sort_keys=True) != reference:
            raise ValueError(f"{jobs[0].job_id} and {job.job_id} differ in more than "
                             f"the analyzer phase and the cycles")

    cycles, _ = _joined(phi0_jobs, "avgi", False)
    if len(np.unique(cycles)) != len(cycles):
        raise ValueError(f"{[job.job_id for job in phi0_jobs]}: cycles overlap")
    if not np.array_equal(cycles, _joined(phi90_jobs, "avgi", False)[0]):
        raise ValueError(f"{[job.job_id for job in jobs]}: the two analyzer phases "
                         f"cover different cycles")

    data = dict(xpts=np.asarray(RAMSEY_PHASES), ypts=cycles)
    for key in POINT_KEYS:
        data[key] = np.concatenate([_joined(phi0_jobs, key, False)[1],
                                    _joined(phi90_jobs, key, False)[1]], axis=1)
    if all(key in job.data for job in jobs for key in SHOT_KEYS):
        for key in SHOT_KEYS:
            both = np.concatenate([_joined(phi0_jobs, key, True)[1],
                                   _joined(phi90_jobs, key, True)[1]], axis=1)
            data[key] = both.reshape(4 * len(cycles), -1)

    cfg = AttrDict(_strip(phi0_jobs[0].cfg, (ANALYZER_KEY,)))
    ecfg = cfg.expt
    for key in ("spectroscopy_prep_phases", "spectroscopy_prep_phase", "phase_unwrap_mode"):
        ecfg.pop(key, None)
    ecfg[cycle_key] = [int(n) for n in cycles]
    ecfg.ramsey_phases = deepcopy(RAMSEY_PHASES)
    ecfg.swept_params = [swept_cycle, "ramsey_phase"]
    return cfg, data


def write_converted(job_class, program_name, jobs, cfg, data, path, source_notes=None):
    """Analyze, write and reload one converted job file. -> the loaded job.

    The job's own ``analyze`` runs once, so the file holds what a new job
    would: the raw sweep plus ``complex_return``. ``source_notes`` go into
    ``converted_from``: what the old jobs held that the new layout has no
    field for.
    """
    cfg.expt.QickProgramName = program_name
    converted_from = dict(job_ids=[job.job_id for job in jobs],
                          files=[str(job.fname) for job in jobs],
                          tool=TOOL, code_version=assembled_data.code_version())
    if source_notes:
        converted_from["source_notes"] = source_notes
    attrs = dict(
        job_class=job_class.__name__,
        converted_from=converted_from,
        derived_params=_derived_params(jobs[0], job_class.__name__),
    )
    versions = _config_versions(jobs[0])
    if versions:
        attrs["config_versions"] = versions
    child = job_class.__new__(job_class)
    child.cfg, child.data, child.fname = cfg, AttrDict(data), str(path)
    child.analyze()
    write_job_file(path, cfg, dict(child.data), attrs)
    return job_class.from_h5file(path, load_shots=False)


# The program played the analyzer correction as ``+ floquet_cycle * correction``
# from 631a958 (2026-07-21 22:44) and as ``- ...`` from daff734 (2026-07-31 13:04);
# it records the sign in ``final_analyzer_phase_application_sign`` from f554dd3
# (2026-08-03). Old files without the key get the sign of the code they ran on.
ANALYZER_SIGN_FLIP = "2026-07-31 13:04:35"


def analyzer_sign_from_code_history(job):
    """-> +1. or -1., the analyzer correction sign the program applied to ``job``."""
    created = job_records(required=False).get(job.job_id, {}).get("created_at")
    if created is None:
        raise ValueError(f"{job.job_id}: no recorded sign and no creation time in the sidecar")
    return 1. if created < ANALYZER_SIGN_FLIP else -1.


def save_name(name, job_ids):
    """-> ``name``, or ``converted_<first old job>``: ``save()`` needs a name (named saves)."""
    return name or f"converted_{str(list(job_ids)[0]).split('+')[0]}"


def _load_old_jobs(job_ids, timing, load_shots):
    paths = resolve_job_paths(list(job_ids))
    records = job_records(required=False)
    return paths, [load_job(job_id, path=paths[job_id], timing=timing,
                            load_shots=load_shots, provenance=records)
                   for job_id in job_ids]


# --------------------------------------------------------------------------
# stark_cal
# --------------------------------------------------------------------------


def migrate_stark_cal(job_ids, out_root=None, load_shots=True, notes="", timing=None, name=None):
    """Convert one calibration dataset. -> the saved MBRCalibrationSetExperiment.

    ``out_root`` defaults to the experiment root of the first old job file.
    """
    paths, jobs = _load_old_jobs(job_ids, timing, load_shots)
    out_root = Path(out_root) if out_root else assembled_data.experiment_root(paths[job_ids[0]])
    converted_dir = out_root / assembled_data.CONVERTED_DIR

    children, sources = [], []
    grouped = group_phase_jobs(
        jobs, lambda job: tuple(int(n) for n in job.cfg.expt.spectroscopy_occupations))
    for occupation, slot in grouped.items():
        if len(slot[0.]) != 1 or len(slot[90.]) != 1:
            raise ValueError(
                f"{occupation}: {len(slot[0.])} phi=0 and {len(slot[90.])} phi=90 jobs; "
                f"expected one of each (repeated jobs are not converted)")
        phi0, phi90 = slot[0.][0], slot[90.][0]
        cfg, data = merge_phase_jobs([phi0], [phi90], "n_cycle_pairs", "n_cycle_pair")
        path = converted_dir / (f"converted_{phi0.job_id}_{phi90.job_id}_"
                                f"{MBRStarkCalExperiment.__name__}.h5")
        children.append(write_converted(MBRStarkCalExperiment, "MBRStarkCalProgram",
                                        [phi0, phi90], cfg, data, path))
        sources.append(f"{phi0.job_id}+{phi90.job_id}")

    # A converted job has no queue ID of its own; name the old jobs it came from.
    calibration = MBRCalibrationSetExperiment.from_children(
        children, job_ids=sources, notes=notes)
    calibration.analyze()
    calibration.save(save_name(name, job_ids), directory=out_root / assembled_data.ASSEMBLED_DIR)
    return calibration


# --------------------------------------------------------------------------
# spectrum
# --------------------------------------------------------------------------


def migrate_spectrum(job_ids, out_root=None, load_shots=True, notes="", timing=None, name=None,
                     calibration_job_ids=None, calibration=None):
    """Convert one diagonal spectroscopy dataset. -> the saved MBRSpectrumExperiment.

    ``calibration`` is an already converted calibration set, used in place of
    converting ``calibration_job_ids`` (the ``disorder`` kind shares one set).
    Old off-diagonal pair jobs (``offdiag_cycles``) are refused: they are not
    converted (docs/qsim/mbr_step7_plan.md, decision 2).
    """
    paths, jobs = _load_old_jobs(job_ids, timing, load_shots)
    out_root = Path(out_root) if out_root else assembled_data.experiment_root(paths[job_ids[0]])
    converted_dir = out_root / assembled_data.CONVERTED_DIR
    for job in jobs:
        if "offdiag_cycles" in job.cfg.expt:
            raise NotImplementedError(
                f"{job.job_id} is an old off-diagonal pair job; these are not "
                f"converted (docs/qsim/mbr_step7_plan.md, decision 2)")
        if "floquet_cycles" not in job.cfg.expt:
            raise ValueError(f"{job.job_id} is not a spectroscopy job")
    if calibration is not None and calibration_job_ids:
        raise ValueError("pass calibration or calibration_job_ids, not both")
    if calibration_job_ids:
        calibration = migrate_stark_cal(calibration_job_ids, out_root=out_root,
                                        load_shots=load_shots, notes=notes, timing=timing)

    def state_of(job):
        ecfg = job.cfg.expt
        initial = tuple(int(n) for n in ecfg.spectroscopy_occupations)
        final = tuple(int(n) for n in ecfg.get("spectroscopy_final_occupations", initial))
        return initial, final

    children, sources = [], []
    for (initial, final), slot in group_phase_jobs(jobs, state_of).items():
        if initial != final:
            raise ValueError(f"{initial} -> {final}: a spectrum takes diagonal traces")
        cfg, data = merge_phase_jobs(slot[0.], slot[90.], "floquet_cycles", "floquet_cycle")
        trace_jobs = slot[0.] + slot[90.]
        if "final_analyzer_phase_application_sign" not in cfg.expt:
            cfg.expt.final_analyzer_phase_application_sign = analyzer_sign_from_code_history(
                trace_jobs[0])
        path = converted_dir / (f"converted_{trace_jobs[0].job_id}_x{len(trace_jobs)}_"
                                f"{MBRTimeTraceExperiment.__name__}.h5")
        children.append(write_converted(MBRTimeTraceExperiment, "MBRTimeTraceProgram",
                                        trace_jobs, cfg, data, path))
        sources.append("+".join(job.job_id for job in trace_jobs))

    spectrum = MBRSpectrumExperiment.from_children(
        children, job_ids=sources, notes=notes, calibration=calibration)
    spectrum.analyze()
    spectrum.save(save_name(name, job_ids), directory=out_root / assembled_data.ASSEMBLED_DIR)
    return spectrum


# --------------------------------------------------------------------------
# disorder: one Spectrum per realization, then the ensemble
# --------------------------------------------------------------------------

# Old realization keys -> the ensemble's realization record. The August jobs
# used ``disorder_*``, the 7-1 campaign ``diagonal_disorder_*``.
REALIZATION_KEYS = {
    "disorder_": dict(realization="disorder_realization", seed="disorder_seed",
                      strength_kHz="disorder_strength_kHz",
                      direction="disorder_direction",
                      onsite_MHz="disorder_target_onsite_MHz",
                      selected_occupations="selected_occupations",
                      recorded_theory_energies_MHz="theory_energies_MHz"),
    "diagonal_disorder_": dict(realization="diagonal_disorder_realization",
                               seed="diagonal_disorder_seed",
                               strength_kHz="diagonal_disorder_strength_kHz",
                               direction="diagonal_disorder_direction",
                               onsite_MHz="diagonal_disorder_target_onsite_MHz",
                               selected_occupations="diagonal_disorder_selected_occupations",
                               self_kerr_kHz="diagonal_disorder_self_kerr_kHz"),
}


def realization_record(ecfg):
    """-> the realization record of one old disorder job's cfg.expt."""
    for prefix, keys in REALIZATION_KEYS.items():
        if keys["realization"] in ecfg:
            record = {name: ecfg[key] for name, key in keys.items() if key in ecfg}
            if prefix == "disorder_" and "target_manual_kerr_MHz" in ecfg:
                record["self_kerr_kHz"] = 1e3 * float(ecfg.target_manual_kerr_MHz)
            record["realization"] = int(record["realization"])
            record["source_keys"] = prefix + "*"
            return json.loads(json.dumps(record, cls=NpEncoder))
    raise ValueError("no disorder realization keys in this job")


def migrate_disorder(realizations, out_root=None, load_shots=True, notes="", timing=None, name=None,
                     calibration_job_ids=None, calibration_manifest=None):
    """Convert one disorder dataset. -> the saved MBRDisorderEnsembleExperiment.

    ``realizations`` maps realization index -> the old diagonal job IDs of
    that realization. Each becomes one ``MBRSpectrumExperiment`` (kind
    ``spectrum``), all sharing the calibration set converted from
    ``calibration_job_ids`` -- or the already converted set saved at
    ``calibration_manifest``. The realization records come from the jobs'
    ``disorder_*`` / ``diagonal_disorder_*`` keys, which must agree within a
    realization and name its index. The ensemble is analyzed with the
    default settings (a failed realization is recorded, not fatal) and saved
    beside the parts.
    """
    from experiments.qsim.mbr_disorder_ensemble import MBRDisorderEnsembleExperiment

    if calibration_job_ids and calibration_manifest:
        raise ValueError("pass calibration_job_ids or calibration_manifest, not both")
    calibration = None
    if calibration_manifest:
        calibration = MBRCalibrationSetExperiment.from_manifest(calibration_manifest)
    elif calibration_job_ids:
        calibration = migrate_stark_cal(calibration_job_ids, out_root=out_root,
                                        load_shots=load_shots, notes=notes, timing=timing)
    parts, records = [], []
    for index, job_ids in sorted(realizations.items(), key=lambda item: int(item[0])):
        spectrum = migrate_spectrum(job_ids, out_root=out_root, load_shots=load_shots,
                                    notes=f"{notes} r={index}".strip(), timing=timing,
                                    calibration=calibration)
        found = [realization_record(child.cfg.expt) for child in spectrum.children]
        record = found[0]
        if any(other != record for other in found[1:]):
            raise ValueError(f"r={index}: jobs disagree on the realization record")
        if record["realization"] != int(index):
            raise ValueError(f"r={index}: the jobs record realization {record['realization']}")
        parts.append(spectrum)
        records.append(record)

    ensemble = MBRDisorderEnsembleExperiment.from_parts(
        parts, realizations=records, calibration=calibration, notes=notes)
    ensemble.analyze(on_error="skip")
    ensemble.save(save_name(name, realizations[min(realizations)]),
                  directory=Path(parts[0].manifest_path).parent)
    return ensemble


# --------------------------------------------------------------------------
# orthogonality: split old column jobs into one OrthoColumn per cycle
# --------------------------------------------------------------------------

# Old sweep and program-set keys that the new column layout replaces.
OLD_COLUMN_KEYS = (
    "orthogonality_decoder_occupations", "orthogonality_analyzer_phases",
    "decoder_analyzer_rows", "decoder_analyzer_row",
    "propagator_cycles", "propagator_occupations",
    "propagator_decoder_phase_correction_deg", "phase_correction_location",
    "cycle_decoder_analyzers", "cycle_decoder_analyzer",
    "spectroscopy_prep_phases", "spectroscopy_prep_phase", ANALYZER_KEY,
    "spectroscopy_final_occupations", "final_analyzer_phase_per_cycle_deg",
)


def column_rows(job):
    """-> (decoders, [(cycle, decoder, analyzer phase) per saved row], pulse, analysis).

    ``pulse`` and ``analysis`` are the per-decoder Stark corrections the old
    job played on the pulse and left to analysis, in deg / cycle.
    """
    ecfg = job.cfg.expt
    if "decoder_analyzer_rows" in ecfg:  # EncodingOrthogonalityProgram
        decoders = [tuple(int(n) for n in o) for o in ecfg.orthogonality_decoder_occupations]
        phases = [float(phi) for phi in ecfg.orthogonality_analyzer_phases]
        rows = [(0, decoders[int(row) // 2], phases[int(row) % 2])
                for row in np.asarray(job.data["ypts"]).tolist()]
        zeros = [0.] * len(decoders)
        return decoders, rows, zeros, zeros
    if "cycle_decoder_analyzers" in ecfg:  # EncodingPropagatorProgram
        decoders = [tuple(int(n) for n in o) for o in ecfg.propagator_occupations]
        rows = [(int(row[0]), tuple(int(n) for n in row[1:-1]), float(row[-1]))
                for row in np.asarray(job.data["ypts"]).tolist()]
        correction = [float(phi) for phi in ecfg.propagator_decoder_phase_correction_deg]
        zeros = [0.] * len(decoders)
        location = ecfg.get("phase_correction_location", "analysis")
        if location not in ("pulse", "analysis"):
            raise ValueError(f"{job.job_id}: phase_correction_location {location!r}")
        return (decoders, rows, *((correction, zeros) if location == "pulse"
                                  else (zeros, correction)))
    raise ValueError(f"{job.job_id} is not an orthogonality or propagator job")


def split_column_job(job):
    """-> {cycle: (cfg, data)}, one new-layout OrthoColumn per cycle of an old job.

    The old outer sweep packs (cycle, decoder, analyzer phase) into one row;
    the inner sweep is the preparation phase 0/180. Each new column sweeps
    the decoders (outer) and :data:`RAMSEY_PHASES` (inner).
    """
    decoders, rows, pulse, analysis = column_rows(job)
    if not np.allclose(job.data["xpts"], [0., 180.]):
        raise ValueError(f"{job.job_id}: preparation phases {job.data['xpts']}")
    index = {row: i for i, row in enumerate(rows)}
    if len(index) != len(rows):
        raise ValueError(f"{job.job_id}: repeated sweep rows")
    cycles = sorted({row[0] for row in rows})
    if len(rows) != 2 * len(cycles) * len(decoders):
        raise ValueError(f"{job.job_id}: {len(rows)} rows do not cover "
                         f"{len(cycles)} cycles x {len(decoders)} decoders x 2 phases")
    shots = all(key in job.data for key in SHOT_KEYS)
    base = AttrDict(_strip(job.cfg, OLD_COLUMN_KEYS))

    columns = {}
    for cycle in cycles:
        # Old point p = 2 * row + prep; new order is decoder, analyzer, prep.
        points = [2 * index[(cycle, decoder, phi)] + prep
                  for decoder in decoders for phi in (0., 90.) for prep in (0, 1)]
        data = dict(xpts=np.asarray(RAMSEY_PHASES), ypts=np.asarray(decoders))
        for key in POINT_KEYS:
            data[key] = np.asarray(job.data[key]).reshape(-1)[points].reshape(len(decoders), 4)
        if shots:
            for key in SHOT_KEYS:
                data[key] = np.asarray(job.data[key])[points]
        cfg = deepcopy(base)
        ecfg = cfg.expt
        ecfg.floquet_cycle = int(cycle)
        ecfg.decoder_occupations = [list(decoder) for decoder in decoders]
        ecfg.decoder_phase_per_cycle_deg = list(pulse)
        if any(analysis):
            ecfg.analysis_phase_per_cycle_deg = list(analysis)
        ecfg.ramsey_phases = deepcopy(RAMSEY_PHASES)
        ecfg.swept_params = ["decoder_occupation", "ramsey_phase"]
        ecfg.spectroscopy_phase_correction_mode = "final_analyzer"
        columns[cycle] = (cfg, data)
    return columns


def convert_columns(jobs, converted_dir):
    """-> {cycle: ([OrthoColumn jobs], [source job IDs])} for old column jobs."""
    by_cycle = {}
    for job in jobs:
        for cycle, (cfg, data) in split_column_job(job).items():
            path = converted_dir / (f"converted_{job.job_id}_q{cycle}_"
                                    f"{MBROrthoColumnExperiment.__name__}.h5")
            child = write_converted(MBROrthoColumnExperiment, "MBROrthoColumnProgram",
                                    [job], cfg, data, path)
            children, sources = by_cycle.setdefault(cycle, ([], []))
            children.append(child)
            sources.append(job.job_id)
    return dict(sorted(by_cycle.items()))


def migrate_orthogonality(job_ids, out_root=None, load_shots=True, notes="", timing=None, name=None):
    """Convert one zero-cycle orthogonality dataset. -> the saved MBROrthogonalityExperiment."""
    paths, jobs = _load_old_jobs(job_ids, timing, load_shots)
    out_root = Path(out_root) if out_root else assembled_data.experiment_root(paths[job_ids[0]])
    for job in jobs:
        if "decoder_analyzer_rows" not in job.cfg.expt:
            raise ValueError(f"{job.job_id} is not an orthogonality job")
    (children, sources), = convert_columns(jobs, out_root / assembled_data.CONVERTED_DIR).values()
    ortho = MBROrthogonalityExperiment.from_children(children, job_ids=sources, notes=notes)
    ortho.analyze()
    ortho.save(save_name(name, job_ids), directory=out_root / assembled_data.ASSEMBLED_DIR)
    return ortho


def migrate_propagator(job_ids, out_root=None, load_shots=True, notes="", timing=None, name=None):
    """Convert one propagator dataset. -> the saved MBRHamTomoExperiment.

    No calibration set is attached: the old jobs name none. Pass one to
    ``MBRHamTomoExperiment.from_parts`` to run the tomography.
    """
    paths, jobs = _load_old_jobs(job_ids, timing, load_shots)
    out_root = Path(out_root) if out_root else assembled_data.experiment_root(paths[job_ids[0]])
    for job in jobs:
        if "cycle_decoder_analyzers" not in job.cfg.expt:
            raise ValueError(f"{job.job_id} is not a propagator job")
    parts = []
    columns = convert_columns(jobs, out_root / assembled_data.CONVERTED_DIR).values()
    for index, (children, sources) in enumerate(columns):
        ortho = MBROrthogonalityExperiment.from_children(children, job_ids=sources, notes=notes)
        ortho.analyze()
        # The depths can share their first old job, so the part index is in the name.
        ortho.save(f"{save_name(None, sources)}_part{index}",
                   directory=out_root / assembled_data.ASSEMBLED_DIR)
        parts.append(ortho)
    tomo = MBRHamTomoExperiment.from_parts(parts, notes=notes)
    tomo.analyze()
    tomo.save(save_name(name, job_ids), directory=out_root / assembled_data.ASSEMBLED_DIR)
    return tomo


# --------------------------------------------------------------------------
# pairs: old section 7-2 pair jobs -> one TimeTrace per (initial, decoder) pair
# --------------------------------------------------------------------------

# Keys of the old pair jobs that the TimeTrace layout replaces. The pair's
# decoder is in each sweep row; the analysis-side correction goes to
# ``converted_from.source_notes`` (it was never played on the pulse).
OLD_PAIR_KEYS = (
    "cycle_decoder_analyzers", "cycle_decoder_analyzer", "floquet_cycle",
    "spectroscopy_prep_phases", "spectroscopy_prep_phase", ANALYZER_KEY,
    "offdiag_cycles", "offdiag_chunk_index", "offdiag_pair_index",
    "offdiag_decoder_occupation", "offdiag_decoder_phase_correction_deg",
)


def pair_rows(job):
    """-> (decoder, [(cycle, analyzer phase) per saved row]) of one old pair job."""
    ypts = np.asarray(job.data["ypts"])
    decoders = {tuple(int(n) for n in row[1:-1]) for row in ypts.tolist()}
    if len(decoders) != 1:
        raise ValueError(f"{job.job_id}: {len(decoders)} decoders in one pair job")
    if not np.array_equal(ypts, np.asarray(job.cfg.expt.cycle_decoder_analyzers, dtype=float)):
        raise ValueError(f"{job.job_id}: saved rows do not match its config")
    decoder = decoders.pop()
    recorded = job.cfg.expt.get("offdiag_decoder_occupation")
    if recorded is not None and tuple(int(n) for n in recorded) != decoder:
        raise ValueError(f"{job.job_id}: offdiag_decoder_occupation {recorded} is not the "
                         f"swept decoder {decoder}")
    return decoder, [(int(row[0]), float(row[-1])) for row in ypts.tolist()]


def merge_pair_jobs(chunk_jobs):
    """-> (cfg, data, source_notes) of one TimeTrace from the time chunks of one old pair.

    An old pair job sweeps rows (cycle, decoder, analyzer phase) outer and the
    preparation phase 0/180 inner, so old point ``p = 2 * row + prep``. The
    new trace sweeps the cycles (outer) and :data:`RAMSEY_PHASES` (inner).
    """
    chunk_jobs = sorted(chunk_jobs, key=lambda job: int(job.cfg.expt.get("offdiag_chunk_index", 0)))
    reference = json.dumps(_strip(chunk_jobs[0].cfg, OLD_PAIR_KEYS), cls=NpEncoder, sort_keys=True)
    rows_by_job, decoder = [], None
    for job in chunk_jobs:
        if json.dumps(_strip(job.cfg, OLD_PAIR_KEYS), cls=NpEncoder, sort_keys=True) != reference:
            raise ValueError(f"{chunk_jobs[0].job_id} and {job.job_id} differ in more than "
                             f"the cycles")
        if not np.allclose(job.data["xpts"], [0., 180.]):
            raise ValueError(f"{job.job_id}: preparation phases {job.data['xpts']}")
        job_decoder, rows = pair_rows(job)
        if decoder is not None and job_decoder != decoder:
            raise ValueError(f"{job.job_id}: decoder differs between chunks")
        decoder = job_decoder
        rows_by_job.append({row: i for i, row in enumerate(rows)})

    cycles = sorted({cycle for rows in rows_by_job for cycle, _ in rows})
    owner = {}
    for index, rows in enumerate(rows_by_job):
        for cycle in {cycle for cycle, _ in rows}:
            if cycle in owner:
                raise ValueError(f"cycle {cycle} appears in two chunks")
            if (cycle, 0.) not in rows or (cycle, 90.) not in rows:
                raise ValueError(f"{chunk_jobs[index].job_id}: cycle {cycle} lacks an analyzer phase")
            owner[cycle] = index
    shots = all(key in job.data for job in chunk_jobs for key in SHOT_KEYS)

    data = dict(xpts=np.asarray(RAMSEY_PHASES), ypts=np.asarray(cycles))
    picks = []  # (job index, old point) per new point; new order: cycle, analyzer, prep
    for cycle in cycles:
        rows = rows_by_job[owner[cycle]]
        picks += [(owner[cycle], 2 * rows[(cycle, phi)] + prep)
                  for phi in (0., 90.) for prep in (0, 1)]
    for key in POINT_KEYS:
        flat = [np.asarray(job.data[key]).reshape(-1) for job in chunk_jobs]
        data[key] = np.asarray([flat[j][p] for j, p in picks]).reshape(len(cycles), 4)
    if shots:
        for key in SHOT_KEYS:
            arrays = [np.asarray(job.data[key]) for job in chunk_jobs]
            data[key] = np.asarray([arrays[j][p] for j, p in picks])

    first = chunk_jobs[0].cfg.expt
    source_notes = dict(
        old_program="EncodingPropagatorProgram (notebook section 7-2 pair job)",
        pair_index=first.get("offdiag_pair_index"),
        chunk_job_ids=[job.job_id for job in chunk_jobs],
        analysis_phase_per_cycle_deg=first.get("offdiag_decoder_phase_correction_deg"),
        analysis_phase_note=("the decoder's diagonal Stark correction, which the section 7-2 "
                             "analysis applied after acquisition; on the pulse the analyzer "
                             "correction was final_analyzer_phase_per_cycle_deg"),
    )
    cfg = AttrDict(_strip(chunk_jobs[0].cfg, OLD_PAIR_KEYS))
    ecfg = cfg.expt
    ecfg.spectroscopy_final_occupations = list(decoder)
    ecfg.floquet_cycles = [int(n) for n in cycles]
    ecfg.ramsey_phases = deepcopy(RAMSEY_PHASES)
    ecfg.swept_params = ["floquet_cycle", "ramsey_phase"]
    return cfg, data, source_notes


def migrate_pairs(job_ids, out_root=None, load_shots=True, notes="", timing=None):
    """Convert the old pair jobs of one realization. -> {(initial, final): TimeTrace}.

    The jobs of one (initial, decoder) pair are its time chunks; each pair
    becomes one ``MBRTimeTraceExperiment`` file. The caller groups the traces
    (diagonal ones into a Spectrum, the rest into an MBRTimeTraceSetExperiment).
    """
    paths, jobs = _load_old_jobs(job_ids, timing, load_shots)
    out_root = Path(out_root) if out_root else assembled_data.experiment_root(paths[job_ids[0]])
    converted_dir = out_root / assembled_data.CONVERTED_DIR
    grouped = {}
    for job in jobs:
        if "cycle_decoder_analyzers" not in job.cfg.expt:
            raise ValueError(f"{job.job_id} is not a section 7-2 pair job")
        initial = tuple(int(n) for n in job.cfg.expt.spectroscopy_occupations)
        decoder, _ = pair_rows(job)
        grouped.setdefault((initial, decoder), []).append(job)
    traces = {}
    for pair, chunk_jobs in grouped.items():
        cfg, data, source_notes = merge_pair_jobs(chunk_jobs)
        path = converted_dir / (f"converted_{chunk_jobs[0].job_id}_x{len(chunk_jobs)}_"
                                f"{MBRTimeTraceExperiment.__name__}.h5")
        traces[pair] = (write_converted(MBRTimeTraceExperiment, "MBRTimeTraceProgram",
                                        chunk_jobs, cfg, data, path, source_notes),
                        "+".join(job.job_id for job in chunk_jobs))
    return traces


MIGRATIONS = {"stark_cal": migrate_stark_cal, "spectrum": migrate_spectrum,
              "orthogonality": migrate_orthogonality, "propagator": migrate_propagator,
              "disorder": migrate_disorder}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("job_list", help="YAML/JSON file with kind, job_ids, notes")
    parser.add_argument("--out-root", help="experiment root to write under "
                        "(default: the old files' experiment root)")
    parser.add_argument("--no-shots", action="store_true",
                        help="do not copy the per-shot idata/qdata arrays")
    args = parser.parse_args(argv)

    job_list = read_job_list(args.job_list)
    kind = job_list.get("kind")
    if kind not in MIGRATIONS:
        parser.error(f"kind must be one of {sorted(MIGRATIONS)}, got {kind!r}")
    notes = " ".join(str(part) for part in (job_list.get("dataset"), job_list.get("notes")) if part)
    extra = {}
    if kind in ("spectrum", "disorder") and job_list.get("calibration_job_ids"):
        extra["calibration_job_ids"] = job_list["calibration_job_ids"]
    if kind == "disorder" and job_list.get("calibration_manifest"):
        extra["calibration_manifest"] = job_list["calibration_manifest"]
    jobs = job_list["realizations"] if kind == "disorder" else job_list["job_ids"]
    result = MIGRATIONS[kind](jobs, out_root=args.out_root,
                              load_shots=not args.no_shots, notes=notes, **extra)
    print(f"{len(result.children)} converted job files; manifest {result.manifest_path}")


if __name__ == "__main__":
    main()
