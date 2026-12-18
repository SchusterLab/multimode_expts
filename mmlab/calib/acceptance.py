"""The acceptance phase of autocal as calibration nodes: the many-body Rabi walk of n photons from M1 into the storage
modes (stream J of phase 3; the old experiments/autocal/_walk.py, jonginn's walks of 2026-12-01).

  readout_calibration  per-step confusion matrices of the sequential multiparity readout (Fock 0..3 prepared in each
                       read mode, 10000 reps); every diagonal element >= 0.5 and every condition number < 5
                       (fitting.walk.CONFUSION_AUTOCAL). Writes q:readout.confusion.sequential (C[prepared][measured]
                       [step]) and q:readout.confusion.sequential_modes (0 = M1, k = S<k>).
  walk_n<n>            [n, 0, .., 0] in (M1, storages), the Floquet swap train of all storages with the phase matrix,
                       every mode read after each cycle count from 0 to 2 x the window 1 / (g sqrt(N_stor)), corrected
                       with those matrices, against the closed central-boson model (theory.qsim.agp_ensemble); the
                       pass rule of fitting.walk.check_walk (WALK_AUTOCAL: the photons leave M1, M1 follows the model,
                       the storages move together). Writes nothing (a test of everything before it).

Interim (agreed 12-18): both nodes run the ported Experiments (MultiParityConfusionMatrixSequentialExperiment,
FockPopulationSequentialReadoutExperiment) through a `PortScan`, not timelines. The sequential multiparity readout
chooses the phase of its second pi/2 from the bit-0 read: a phase that depends on an earlier measurement, which the
timeline IR does not have (docs/labdev/nodes.md, "Open design items"). A PortScan acquires itself
(LabdevBackend.measure calls its run_in): a LabdevStation from the job's configuration, the Experiment built as
mmlab.jobs.make, acquire, analyze, one labdev run with the Experiment's arrays and the node's result. The node
function still reads its own keys through the node's view; the port reads the rest through the station, so the
declared reads of these nodes are patterns (for the graph edges) and the audit does not cover them.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from fitting.walk import (
    CONFUSION_AUTOCAL,
    WALK_AUTOCAL,
    check_readout_confusion,
    check_walk,
    fit_readout_confusion,
    fit_walk,
    window_us,
)
from mmlab.core.node import Measure, node
from mmlab.core.run import Data, analyze

from .storage import STORS

SYNC_CYCLES = 2                 # scramble_sync_cycles of the Floquet calibration in use (CFG-FL-20261208-00250)
CAL_EXPT = "qsim.multiparity_confusion_matrix_sequential:MultiParityConfusionMatrixSequentialExperiment"
WALK_EXPT = "qsim.fock_population_sequential:FockPopulationSequentialReadoutExperiment"
# jonginn JOB-20261201-00004 settings (the old _walk.WALK)
WALK = dict(expts=1, reps=1000, rounds=1, qubits=[0], f0g1_cavity=1, normalize=False, active_reset=True,
            man_reset=True, pre_relax_delay=100, relax_delay=200, postpulse=True, init_fock=False, init_stor=0,
            ro_stor=0, readout="multiparity", parity_fast=False, cond_sec_phase=-90, phase_second_pulse=180,
            update_phases=True, prepulse=False, swept_params=["floquet_cycle"], prep_herald="none",
            multiparity_confusion_matrix=None, avoid_yoko=False)


# ---- a scan that runs a port Experiment -----------------------------------------------------------------------------
@dataclass
class PortScan:
    """A port Experiment as a node's scan. expt(station) -> the Experiment's cfg.expt; fit(Data) gets the Experiment
    in data.report["expt"] and the station in data.report["station"]."""
    name: str
    experiment: str                                 # mmlab.jobs.experiment_class spec ("module:Class")
    expt: Callable
    fit: Callable | None = None
    meta: dict = field(default_factory=dict)
    title: str = ""
    timeline: None = None
    outer: None = None
    reps: int = 0

    def run_in(self, ctx, extra: dict) -> dict:
        from mmlab import jobs
        from mmlab.station import LabdevStation
        station = LabdevStation.from_ctx(ctx)
        cls = jobs.experiment_class(self.experiment)
        cfg = self.expt(station)
        e = jobs.make(station, cls, cfg)
        e.acquire(progress=False)
        data = Data(x={}, units={}, z={}, shots={}, reads=[], report=dict(expt=e, station=station))
        result = analyze(self, data)
        arrays, _ = jobs.split_data(getattr(e, "data", None) or {})
        clean = {k: v for k, v in result.items() if not k.startswith("_")}
        clean = json.loads(json.dumps(clean, default=_plain))
        run_cfg = json.loads(json.dumps(dict(port=self.experiment, expt=cfg, params=self.meta, **(extra or {})),
                                        default=_plain))
        rid = ctx.save(self.name, arrays, clean, cfg=run_cfg, title=self.title or f"{self.name} (port)",
                       figure=None if station.is_mock else jobs.figure_png(e))
        clean["run"] = rid
        return clean


def _plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return str(v)


# ---- settings -------------------------------------------------------------------------------------------------------
def floquet_settings(sync_cycles: int) -> dict:
    """FLOQUET_DEFAULTS with the tProc gap between Floquet pulses (the frequencies and phases depend on it)."""
    from experiments.qsim.notebook_helpers.defaults import FLOQUET_DEFAULTS
    return dict(FLOQUET_DEFAULTS, scramble_sync_cycles=int(sync_cycles), floquet_sync_delay=int(sync_cycles))


def base_settings(stors, n, sync_cycles) -> dict:
    from experiments.qsim.notebook_helpers.defaults import ACTIVE_RESET_DEFAULTS
    stors = list(stors)
    return dict(WALK, **ACTIVE_RESET_DEFAULTS, **floquet_settings(sync_cycles), swap_stors=stors, storage_reset=stors,
                ro_stors=[0, *stors], detunings=[0.0] * len(stors), occupations=[int(n)] + [0] * len(stors))


def walk_cycles(station, stors, sync_cycles) -> list[int]:
    """0 .. 2 x the window, in Floquet cycles of the compiled program."""
    from experiments.floquet_timing import station_floquet_hardware
    hw = station_floquet_hardware(station, list(stors), int(sync_cycles))
    return list(range(0, int(np.ceil(2 * window_us(hw.couplings_MHz, len(stors)) / hw.floquet_cycle_us)) + 1))


# ---- estimators -----------------------------------------------------------------------------------------------------
def fit_calibration_node(modes):
    """fitting.walk.fit_readout_confusion on the Experiment's matrices (prepared, measured, step), check with
    CONFUSION_AUTOCAL: `matrices` (nested lists) for the proposal."""
    def fit(d: Data) -> dict:
        e = d.report["expt"]
        data = e.data
        if "multiparity_confusion_matrices" not in data:
            e.analyze(data=data)
        mats = np.asarray(data.get("multiparity_confusion_matrices", np.full((0,), np.nan)), float)
        if mats.shape != (4, 4, len(modes)):
            return dict(ok=False, reason=f"no calibration matrices (shape {mats.shape})", reason_code="")
        r = dict(fit_readout_confusion(mats))
        why = check_readout_confusion(r, **CONFUSION_AUTOCAL) if r.get("ok") else ""
        if why:
            r.update(ok=False, reason=why, reason_code=getattr(why, "code", ""))
        elif r.get("ok"):
            r["reason_code"] = ""
        r["min_diagonal_per_step"] = [float(v) for v in np.min(r.pop("_diagonals"), axis=1)] if "_diagonals" in r else []
        r["condition_per_step"] = [float(v) for v in r.pop("_conditions", [])]
        r["_matrices"] = mats.tolist()
        return r
    return fit


def floquet_hardware(station, stors, sync_cycles):
    """Couplings, cycle time and physical Kerr of the Floquet train (experiments.floquet_timing, from the station)."""
    from experiments.floquet_timing import station_floquet_hardware
    return station_floquet_hardware(station, list(stors), int(sync_cycles))


def fit_walk_node(stors, n, sync_cycles, hw_of=floquet_hardware):
    """The walk against the central-boson model (couplings and cycle time of the compiled program, physical Kerr -|K|
    as experiments.floquet_timing), fitting.walk.fit_walk and check_walk with WALK_AUTOCAL."""
    def fit(d: Data) -> dict:
        from theory.qsim.agp_ensemble import ensemble_populations
        e, station = d.report["expt"], d.report["station"]
        data = e.data
        if "n_mean_corrected" not in data:
            e.analyze(data=data)
        if "n_mean_corrected" not in data:
            return dict(ok=False, reason="no readout calibration in the walk (run readout_calibration first)",
                        reason_code="readout")
        params = (e.recorded_derived_params() if hasattr(e, "recorded_derived_params") else None) or {}
        hw = hw_of(station, stors, sync_cycles)
        cycle_us = float(params.get("floquet_cycle_us", hw.floquet_cycle_us))
        g = (np.array([params["couplings_MHz"][s - 1] for s in stors]) if "couplings_MHz" in params
             else np.asarray(hw.couplings_MHz, float))
        t = np.asarray(data["xpts"], float).reshape(-1) * cycle_us
        meas = np.asarray(data["n_mean_corrected"], float)
        modes = [0, *stors]
        model = ensemble_populations(n, [[0.0] * len(stors)], g, float(hw.physical_kerr_MHz), list(stors),
                                     [[n] + [0] * len(stors)], modes, t)[0]
        r = dict(fit_walk(t, meas, model, n, g))
        why = check_walk(r, **WALK_AUTOCAL) if r.get("ok") else ""
        if why:
            r.update(ok=False, reason=why, reason_code=getattr(why, "code", ""))
        r.update(coupling_kHz=float(1e3 * np.mean(g)), cycle_us=cycle_us, kerr_MHz=float(hw.physical_kerr_MHz))
        r["_arrays"] = dict(time_us=t, n_mean=meas, model=model)
        return r
    return fit


# ---- nodes ----------------------------------------------------------------------------------------------------------
def port_reads(stors) -> list:
    """What the ports read through the station (patterns, for the graph edges)."""
    return ["q:readout.*", "q:qubit.*", "q:active_reset.*", "M1:*", "M1-D2:swap.*", ":storage.ramp_sigma",
            *[f"M1-S{k}:swap.*" for k in stors], *[f"M1-S{k}:floquet.*" for k in stors]]


def readout_calibration(dev, stors=STORS, n=3, sync_cycles=SYNC_CYCLES, reps=10000):
    """The sequential readout calibration (old acceptance.readout_calibration)."""
    stors = [int(k) for k in stors]
    modes = [0, *stors]

    def expt(station):
        return dict(base_settings(stors, n, sync_cycles), reps=int(reps), floquet_cycles=[0],
                    background_occupations=[0] * len(modes), multiparity_confusion_matrices=None)
    scan = PortScan("readout_calibration", CAL_EXPT, expt, fit_calibration_node(modes),
                    meta=dict(stors=stors, reps=reps, sync_cycles=sync_cycles))
    return Measure(scan, propose=lambda r: {"q:readout.confusion.sequential": r["_matrices"],
                                            "q:readout.confusion.sequential_modes": modes})


def walk(dev, stors=STORS, n=3, sync_cycles=SYNC_CYCLES, reps=1000):
    """The walk from [n, 0, ..] (old acceptance.walk_n<n>), corrected with q:readout.confusion.sequential. Writes
    nothing."""
    stors = [int(k) for k in stors]
    mats = dev.get("q", "readout.confusion.sequential")
    ro = dev.get("q", "readout.confusion.sequential_modes")
    cal = dict(matrices=mats, ro_stors=list(ro)) if mats is not None and ro is not None else None

    def expt(station):
        return dict(base_settings(stors, n, sync_cycles), reps=int(reps),
                    floquet_cycles=walk_cycles(station, stors, sync_cycles), multiparity_confusion_matrices=cal)
    scan = PortScan(f"walk_n{n}", WALK_EXPT, expt, fit_walk_node(stors, n, sync_cycles),
                    meta=dict(stors=stors, n=n, reps=reps, sync_cycles=sync_cycles))
    return Measure(scan)


CONF = ["q:readout.confusion.sequential", "q:readout.confusion.sequential_modes"]


def acceptance_nodes(stors=STORS, n=3) -> list:
    st = [int(k) for k in stors]
    pr = port_reads(st)
    return [node(reads=pr, writes=CONF, name="readout_calibration", reps="reps")(readout_calibration).with_(stors=st, n=n),
            node(reads=pr + CONF, writes=[], name=f"walk_n{n}", reps="reps")(walk).with_(stors=st, n=n)]


def phases(stors=STORS, n=3) -> dict:
    return {"acceptance": acceptance_nodes(stors, n)}
