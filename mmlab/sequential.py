"""The v1 "sequential experiments" (experiments/sequential_experiment*.py) on tProc v2 and labdev.

A sequential experiment runs one Experiment many times while it steps something between the runs: a JPA flux current
and pump power, the coupler current, an RB depth. v1 built its instruments itself (`YokogawaGS200(address=...148)`
for the coupler, `...149` for the JPA flux, `SignalCore(address="10001E48")` for the JPA pump). Here every instrument
comes from the LabdevStation (`yoko_coupler`, `yoko_jpa`, `jpa_pump`: labdev's drivers, so the setup's limits and
ramp rates apply to every write), and every Experiment is the mmlab tProc v2 port (`mmlab.autocal.port_class`, built
with `mmlab.jobs.make` on the station's configuration).

What the notebooks use (grep of measurement_notebooks/ and experiments/autocal, 2026-12-11): only two v1 classes of
sequential_experiment_classes.py, and no function of sequential_experiment.py:
  * histogram_sweep_class: `histogram_jpa_current_sweep`, `histogram_jpa_gain_current_sweep` (guan/jpa_calib.py,
    jonginn/single_qubit_manualcalibrate.py, raph / connie autocalibrate_v2 notebooks);
  * MM_DualRailRB: `SingleBeamSplitterRBPostSelection_sweep_depth` (the same notebooks).
autocal does not use them. Ported here: those two classes, and the coupler-current sweeps of sequential_experiment.py
(dc_flux_sweep, manipulate_dc_flux_sweep, manipulate_spectroscopy_dc_flux_sweep, fluxspectroscopy_f0g1_dc_flux_sweep,
cavity_t1_dc_flux_sweep, cavity_t1_dc_flux_sweep_new, pulseprobe_f0g1_dc_flux_sweep: the only v1 code that steps
the coupler). Not ported (no notebook calls them): sidebands_class, man_f0g1_class and the other ~50 functions and
classes of sequential_experiment.py.

How:
  * The classes subclass the v1 class and reuse its pure parts unchanged (map_sequential_cfg_to_experiment,
    initialize_expt_sweep, save_sweep_data, perform_historgam_analysis, perform_lineplotting, get_reps,
    perform_RB_analysis). The sweep methods are rewritten line for line from v1, because v1 builds the Experiment
    and writes the instruments inline; only those two things differ. The coupler sweeps are a table (COUPLER_SWEEPS)
    of what each v1 function does, run by one loop with v1's order: ramp to 0, each point (expt updates as v1), the
    final current.
  * Parameters: v1 read the sweep's section and the Experiment's defaults from the exp_param_file
    (configs/experiment_config.yml) and the notebooks replaced the sweep section. Here the same file is read (the
    repo's configs/experiment_config.yml unless `exp_param_file` is given), and the job's parameters are merged over
    the sweep section; v1's map_sequential_cfg_to_experiment then copies the keys the Experiment's section has.
  * Files: as v1 (the sweep HDF5 file of the histogram sweeps, the per-depth files in the RB sweep's directory, one
    file per point of the coupler sweeps), under station.data_path.
  * labdev runs (`sink`, see sequential()): one per file v1 writes. A histogram current sweep is one run (v1 writes
    one sweep file; the gain x current sweep writes one per gain, so one run per gain); the RB and coupler sweeps store
    one run per point (v1 writes one Experiment file per depth / current). A sweep that stops on an error still stores
    the points it has (result `complete: false`).

Limits: before the first write of a sweep, the whole sweep (every point, and where v1 goes before and after it) is
checked against the setup's limits that labdev's drivers hold: |I| <= limits.max_abs_level.current and a slew (or
`slew: none`) for the Yokogawas, power <= limits.max_power for the pump; v1's own bounds stay (JPA flux -10..10 mA,
pump -15..-5 dBm). A setup that gives a source no current limit (the BF5 JPA flux today) refuses the sweep before
anything is written. `SweepRefused` says which source, which points, which limit and the setup key. Only an offline
station's mock sources (experiments.mock_hardware, no labdev driver) skip the check, with a printed note.

Deviations from v1 (all sweeps):
  * the sources: v1 opened the instrument by address; here the station's. v1's sweeprate (2 mA/s, 0.5 mA/s) is not
    used: labdev's driver ramps every write at the setup's slew (BF5 coupler 0.2 mA/s);
  * order of the source calls: current mode, output on, then the level (v1: output on, then mode, then the level). The
    pump: power, then output on (v1: output on, then power), so the output never comes on at a stale power;
  * v1's per-point safety stop of the coupler sweeps (`|I| > 30 mA: break`, after the points before it had run) is
    replaced by the up-front check, which refuses the sweep before any point;
  * v1 never set the coupler for these sweeps (they ran in a notebook, not on the worker). In a labdev job the
    histogram and RB sweeps start with `station.set_coupler_for` (as the worker before every job; `avoid_yoko`,
    `coupler_current` as usual); the coupler sweeps own the coupler and leave it where v1 left it;
  * `relax_delay` (job parameter, us): sets device.readout.relax_delay for the sweep. The notebooks set it on
    `class_for_exp.yaml_cfg`, which v1 never passed to the Experiment (it read config_file); so v1 ignored it.

Kept from v1 although it cannot run (the port fails where v1 failed, after the coupler was set for the first point):
  * cavity_t1_dc_flux_sweep and cavity_t1_dc_flux_sweep_new set a 3-element expt.f0g1_param; T1CavityExperiment
    (v1 and port) reads f0g1_param[3] (sigma) and fails;
  * with the repo's configs/experiment_config.yml, manipulate_dc_flux_sweep fails: ParityFreqExperiment's defaults have
    `qubit` but no `qubits`, which MM_base needs; an exp_param_file that has it runs (map_sequential_cfg_to_experiment
    copies only keys the Experiment's section already has, so a job parameter cannot add it).
"""
from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from experiments import sequential_experiment_classes as v1c  # noqa: E402
from slab import AttrDict  # noqa: E402

from . import jobs  # noqa: E402
from .station import LabdevStation, _Missing  # noqa: E402

EXP_PARAM_FILE = Path(__file__).resolve().parents[1] / "configs" / "experiment_config.yml"
V1_JPA_CURRENT_MA = (-10.0, 10.0)        # v1 set_jpa_current
V1_JPA_GAIN_DBM = (-15.0, -5.0)          # v1 set_jpa_gain; not applied here: the setup's max_power is the bound
                                         # (Dave 2026-12-11: 0 dBm for now, then a sweep up from low power)
TRUST = "no trust rule for sequential sweeps yet"


class SweepRefused(ValueError):
    """A sweep that would leave the setup's limits, refused before anything was written."""


# ------------------------------------------------------------------------------------------------ limits
def _flux_limit(station, attr: str, role: str, log=print) -> float | None:
    """The largest |current| (A) the setup allows on station.<attr>; None for an offline mock source (no driver)."""
    src = getattr(station, attr)
    if isinstance(src, _Missing):
        raise SweepRefused(f"{role}: this setup has no such source (mm_instruments); nothing was written")
    inst = getattr(src, "inst", None)
    if inst is None:
        if station.is_mock:
            log(f"{role}: mock source without a labdev driver, setup limits not checked")
            return None
        raise SweepRefused(f"{role}: {src!r} is not a labdev driver, so the setup's limits cannot be checked; "
                           f"nothing was written")
    name = getattr(src, "name", attr)
    mal = getattr(inst, "max_abs_level", None) or {}
    if "current" not in mal:
        raise SweepRefused(f"{role} ({name}): the setup gives no current limit (instruments.{name}.limits."
                           f"max_abs_level.current), so every write to it is refused until a person sets one; "
                           f"nothing was written")
    if not getattr(inst, "jumps_ok", False) and not (getattr(inst, "slew", None) or {}).get("level"):
        raise SweepRefused(f"{role} ({name}): the setup gives no slew for its level (instruments.{name}.slew), so "
                           f"every level write is refused; nothing was written")
    lim = float(mal["current"])
    state = getattr(inst, "state", {}) or {}
    rng, maxes = state.get("range"), getattr(inst, "MAX", {}).get("current", {})
    if state.get("function") == "current" and rng in maxes:      # the instrument's range, when known now
        lim = min(lim, float(maxes[rng]))
    return lim


def check_currents(station, attr: str, role: str, amps, extra: tuple | None = None, log=print) -> None:
    """Refuse (SweepRefused) unless every current in `amps` (A) is within the setup's limit for station.<attr>, and
    within `extra` = (lo, hi) A (v1's own bound) when given. Writes nothing."""
    amps = [float(a) for a in amps]
    if extra is not None:
        lo, hi = extra
        bad = [a for a in amps if not lo - 1e-15 <= a <= hi + 1e-15]
        if bad:
            raise SweepRefused(f"{role}: {len(bad)} of {len(amps)} currents outside v1's bound "
                               f"{lo * 1e3:g} .. {hi * 1e3:g} mA (e.g. {bad[0] * 1e3:g} mA); nothing was written")
    lim = _flux_limit(station, attr, role, log)
    if lim is None:
        return
    bad = [a for a in amps if abs(a) > lim + 1e-12]
    if bad:
        worst = max(bad, key=abs)
        raise SweepRefused(f"{role} ({getattr(station, attr).name}): the sweep reaches {worst * 1e3:g} mA "
                           f"({len(bad)} of {len(amps)} points), above this setup's limit {lim * 1e3:g} mA; "
                           f"nothing was written")


def check_powers(station, dbms, log=print) -> None:
    """Refuse unless every pump power (dBm) is a number at or below the setup's max_power, which the setup must give
    (v1's -15..-5 dBm is not used: Dave 2026-12-11, the bound comes from what the HEMT can take). Writes nothing."""
    dbms = [float(p) for p in dbms]
    bad = [p for p in dbms if p != p]
    if bad:
        raise SweepRefused("JPA pump: a power is not a number; nothing was written")
    src = station.jpa_pump
    if isinstance(src, _Missing):
        raise SweepRefused("JPA pump: this setup has no such source (mm_instruments); nothing was written")
    inst = getattr(src, "inst", None)
    if inst is None:
        if not station.is_mock:
            raise SweepRefused(f"JPA pump: {src!r} is not a labdev driver; nothing was written")
        log("JPA pump: mock source without a labdev driver, setup limits not checked")
        return
    top = getattr(inst, "max_power", None)
    if top is None:
        raise SweepRefused(f"JPA pump ({src.name}): the setup gives no limits: {{max_power: dBm}}; nothing was written")
    bad = [p for p in dbms if p > top]
    if bad:
        raise SweepRefused(f"JPA pump ({src.name}): the sweep reaches {max(bad):g} dBm, above this setup's max_power "
                           f"{top:g} dBm; nothing was written")


# ------------------------------------------------------------------------------------------------ helpers
def load_params(exp_param_file=None) -> dict:
    with open(exp_param_file or EXP_PARAM_FILE) as f:
        return yaml.safe_load(f)


def port(experiment_class: str, experiment_name: str):
    """The mmlab port of v1's `meas.<experiment_class>.<experiment_name>` (as mmlab.autocal resolves step classes)."""
    from .autocal import port_class
    return port_class(f"{experiment_class}.{experiment_name}")


def build(station, experiment_class: str, experiment_name: str, expt: dict, path=None, prefix=None):
    """v1's `meas.<class>.<name>(soccfg, path, prefix, config_file)` + `run_exp.cfg.expt = loaded[name]`, on the port
    and the station's configuration (mmlab.jobs.make), with v1's path and file prefix."""
    cls = port(experiment_class, experiment_name)
    e = jobs.make(station, cls, expt)
    if path is not None or prefix is not None:
        from slab import get_next_filename
        e.path, e.prefix = str(path or e.path), prefix or e.prefix
        Path(e.path).mkdir(parents=True, exist_ok=True)
        e.fname = os.path.join(e.path, get_next_filename(e.path, e.prefix, suffix=".h5"))
    return e


def _plain(v):
    return json.loads(json.dumps(v, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def _figure() -> bytes | None:
    if not plt.get_fignums():
        return None
    import io
    buf = io.BytesIO()
    plt.gcf().savefig(buf, format="png", dpi=100, bbox_inches="tight")
    return buf.getvalue()


def _set_flux(src, amps: float):
    """A current on a station FluxSource: current mode, output on, the level (the driver ramps it at the setup's slew)."""
    for call, arg in (("set_mode", "current"), ("set_output", True)):
        if hasattr(src, call):                 # experiments.mock_hardware.MockYokogawa (offline) has no set_mode
            getattr(src, call)(arg)
    src.ramp_current(float(amps))


class _OnStation:
    """What the v1 sequential_base_class gets from its config and exp_param files, from a LabdevStation instead."""

    def __init__(self, station: LabdevStation, path=None, prefix=None, exp_param_file=None, sink=None, log=print):
        self.station, self.sink, self.log = station, sink, log
        self.soccfg = station.soccfg
        self.path = str(path or station.data_path)
        self.prefix = prefix
        self.config_file = str(station.hardware_config_file)
        self.exp_param_file = str(exp_param_file or EXP_PARAM_FILE)
        self.config_thisrun = None
        self.yaml_cfg = AttrDict(station.plain_cfg())
        self.loaded = load_params(self.exp_param_file)
        self.stored: list = []
        self.live = None                       # ctx.live of the job (sequential() sets it): previews while it runs
        self.live_streams: dict = {}

    def live_point(self, stream: str, x: float, xlabel: str, **values):
        """Append one point of a sweep to the job's live preview (stream per name; series as given, drawn raw)."""
        if not callable(self.live):
            return
        try:
            s = self.live_streams.get(stream)
            if s is None:
                s = self.live_streams[stream] = self.live(stream, kind="1d", show=["raw"], xlabel=xlabel,
                                                          ylabel=", ".join(values))
            s.append([float(x)], **{k: [float(v)] for k, v in values.items()})
        except Exception as e:                 # a preview never stops a measurement
            self.log(f"live preview off: {e}")
            self.live = None

    def _store(self, **run):
        if self.sink is not None:
            self.stored.append(self.sink(**run))

    # the v1 instrument calls, on the station's sources
    def set_jpa_current(self, jpa_current):
        """v1: mA, -10..10 mA; here station.yoko_jpa (labdev driver: the setup's limit applies to the write too)."""
        if not (V1_JPA_CURRENT_MA[0] <= jpa_current <= V1_JPA_CURRENT_MA[1]):
            raise ValueError("jpa_current must be between -10 mA and 10 mA.")
        check_currents(self.station, "yoko_jpa", "JPA flux", [jpa_current * 1e-3], log=self.log)
        _set_flux(self.station.yoko_jpa, jpa_current * 1e-3)

    def set_jpa_gain(self, jpa_gain):
        """v1: dBm, -15..-5 dBm; here up to the setup's max_power on station.jpa_pump: power first, then output on
        (v1: the other way round)."""
        check_powers(self.station, [jpa_gain], log=self.log)
        p = self.station.jpa_pump
        p.open_device()
        p.set_power(float(jpa_gain))
        p.set_output_state(True)
        p.close_device()

    def close_prev_plots(self):
        plt.close("all")                       # v1 also cleared the notebook output (IPython clear_output)


# ------------------------------------------------------------------------------------------------ histogram
class histogram_sweep_class(_OnStation, v1c.histogram_sweep_class):  # noqa: N801  (v1's name)
    """v1 histogram_sweep_class on the station: HistogramExperiment (single_qubit.single_shot port) per JPA point.

    Sweeps (run_sweep names as v1): histogram_jpa_current_sweep (jpa_current_start/stop/step, mA, np.arange as v1),
    histogram_jpa_gain_current_sweep (jpa_gain_start/stop/step dBm, np.arange, outer; a current sweep per gain).
    Data and files as v1: one sweep file per current sweep (keys jpa_current_sweep, the HistogramExperiment data per
    point, fids, confusion_matrix, thresholds, angle, contrast, jpa_current). v1's `histogram_gain_freq_sweep` name is
    dispatched to a method v1 never defined: kept (AttributeError)."""

    def __init__(self, station, path=None, prefix=None, exp_param_file=None, sink=None, log=print):
        _OnStation.__init__(self, station, path, prefix, exp_param_file, sink, log)
        self.experiment_class = "single_qubit.single_shot"
        self.experiment_name = "HistogramExperiment"

    def _arange(self, what):
        s = self.loaded[self.sweep_experiment_name]
        return np.arange(s[f"{what}_start"], s[f"{what}_stop"], s[f"{what}_step"])

    def plan(self) -> dict:
        out = {"jpa_current_mA": list(self._arange("jpa_current"))}
        if self.sweep_experiment_name == "histogram_jpa_gain_current_sweep":
            out["jpa_gain_dBm"] = list(self._arange("jpa_gain"))
        return out

    def check(self):
        """The whole sweep against the setup's limits and v1's bounds, before anything is written."""
        p = self.plan()
        lo, hi = V1_JPA_CURRENT_MA
        check_currents(self.station, "yoko_jpa", "JPA flux", [i * 1e-3 for i in p["jpa_current_mA"]],
                       extra=(lo * 1e-3, hi * 1e-3), log=self.log)
        if "jpa_gain_dBm" in p:
            check_powers(self.station, p["jpa_gain_dBm"], log=self.log)
        return p

    def histogram_jpa_current_sweep(self):
        """v1's loop; the Experiment is the port on the station's cfg, the current goes to station.yoko_jpa."""
        self.initialize_expt_sweep(keys=["jpa_current_sweep"])
        analysis_result = None
        done = 0
        try:
            for index, jpa_current in enumerate(self._arange("jpa_current")):
                print("Index: %s JPA Current = %s mA" % (index, jpa_current))
                self.loaded[self.experiment_name]["jpa_current"] = jpa_current
                self.set_jpa_current(jpa_current)

                run_exp = build(self.station, self.experiment_class, self.experiment_name,
                                self.loaded[self.experiment_name], self.path, self.prefix)
                if hasattr(run_exp.cfg.expt, "active_reset") and run_exp.cfg.expt.active_reset:
                    run_exp.cfg.device.readout.relax_delay = [5]   # v2 programs read relax_delay[q]
                print("Waiting for %s us" % run_exp.cfg.device.readout.relax_delay)
                run_exp.go(analyze=False, display=False, progress=False, save=False)
                run_exp.data["jpa_current"] = jpa_current

                analysis_result = self.perform_historgam_analysis(run_exp)
                gain = self.loaded[self.experiment_name].get("jpa_gain")
                self.live_point("fidelity" + (f", pump {float(gain):g} dBm" if gain is not None else ""), jpa_current,
                                "JPA current (mA)", fidelity=run_exp.data["fids"], contrast=run_exp.data["contrast"])
                self.save_sweep_data("jpa_current_sweep", jpa_current, run_exp)
                done += 1
                self.perform_lineplotting()
            self.perform_lineplotting()
        finally:
            self._store_sweep(done, len(self._arange("jpa_current")))
        return analysis_result

    def histogram_jpa_gain_current_sweep(self):
        self.initialize_expt_sweep()
        for index, gain in enumerate(self._arange("jpa_gain")):
            print("Index: %s Gain. = %s" % (index, gain))
            self.loaded[self.experiment_name]["jpa_gain"] = gain
            self.set_jpa_gain(gain)
            self.histogram_jpa_current_sweep()

    def _store_sweep(self, done, total):
        if not done:
            return
        arrays, _ = jobs.split_data(self.expt_sweep.data)
        gain = self.loaded[self.experiment_name].get("jpa_gain")
        result = dict(ok=False, trust=TRUST, complete=done == total, n_points=done, n_planned=total,
                      file=self.expt_sweep.fname)
        if gain is not None:
            result["jpa_gain_dBm"] = float(gain)
        self._store(name=f"sequential.{self.sweep_experiment_name}", data=arrays, result=result,
                    cfg=dict(sweep=_plain(self.loaded[self.sweep_experiment_name]),
                             expt=_plain(self.loaded[self.experiment_name])),
                    title=f"{self.sweep_experiment_name} (mmlab, tProc v2)"
                          + (f", pump {float(gain):g} dBm" if gain is not None else ""),
                    figure=_figure())

    def run_sweep(self, sweep_experiment_name):
        """v1: map the sweep section onto the Experiment's, then the sweep; here with the limit check in between."""
        self.sweep_experiment_name = sweep_experiment_name
        self.map_sequential_cfg_to_experiment()
        self.check()
        if sweep_experiment_name == "histogram_jpa_current_sweep":
            return self.histogram_jpa_current_sweep()
        elif sweep_experiment_name == "histogram_jpa_gain_current_sweep":
            return self.histogram_jpa_gain_current_sweep()
        elif sweep_experiment_name == "histogram_gain_freq_sweep":
            self.histogram_gain_freq_sweep()


# ------------------------------------------------------------------------------------------------ dual-rail RB
class MM_DualRailRB(_OnStation, v1c.MM_DualRailRB):  # noqa: N801  (v1's name)
    """v1 MM_DualRailRB on the station: SingleBeamSplitterRBPostSelection (single_qubit.rb_BSgate_postselection port)
    per depth of `depth_list`, rb_reps from v1's get_reps(depth), one file per depth in the sweep's directory, then
    v1's perform_RB_analysis (MM_DualRailRBFitting over that directory; failures printed, as v1). No instrument.
    The file prefix defaults to the sweep name (what the notebooks pass, and what the analysis looks for)."""

    def __init__(self, station, path=None, prefix=None, exp_param_file=None, sink=None, log=print, prev_data=None,
                 title=None):
        _OnStation.__init__(self, station, path, prefix, exp_param_file, sink, log)
        self.experiment_class = "single_qubit.rb_BSgate_postselection"
        self.experiment_name = "SingleBeamSplitterRBPostSelection"
        self.prev_data = prev_data
        self.title = title if title is not None else "Dual Rail RB Post Selection"

    def check(self):
        return {"depth_list": list(self.loaded[self.sweep_experiment_name]["depth_list"])}

    def SingleBeamSplitterRBPostSelection_sweep_depth(self, skip_ss=False):  # noqa: N802
        self.initialize_expt_sweep(keys=["filenames"], create_directory=True)
        path_for_expt = self.expt_sweep_dir_name
        depths = self.loaded[self.sweep_experiment_name]["depth_list"]
        for index, depth in enumerate(depths):
            print("Index: %s depth. = %s " % (index, depth))
            if index != 0 and skip_ss:
                self.loaded[self.experiment_name]["calibrate_single_shot"] = False
            self.loaded[self.experiment_name]["rb_depth"] = depth
            self.loaded[self.experiment_name]["rb_reps"] = self.get_reps(depth)

            run_exp = build(self.station, self.experiment_class, self.experiment_name,
                            self.loaded[self.experiment_name], path_for_expt, self.prefix or self.sweep_experiment_name)
            print(run_exp.cfg.expt)
            run_exp.go(analyze=False, display=False, progress=False, save=True)
            run_exp.cfg.expt.running_list = []
            self._store_point(run_exp, index, len(depths), dict(rb_depth=float(depth),
                                                                 rb_reps=float(self.get_reps(depth))))
            self.perform_RB_analysis(prefix=self.sweep_experiment_name, dir_path=path_for_expt)
        return self.sweep_experiment_name, path_for_expt

    def _store_point(self, run_exp, index, total, extra):
        _store_point(self, run_exp, index, total, extra, self.sweep_experiment_name)

    def run_sweep(self, sweep_experiment_name, skip_ss=False):
        self.sweep_experiment_name = sweep_experiment_name
        self.map_sequential_cfg_to_experiment()
        self.check()
        if sweep_experiment_name == "SingleBeamSplitterRBPostSelection_sweep_depth":
            return self.SingleBeamSplitterRBPostSelection_sweep_depth(skip_ss=skip_ss)


def _store_point(owner, run_exp, index, total, extra, sweep_name):
    arrays, scalars = jobs.split_data(run_exp.data)
    result = dict(scalars, ok=False, trust=TRUST, index=index, n_planned=total, file=run_exp.fname, **extra)
    cfg = dict(expt=_plain(dict(run_exp.cfg.expt)), sweep=_plain(owner.loaded.get(sweep_name)))
    if "sequences" in run_exp.data:
        cfg["sequences"] = _plain(run_exp.data["sequences"])
    figure = None if owner.station.is_mock else jobs.figure_png(run_exp, fit=False)
    owner._store(name=f"sequential.{sweep_name}", data=arrays, result=result, cfg=cfg,
                 title=f"{sweep_name} {index + 1}/{total} (mmlab, tProc v2)", figure=figure)


# ------------------------------------------------------------------------------------------------ coupler sweeps
def _linspace(a, b, n):
    return lambda s: list(np.linspace(s[a], s[b], s[n]))


def _no_update(state, s, e, index, value):
    yield


def _prep_flux_spec(s):
    """v1 fluxspectroscopy_f0g1_dc_flux_sweep: the f0g1 frequency (CubicSpline) and pi length (interp1d) of the current."""
    from scipy.interpolate import CubicSpline, interp1d
    x, y, z = (np.array(s[k]) for k in ("flux_sample_list", "f0g1_freq_sample_list", "pi_length_sample_list"))
    i = np.argsort(x)
    return dict(y=CubicSpline(x[i], y[i]), z=interp1d(x[i], z[i]))


def _upd_flux_spec(state, s, e, index, current):
    f, t = state["y"](current), state["z"](current)
    e["pre_sweep_pulse"][0][-1] = f
    e["pre_sweep_pulse"][2][-1] = t
    e["post_sweep_pulse"][0][-1] = f
    e["post_sweep_pulse"][2][-1] = t
    print("%d: F0G1 frequency %.6f" % (index, f))
    yield


def _upd_t1_fit(state, s, e, index, current):
    """v1 cavity_t1_dc_flux_sweep: f0g1 = a + b / (sqrt|cos(pi (I - sweet_spot) / period)| + c), as v1 wrote it."""
    aa, bb, cc = s["f0g1_freq_fit_param"][:3]
    xx = (current - s["sweet_spot"]) / s["period"]
    f0g1_freq = aa + bb / (np.sqrt(abs(np.cos(np.pi * xx))) + cc)
    print("New f0g1 freq: ", f0g1_freq, " (MHz)")
    e["f0g1_param"] = [f0g1_freq, s["f0g1_gain"], s["f0g1_pi"]]
    yield


def _upd_t1_new(state, s, e, index, current):
    """v1 cavity_t1_dc_flux_sweep_new: f0g1 from the interpolated lists; a T1 per step size (1 skipped below 0.55 mA)."""
    e["f0g1_param"] = [s["f0g1_freq_interped"][index], 15000, s["pi_length_interped"][index]]
    print("f0g1 parameters are ", e["f0g1_param"])
    for step in s["step_sizes"]:
        if step == 1 and current < 0.55:
            continue
        e["expts"] = 60 if step == 15 else 30
        e["step"] = step
        yield


def _prep_pulseprobe(s):
    if not s["prepulse_f0g1"]:
        return {}
    from scipy.interpolate import UnivariateSpline
    x, y = np.array(s["flux_sample_list"]), np.array(s["f0g1_freq_sample_list"])
    i = np.argsort(x)
    return dict(spline=UnivariateSpline(x[i], y[i]))


def _upd_pulseprobe(state, s, e, index, current):
    if s["prepulse_f0g1"]:
        f = state["spline"](current)
        print("New f0g1 freq: ", f, " (MHz)")
        e["pre_sweep_pulse"][0][-1] = f
    yield


@dataclass(frozen=True)
class CouplerSweep:
    """What one v1 coupler-sweep function does. `points(section)` -> the currents in `unit_A` (v1: mA, or A for
    dc_flux_sweep); `update(state, section, expt, index, current)` yields once per Experiment run at that current,
    after changing expt as v1 did; `prepare(section)` -> state (v1's splines)."""
    section: str
    experiment_class: str
    experiment_name: str
    points: Callable
    unit_A: float = 1e-3
    relax_delay: float | None = None
    end_A: float = 0.0
    record_current: bool = True
    prepare: Callable = staticmethod(lambda s: {})
    update: Callable = staticmethod(_no_update)


SQ = "single_qubit"
COUPLER_SWEEPS = {
    "dc_flux_sweep": CouplerSweep("DCFluxSweep", f"{SQ}.cavity_spectroscopy", "CavitySpectroscopyExperiment",
                                  _linspace("curr_start", "curr_stop", "curr_expts"), unit_A=1.0, record_current=False),
    "manipulate_dc_flux_sweep": CouplerSweep("ParityFreqExperimentDCSweep", f"{SQ}.parity_freq", "ParityFreqExperiment",
                                             _linspace("flux_start", "flux_stop", "flux_expts"), relax_delay=400,
                                             end_A=0.00032),
    "manipulate_spectroscopy_dc_flux_sweep": CouplerSweep(
        "manipulate_spectroscopy_dc_flux_sweep", f"{SQ}.pulse_probe_f0g1_spectroscopy",
        "PulseProbeF0g1SpectroscopyExperiment", _linspace("flux_start", "flux_stop", "flux_expts"), relax_delay=1000,
        end_A=0.00032),
    "fluxspectroscopy_f0g1_dc_flux_sweep": CouplerSweep(
        "FluxSpectroscopyF0g1ExperimentSweep", f"{SQ}.rf_flux_spectroscopy_f0g1", "FluxSpectroscopyF0g1Experiment",
        _linspace("flux_start", "flux_stop", "flux_expts"), relax_delay=200, end_A=0.00032, prepare=_prep_flux_spec,
        update=_upd_flux_spec),
    "cavity_t1_dc_flux_sweep": CouplerSweep("T1CavityExperiment_DC_sweep", f"{SQ}.t1_cavity", "T1CavityExperiment",
                                            _linspace("flux_start", "flux_stop", "flux_expts"), update=_upd_t1_fit),
    "cavity_t1_dc_flux_sweep_new": CouplerSweep("T1CavityExperiment_DC_sweep_new", f"{SQ}.t1_cavity",
                                                "T1CavityExperiment", lambda s: list(s["currents_interped"]),
                                                update=_upd_t1_new),
    "pulseprobe_f0g1_dc_flux_sweep": CouplerSweep(
        "PulseProbeF0g1SpectroscopyFluxSweepExperiment", f"{SQ}.pulse_probe_f0g1_spectroscopy",
        "PulseProbeF0g1SpectroscopyExperiment", _linspace("flux_start", "flux_stop", "flux_expts"), relax_delay=10,
        prepare=_prep_pulseprobe, update=_upd_pulseprobe),
}


class CouplerSweepRun(_OnStation):
    """One v1 coupler-sweep function (COUPLER_SWEEPS[name]) on the station's coupler source.

    v1 order: map the sweep section onto the Experiment's (v1's try/except over the Experiment's keys), coupler to 0,
    then per current: expt.current (the swept value, in the sweep's unit) unless dc_flux_sweep, the coupler to it,
    the expt updates of that function, the Experiment port with save=True (one file per run, as v1), then the
    coupler to where v1 leaves it (0.32 mA or 0). relax_delay as v1 wrote it, as a one-element list (v2 reads [q]). The coupler is not reset
    on an error, as v1."""

    def __init__(self, station, name: str, path=None, prefix=None, exp_param_file=None, sink=None, log=print):
        super().__init__(station, path, prefix, exp_param_file, sink, log)
        if name not in COUPLER_SWEEPS:
            raise ValueError(f"unknown coupler sweep {name!r}; known: {sorted(COUPLER_SWEEPS)}")
        self.name, self.spec = name, COUPLER_SWEEPS[name]
        self.sweep_experiment_name = self.spec.section
        self.experiment_name = self.spec.experiment_name

    def map_sequential_cfg_to_experiment(self):
        v1c.sequential_base_class.map_sequential_cfg_to_experiment(self)

    def plan(self) -> list[float]:
        return [float(c) for c in self.spec.points(self.loaded[self.spec.section])]

    def check(self) -> list[float]:
        """Every current the sweep sets (A), with the start at 0 and v1's final current, against the setup's limit."""
        amps = [c * self.spec.unit_A for c in self.plan()]
        check_currents(self.station, "yoko_coupler", "coupler flux", [0.0, *amps, self.spec.end_A], log=self.log)
        return amps

    def run(self):
        sp, s = self.spec, self.loaded[self.spec.section]
        self.map_sequential_cfg_to_experiment()
        points = self.plan()
        self.check()
        state = sp.prepare(s)
        e = self.loaded[sp.experiment_name]
        coupler = self.station.yoko_coupler
        _set_flux(coupler, 0.0)
        for index, current in enumerate(points):
            if sp.record_current:
                e["current"] = current
            amps = current * sp.unit_A
            print("%d: flux Driving at %.3f mA" % (index, amps * 1e3))
            _set_flux(coupler, amps)
            for _ in sp.update(state, s, e, index, current):
                run_exp = build(self.station, sp.experiment_class, sp.experiment_name, e, self.path,
                                self.prefix or sp.experiment_name)
                if sp.relax_delay is not None:
                    run_exp.cfg.device.readout.relax_delay = [sp.relax_delay]   # v2 programs read relax_delay[q]
                run_exp.go(analyze=False, display=False, progress=False, save=True)
                _store_point(self, run_exp, index, len(points), dict(coupler_current_A=amps), self.name)
        _set_flux(coupler, sp.end_A)
        return self.stored


# ------------------------------------------------------------------------------------------------ job entry
CLASS_SWEEPS = {"histogram_jpa_current_sweep": histogram_sweep_class,
                "histogram_jpa_gain_current_sweep": histogram_sweep_class,
                "SingleBeamSplitterRBPostSelection_sweep_depth": MM_DualRailRB}
NAMES = sorted([*CLASS_SWEEPS, *COUPLER_SWEEPS])
CONTROL = ("exp_param_file", "relax_delay", "avoid_yoko", "coupler_current", "skip_ss", "prefix", "title", "sweep")


def _value(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def sequential(ctx, name: str, station: LabdevStation | None = None, **params) -> dict:
    """Run one v1 sequential sweep in a labdev job; see the module docstring.

        bin/labdev submit bf5 mmlab.jobs:sequential --wait name=histogram_jpa_current_sweep \
            jpa_current_start=-5.0 jpa_current_stop=-4.0 jpa_current_step=0.05 reps=1000
        bin/labdev submit bf5 mmlab.jobs:sequential --wait name=dc_flux_sweep \
            sweep='{"curr_start": -0.0005, "curr_stop": 0.0005, "curr_expts": 11, "cavity_name": "manipulate"}'

    name: a v1 sweep: histogram_jpa_current_sweep, histogram_jpa_gain_current_sweep,
          SingleBeamSplitterRBPostSelection_sweep_depth, or a v1 coupler-sweep function (COUPLER_SWEEPS).
    params: merged over the sweep's section of the exp_param_file (as the notebooks set `loaded[sweep]`); `sweep`
          (dict or JSON) is the same, as one argument. Control: exp_param_file, relax_delay (us, the whole sweep),
          avoid_yoko / coupler_current (the coupler before a non-coupler sweep, as the worker), skip_ss (RB),
          prefix (file prefix), title (RB analysis).
    Returns {ok, complete, sweep, runs, n_runs, files}; ok is false until a trust rule exists (as mmlab.jobs.run)."""
    if name not in NAMES:
        raise ValueError(f"unknown sequential sweep {name!r}; known: {', '.join(NAMES)}")
    params = {k: _value(v) for k, v in params.items()}
    sweep = dict(_value(params.pop("sweep", None)) or {})
    control = {k: params.pop(k) for k in CONTROL if k in params}
    sweep.update(params)
    station = station or LabdevStation.from_ctx(ctx)
    if control.get("relax_delay") is not None:
        station.hardware_cfg.device.readout.relax_delay = [float(control["relax_delay"])]

    codes: list = []

    def sink(name, data, result, cfg, title, figure):
        cfg = dict(cfg, v2_wiring=station.hardware_cfg.get("_v2_report"))
        code = ctx.save(name, data, _plain(result), cfg=_plain(cfg), title=title, figure=figure)
        code = getattr(ctx, "last_code", None) or code
        codes.append(code)
        progress = getattr(ctx, "progress", None)
        if callable(progress) and result.get("n_planned"):
            progress(min(len(codes), int(result["n_planned"])), int(result["n_planned"]))
        return code

    kw = dict(exp_param_file=control.get("exp_param_file"), sink=sink, prefix=control.get("prefix"))
    if name in COUPLER_SWEEPS:
        run = CouplerSweepRun(station, name, **kw)
        run.loaded[run.spec.section] = {**(run.loaded.get(run.spec.section) or {}), **sweep}
        run.check()                                   # before anything is written
        run.run()
    else:
        cls = CLASS_SWEEPS[name]
        extra = {"title": control["title"]} if cls is MM_DualRailRB and "title" in control else {}
        run = cls(station, **kw, **extra)
        run.live = getattr(ctx, "live", None)
        run.loaded[name] = {**(run.loaded.get(name) or {}), **sweep}
        run.sweep_experiment_name = name
        saved = deepcopy(run.loaded[run.experiment_name])
        run.map_sequential_cfg_to_experiment()
        run.check()                                   # before anything is written, the coupler included
        run.loaded[run.experiment_name] = saved       # run_sweep maps again, as v1
        coupler = {k: control[k] for k in ("avoid_yoko", "coupler_current") if k in control}
        if not _bool(coupler.get("avoid_yoko", False)):
            target = coupler.get("coupler_current", station.hardware_cfg.hw.yoko_coupler.current)
            if not (isinstance(station.yoko_coupler, _Missing) and station.is_mock):
                check_currents(station, "yoko_coupler", "coupler flux", [float(target)], log=run.log)
        station.set_coupler_for(coupler)
        if cls is MM_DualRailRB:
            run.run_sweep(name, skip_ss=bool(control.get("skip_ss", False)))
        else:
            run.run_sweep(name)
    plt.close("all")
    return dict(ok=False, trust=TRUST, complete=True, sweep=name, runs=codes, n_runs=len(codes),
                files=sorted({str(Path(p)) for p in _files(run)}))


def _bool(v) -> bool:
    return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes", "on")


def _files(run) -> list:
    out = []
    es = getattr(run, "expt_sweep", None)
    if es is not None and os.path.exists(es.fname):
        out.append(es.fname)
    d = getattr(run, "expt_sweep_dir_name", None)
    if d and os.path.isdir(d):
        out += [os.path.join(d, f) for f in os.listdir(d)]
    if isinstance(run, CouplerSweepRun):
        out += [os.path.join(run.path, f) for f in os.listdir(run.path) if f.endswith(".h5")]
    return out


# ------------------------------------------------------------------------------------------------ JPA without pump
def _phase_row(i, q) -> np.ndarray:
    """Unwrapped phase with its straight line removed (cable delay), so a resonance's phase roll stands out."""
    ph = np.unwrap(np.angle(np.asarray(i) + 1j * np.asarray(q)))
    k = np.arange(ph.size)
    return ph - np.polyval(np.polyfit(k, ph, 1), k) if ph.size > 1 else ph


def jpa_flux_spec(ctx, current_start: float, current_stop: float, current_step: float, expt: dict | str,
                  end_current: float = 0.0, pump_dbm: float | None = None, station: LabdevStation | None = None) -> dict:
    """The JPA's resonance without a pump: resonator spectroscopy (the readout tone reflected off the JPA) at each
    JPA flux current. The pump output is switched off first; with pump_dbm it is on at that power (the setup's
    max_power applies) during the map and off again at the end, so gain shows as the amplitude rising at some flux. Currents in mA (np.arange, the stop included if on
    the grid), checked against the setup's limit before anything is written; the flux ends at end_current.
    Live: two images, phase (line removed) and amplitude, a row per current as it is measured.

        bin/labdev submit bf5 mmlab.jobs:... -> mmlab.sequential:jpa_flux_spec current_start=-8 current_stop=8 \
            current_step=0.5 'expt={"start": 600, "step": 2, "expts": 151, "reps": 200, ...}'"""
    expt = json.loads(expt) if isinstance(expt, str) else dict(expt)
    station = station or LabdevStation.from_ctx(ctx)
    cur = np.arange(float(current_start), float(current_stop) + float(current_step) / 2, float(current_step))
    check_currents(station, "yoko_jpa", "JPA flux", [c * 1e-3 for c in list(cur) + [float(end_current)]],
                   extra=(V1_JPA_CURRENT_MA[0] * 1e-3, V1_JPA_CURRENT_MA[1] * 1e-3))
    pump = station.jpa_pump
    if pump_dbm is not None:
        check_powers(station, [float(pump_dbm)])
    if not isinstance(pump, _Missing):
        pump.set_output_state(False)
    cls = jobs.experiment_class("single_qubit.resonator_spectroscopy:ResonatorSpectroscopyExperiment")
    freqs = float(expt["start"]) + float(expt["step"]) * np.arange(int(expt["expts"]))
    live = getattr(ctx, "live", None)
    streams = {}
    if callable(live):
        for what in ("phase", "amplitude"):
            streams[what] = live(f"JPA flux map: {what}", kind="2d", yvals=[float(c) for c in cur],
                                 xlabel="readout frequency (MHz, DAC)", ylabel="JPA current (mA)")
    I = np.full((cur.size, freqs.size), np.nan)
    Q = np.full_like(I, np.nan)
    track = getattr(ctx, "progress", None)
    try:
        if pump_dbm is not None:
            pump.set_power(float(pump_dbm))
            pump.set_output_state(True)
        for k, c in enumerate(cur):
            _set_flux(station.yoko_jpa, c * 1e-3)
            e = jobs.make(station, cls, expt)
            station.set_coupler_for(e.cfg.expt)
            e.acquire(progress=False)
            I[k], Q[k] = np.asarray(e.data["avgi"]).ravel(), np.asarray(e.data["avgq"]).ravel()
            for what, s in streams.items():
                z = _phase_row(I[k], Q[k]) if what == "phase" else np.abs(I[k] + 1j * Q[k])
                try:
                    s.row(k, [float(v) for v in z], x=[float(f) for f in freqs])
                except Exception as ex:              # a preview never stops the measurement
                    print(f"live preview off: {ex}")
                    streams = {}
                    break
            if callable(track):
                track(k + 1, cur.size)
    finally:
        try:
            if pump_dbm is not None:
                pump.set_output_state(False)
        finally:
            _set_flux(station.yoko_jpa, float(end_current) * 1e-3)
    done = int(np.sum(~np.isnan(I[:, 0])))
    phase = np.array([_phase_row(I[k], Q[k]) for k in range(cur.size)])
    ctx.save("JpaFluxSpec", dict(current_mA=cur, freq_MHz=freqs, avgi=I, avgq=Q, phase=phase),
             dict(ok=False, trust=TRUST, n_currents=done, n_planned=int(cur.size), end_current_mA=float(end_current),
                  **({"pump_dBm": float(pump_dbm)} if pump_dbm is not None else {})),
             cfg=dict(expt=_plain(expt)), title=f"JPA flux map, {'pump off' if pump_dbm is None else f'pump {float(pump_dbm):g} dBm'}, {cur[0]:g}..{cur[-1]:g} mA (mmlab)",
             figure=_flux_map_png(cur, freqs, phase))
    return dict(ok=False, trust=TRUST, n_currents=done)


def _flux_map_png(cur, freqs, phase) -> bytes | None:
    try:
        import io
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.pcolormesh(freqs, cur, phase, shading="auto", cmap="RdBu_r")
        ax.set_xlabel("readout frequency (MHz, DAC)")
        ax.set_ylabel("JPA current (mA)")
        ax.set_title("phase, line removed (rad)")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        return buf.getvalue()
    except Exception:
        return None
