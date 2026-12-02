"""Experiment base: typed params, ``prep=``, every read kept as shots, HDF5, proposed updates.

A converted experiment writes three things: a ``Params`` model (the contract: names, types,
defaults, docs), ``body()`` (the sequence between preparation and the final read) and
``analyze()``. The base adds the reset block, the preparation, the final read, the acquisition,
saving and the update proposals. A notebook cell is then::

    out = SidebandLengthRabi(dev, transition="f2-g3", stop_us=1.6).run(soc)
    out.updates            # proposed calibration changes, not applied
    model = model.apply(out.updates)

Shots: every ``dev.readout.measure(lane)`` in the sequence is one read; the runner returns all
of them by lane (``result.meta["lanes"]``), so a reset read, a herald and the data read are
never thrown away (the V1 sweep classes kept only averages).

Host axis: a parameter that a tProc loop cannot sweep (a list of preparations, an arbitrary list
of times) is a ``host_points()`` list; the base runs one program per point and stacks the lanes.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from strumento.core.experiment import Experiment, Runner
from strumento.core.fitters import FitResult
from strumento.core.pulses import Branch, Measure, Repeat, Seq
from strumento.core.result import MeasurementResult

from multimode.device import CalUpdate, model_json


class ResetSpec(BaseModel):
    """What to reset before each shot (``dev.reset.full``)."""

    model_config = ConfigDict(extra="forbid")
    qubit: bool = True
    ef: bool = True
    man: bool = False
    storage: bool | list[int] = False
    herald: bool = Field(False, description="read once after the reset; keep only shots in g")


class Params(BaseModel):
    """Parameters every experiment takes. Subclasses add their own fields."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    reps: int = Field(1000, gt=0, description="shots per point")
    rounds: int = Field(1, gt=0)
    relax_delay_us: float | None = Field(None, ge=0, description="None: calib.readout.relax_delay_us")
    reset: ResetSpec = Field(default_factory=ResetSpec)


@dataclass
class Outcome:
    result: MeasurementResult
    fit: FitResult | None = None
    updates: list[CalUpdate] = field(default_factory=list)
    path: Path | None = None
    figure: Any = None

    def __repr__(self) -> str:
        ok = None if self.fit is None else self.fit.success
        ups = "".join(f"\n  {u}" for u in self.updates) or " none"
        return f"Outcome(fit ok={ok}, saved={self.path})\nproposed updates:{ups}"


# --------------------------------------------------------------------------------------
# Runner: one program, all reads kept
# --------------------------------------------------------------------------------------


def lanes_of(seq: Seq) -> list[str]:
    """The read lanes of ``seq`` in time order (one per ``measure``)."""
    out: list[str] = []
    for op in seq.ops:
        if isinstance(op, Measure):
            out.append(str(op.params.get("lane", "data")))
        elif isinstance(op, Repeat):
            inner = lanes_of(op.body)
            out += [f"{lane}#{i}" for i in range(op.count) for lane in inner]
        elif isinstance(op, Branch) and (lanes_of(op.then) or (op.else_ and lanes_of(op.else_))):
            raise ValueError("a measure inside a branch arm makes the read count per shot vary")
    return out


class ShotRunner(Runner):
    """Strumento's ``Runner``, plus the per-shot data of every read, by lane.

    ``result.meta["lanes"][name]`` is a float array ``(reps, *loops, 2)`` of (I, Q) per shot, in
    per-sample ADC units (the accumulator divided by the window length, as the threshold is).
    ``result.shots`` is the ``data`` lane.
    """

    def run(self, device, seq, sweeps, soc, *, axes=(), experiment=None, reps=100,
            final_delay=None, environment=None, record=None, **acquire_kw):
        from strumento.core.program import StrumentoProgram

        prog = StrumentoProgram(device, seq=seq, sweeps=sweeps, axes=axes, reps=reps,
                                final_delay=final_delay, soc=soc)
        lanes = lanes_of(seq)
        (ro,) = prog.ro_chs.values()
        if ro["trigs"] != len(lanes):
            raise RuntimeError(f"program has {ro['trigs']} reads per shot, sequence names {lanes}")
        if hasattr(soc, "arm_shots"):
            soc.arm_shots(experiment=experiment, program=prog, lanes=lanes)
        result = prog.acquire(soc, **acquire_kw)
        raw = np.asarray(prog.get_raw()[0], dtype=float) / float(ro["length"])
        # raw: (reps, *loops, reads, 2) -> lane -> (reps, *loops, 2)
        result.meta["lanes"] = {name: raw[..., i, :] for i, name in enumerate(lanes)}
        result.meta["loop_dims"] = list(prog.loop_dims)
        result.meta["program"] = prog
        result.shots = result.meta["lanes"].get("data")
        return result


# --------------------------------------------------------------------------------------
# The base class
# --------------------------------------------------------------------------------------


def _git_rev(path: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class MMExperiment(Experiment):
    """Base for multimode experiments on Strumento."""

    Params: ClassVar[type[Params]] = Params
    needs_shots: ClassVar[bool] = True

    def __init__(self, device, params: Params | None = None, *, prep: Seq | None = None,
                 runner: Runner | None = None, **overrides: Any) -> None:
        super().__init__(device, runner=runner if runner is not None else ShotRunner())
        base = params.model_dump() if params is not None else {}
        self.params = self.Params.model_validate({**base, **overrides})
        self.prep = prep if prep is not None else Seq()

    @property
    def p(self):
        return self.params

    # -- what a subclass writes ---------------------------------------------------------------

    def body(self, point: Any = None) -> Seq:
        """The experiment between the preparation and the final read."""
        raise NotImplementedError

    def loops(self) -> tuple:
        """The tProc loop axes (``Loop``) that ``body`` binds its sweeps to."""
        return ()

    def host_points(self) -> list | None:
        """Points of a host-side axis (one program each), or None."""
        return None

    def analyze(self, result: MeasurementResult) -> FitResult:
        raise NotImplementedError

    def proposed_updates(self, fit: FitResult) -> list[CalUpdate]:
        return []

    def plot(self, out: Outcome):
        """A matplotlib figure of ``out``, or None."""

    # -- shot helpers -------------------------------------------------------------------------

    def herald_mask(self, result: MeasurementResult):
        """Shots whose herald read found the qubit in g, or None without a herald."""
        lanes = result.meta["lanes"]
        if "herald" not in lanes:
            return None
        i, thr = lanes["herald"][..., 0], self.device.calib.readout.threshold
        return (i < thr) if self.device.readout.excited_high else (i >= thr)

    def p_e(self, result: MeasurementResult, lane: str = "data") -> np.ndarray:
        """P(e) of ``lane`` per point, heralded if the reset spec asks for it."""
        from multimode.analysis import p_excited

        return p_excited(result.meta["lanes"][lane], self.device.calib.readout.threshold,
                         excited_high=self.device.readout.excited_high,
                         mask=self.herald_mask(result))

    # -- the sequence -------------------------------------------------------------------------

    def sequence(self, point: Any = None) -> tuple[Seq, tuple]:
        r = self.p.reset
        seq = self.device.reset.full(qubit=r.qubit, ef=r.ef, man=r.man, storage=r.storage,
                                     herald=r.herald)
        seq += self.prep
        seq += self.body(point)
        seq += self.device.readout.measure("data")
        return seq, ()

    def axes(self) -> tuple:
        return self.loops()

    # -- acquisition --------------------------------------------------------------------------

    def _run_one(self, soc, point=None) -> MeasurementResult:
        seq, sweeps = self.sequence(point)
        return self.runner.run(self.device, seq, sweeps, soc, axes=self.axes(), experiment=self,
                               reps=self.p.reps, final_delay=self.p.relax_delay_us,
                               rounds=self.p.rounds, progress=False)

    def acquire(self, soc, **_) -> MeasurementResult:
        points = self.host_points()
        if points is None:
            return self._run_one(soc)
        self._host_point = None
        parts = []
        for pt in points:
            self._host_point = pt
            parts.append(self._run_one(soc, pt))
        lanes = {name: np.stack([r.meta["lanes"][name] for r in parts], axis=1)
                 for name in parts[0].meta["lanes"]}  # (reps, host, *loops, 2)
        out = MeasurementResult(
            xpts=parts[0].xpts,
            avgi=np.stack([np.asarray(r.avgi) for r in parts]),
            avgq=np.stack([np.asarray(r.avgq) for r in parts]),
            shots=lanes.get("data"),
            meta={"lanes": lanes, "host_points": points, "programs": [r.meta["program"] for r in parts]},
        )
        return out

    def run(self, soc, *, analyze: bool = True, save: bool | str | Path = True,
            plot: bool = False) -> Outcome:
        """Acquire, analyze, propose updates, save (and plot). The device model is not changed."""
        result = self.acquire(soc)
        fit = self.analyze(result) if analyze else None
        updates = self.proposed_updates(fit) if fit is not None and fit.success else []
        out = Outcome(result=result, fit=fit, updates=updates)
        if save:
            out.path = self.save(out, None if save is True else Path(save))
        if plot and fit is not None:
            out.figure = self.plot(out)
        return out

    # -- persistence --------------------------------------------------------------------------

    def save(self, out: Outcome, path: Path | None = None) -> Path:
        """HDF5 with every lane, the params, the device model, the program and the versions."""
        import h5py
        import qick
        import strumento

        if path is None:
            root = Path(os.environ.get("MM_DATA_ROOT", r"C:\experiments")) / "v2_spike"
            stamp = _dt.datetime.now().strftime("%y%m%d")
            path = root / stamp / f"{_dt.datetime.now():%H%M%S}_{type(self).__name__}.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        r = out.result
        with h5py.File(path, "w") as f:
            for name, arr in r.meta.get("lanes", {}).items():
                f.create_dataset(f"lanes/{name}", data=np.asarray(arr, dtype=np.float32))
            if r.xpts is not None:
                f.create_dataset("xpts", data=np.asarray(r.xpts, dtype=float))
            if "host_points" in r.meta:
                f.attrs["host_points"] = json.dumps(r.meta["host_points"], default=str)
            f.attrs["experiment"] = f"{type(self).__module__}.{type(self).__name__}"
            f.attrs["params"] = self.p.model_dump_json()
            f.attrs["prep"] = json.dumps(self.prep.meta.get("label") or repr(self.prep))
            f.attrs["device_model"] = model_json(self.device.model)
            f.attrs["versions"] = json.dumps({
                "strumento": f"{strumento.__version__} {_git_rev(Path(strumento.__file__).parents[1])}",
                "qick": qick.__version__,
                "multimode_expts": _git_rev(Path(__file__).parents[1]),
                "v1_config": self.device.model.source.get("v1_versions"),
            })
            progs = r.meta.get("programs") or [r.meta.get("program")]
            f.attrs["programs"] = json.dumps([_program_dump(p) for p in progs if p is not None])
            if out.fit is not None:
                f.attrs["fit"] = json.dumps({"params": out.fit.params, "derived": out.fit.derived,
                                             "success": out.fit.success}, default=float)
            f.attrs["proposed_updates"] = json.dumps([u.__dict__ for u in out.updates], default=str)
        return path


def _program_dump(prog) -> dict:
    from strumento.core.program import compiled_payload

    try:
        return compiled_payload(prog)
    except Exception as exc:  # noqa: BLE001  a dump must never cost the data
        return {"error": repr(exc)}
