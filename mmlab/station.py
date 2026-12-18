"""LabdevStation: what Experiments and runners use of MultimodeStation, on labdev's instruments and values.

Under the labdev engine (`from_ctx`):
  * the QICK box is the setup's `qick_box` instrument (labdev's link to `Qick101` over Pyro); the station refuses a
    board that does not run a tProc v2 image, and it never loads firmware (the image is chosen by the people, see
    docs/labdev/port.md);
  * a setup whose backend is `sim` gets MockQickSocV2 on the BF5 v2 description (labdev's own QICK simulator models
    the RF cards, not programs);
  * the peripherals are the setup's instruments named in `mm_instruments` (default names below), reached through
    labdev's drivers, so the setup's limits and slew rates apply to every write:
        coupler_flux (Yokogawa GS200, current), jpa_flux (Yokogawa GS200, current), jpa_pump (SignalCore SC5511A);
  * the calibration: native keys (mmlab/core/keys.py) when the configuration has them ("":mmlab.schema), given to the
    ports as the v1 cfg by mmlab/legacy.py; else the v1 form under `mm` (mmlab/config.py). The v2 wiring is the
    description's `mm_hw`. `calibration_state` / `calibration_writes` turn what a port changed into labdev values in
    the configuration's own form.

Offline (`offline`): a pinned config set, MockQickSocV2 and mock sources; what tests and dry runs use.
"""
from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path

import yaml

from slab import AttrDict

from . import config, hw as HW, legacy
from .core.device import values_of
from .mock import MockQickSocV2

INSTRUMENTS = {"coupler_flux": "yoko_coupler", "jpa_flux": "yoko_jpa", "jpa_pump": "jpa_pump"}
V2_TPROC = "qick_processor"
DATASETS = (("ds_storage", "mm.storage_swap_csv"), ("ds_floquet", "mm.floquet_swap_csv"))   # the v1 form's CSV values


def changed_leaves(before, after, path="device"):
    """Calibration values that differ between two v1 cfg trees: [(dotted path, new value)]."""
    out = []
    if isinstance(before, dict) and isinstance(after, dict):
        for k in after:
            if str(k).startswith("_"):
                continue
            out += changed_leaves(before.get(k), after[k], f"{path}.{k}")
        return out
    if json.dumps(before, default=str) != json.dumps(after, default=str):
        out.append((path, after))
    return out


def _json_plain(v):
    return json.loads(json.dumps(v, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


class BoardBusy(RuntimeError):
    """Someone else is using the board (Dave 2026-12-11: labdev may use it "any time so long as nobody else is using
    it")."""


def check_board_free(spec: dict | None, timeout: float = 5.0, get=None) -> str:
    """The setup description's `mm_busy_check: {job_server: URL}` (the multimode job server, e.g.
    http://192.168.137.26:8000): refuse while its worker runs a job or jobs wait in its queue (GET /jobs/queue).
    An unreachable server refuses too (it cannot say the board is free), unless `unreachable: allow`.
    No `mm_busy_check` -> no check. Cannot see: someone on the board from a notebook outside the job server.
    -> a one-line description of what was checked."""
    if not spec:
        return "no busy check configured (mm_busy_check)"
    url = str(spec["job_server"]).rstrip("/") + "/jobs/queue"
    if get is None:
        import json as _json
        import urllib.request

        def get(u):
            with urllib.request.urlopen(u, timeout=timeout) as r:
                return _json.loads(r.read().decode())
    try:
        q = get(url)
    except Exception as e:      # noqa: BLE001
        if str(spec.get("unreachable", "refuse")).lower() == "allow":
            return f"multimode job server not reachable ({e}); allowed by mm_busy_check.unreachable"
        raise BoardBusy(f"cannot tell whether the board is free: the multimode job server {url} did not answer ({e})")
    run = q.get("running_job")
    if run:
        raise BoardBusy(f"the multimode worker is running job {run.get('job_id')} ({run.get('experiment_class')}, "
                        f"{run.get('user')}); labdev uses the board only when nobody else is")
    if q.get("total_pending"):
        raise BoardBusy(f"{q['total_pending']} multimode job(s) wait in the queue at {url}; labdev waits for them")
    return f"multimode job server {url}: idle"


class NotV2(RuntimeError):
    """The board runs a tProc v1 image: v2 programs cannot run on it."""


class FluxSource:
    """The v1 slab YokogawaGS200 calls the experiments make (amperes), on a labdev GS200 driver in current mode.
    The ramp rate is the setup's slew setting, not the caller's sweeprate (labdev's driver owns it)."""

    def __init__(self, inst, name: str):
        self.inst, self.name = inst, name

    def set_mode(self, mode: str):
        want = {"current": "current", "curr": "current", "voltage": "voltage", "volt": "voltage"}[str(mode).lower()]
        self.inst.set("function", want)

    def set_output(self, on: bool = True):
        self.inst.set("output", bool(on))

    def output_on(self):
        self.set_output(True)

    def output_off(self):
        self.set_output(False)

    def set_current(self, amps: float, channel: int = 1):
        self.inst.set("level", float(amps))

    def ramp_current(self, amps: float, sweeprate: float | None = None, channel: int = 1):
        self.inst.set("level", float(amps))

    def get_current(self) -> float:
        return float(self.inst.get("level"))

    def __repr__(self):
        return f"<FluxSource {self.name} via labdev>"


class Pump:
    """The v1 slab SignalCore calls (dBm, Hz) on labdev's SC5511A driver. open/close are the driver's business."""

    def __init__(self, inst, name: str):
        self.inst, self.name = inst, name

    def open_device(self):
        pass

    def close_device(self):
        pass

    def set_output_state(self, on: bool):
        self.inst.set("output", bool(on))

    def set_power(self, dbm: float):
        self.inst.set("power", float(dbm))

    def set_frequency(self, hz: float):
        self.inst.set("frequency", float(hz))


class _Missing:
    def __init__(self, role, why):
        self.role, self.why = role, why

    def __getattr__(self, k):
        raise RuntimeError(f"no {self.role} on this setup: {self.why}")


class LabdevStation:
    is_mock = False
    log_measurements = False

    def __init__(self, cfg: AttrDict, soc, soccfg, *, workdir: Path, user: str = "labdev", sources: dict | None = None,
                 mock: bool = False, native: bool = False):
        self.hardware_cfg, self.soccfg, self.user, self.is_mock = cfg, soccfg, user, mock
        self.native = native          # the configuration holds native keys (write back in native keys)
        self.ds_storage = cfg.device.storage._ds_storage
        self.ds_floquet = cfg.device.storage._ds_floquet
        self.multimode_cfg = AttrDict(getattr(cfg, "_multiphoton", None) or {})
        self.im = {cfg.aliases.soc: soc}
        self.workdir = Path(workdir)
        self.experiment_name = "mmlab"
        self.data_path = self.workdir / "data"
        self.plot_path = self.workdir / "plots"
        self.autocalib_path = self.workdir / "autocalib"
        for p in (self.data_path, self.plot_path, self.autocalib_path):
            p.mkdir(parents=True, exist_ok=True)
        self.hardware_config_file = self.workdir / "hardware_config.yml"
        self.hardware_config_file.write_text(yaml.safe_dump(json.loads(json.dumps(self.plain_cfg(), default=str))))
        sources = sources or {}
        self.yoko_coupler = sources.get("coupler_flux") or _Missing("coupler flux source", "not in mm_instruments")
        self.yoko_jpa = sources.get("jpa_flux") or _Missing("JPA flux source", "not in mm_instruments")
        self.jpa_pump = sources.get("jpa_pump") or _Missing("JPA pump", "not in mm_instruments")
        from slab.experiment import Experiment
        Experiment._active_station = self          # slab Experiments take `im` from the active station

    def plain_cfg(self) -> dict:
        """hardware_cfg without the dataset objects (what a data file or a YAML can hold)."""
        c = {k: v for k, v in self.hardware_cfg.items() if not str(k).startswith("_")}
        c = copy.deepcopy({**c, "device": {**c["device"], "storage": {k: v for k, v in c["device"]["storage"].items()
                                                                      if not str(k).startswith("_")}}})
        return c

    # ---- calibration write-back ----------------------------------------------------------------------------------
    def calibration_state(self) -> dict:
        """The calibration as it is now, in the configuration's own form: native {target: {key: value}}, or for the v1
        form the hardware tree (without hw.soc) and the two CSV texts."""
        if self.native:
            return legacy.native(self.hardware_cfg)
        cfg = self.plain_cfg()
        state = {"hardware": _json_plain({k: v for k, v in cfg.items() if not str(k).startswith("_")})}
        for attr, key in DATASETS:
            ds = getattr(self, attr, None)
            state[key] = ds.df.to_csv(index=False) if ds is not None else None
        return state

    def calibration_writes(self, before: dict) -> list[tuple[str, str, object]]:
        """[(target, key, value)] for ctx.set_param: what changed since `before` (a calibration_state). Native: the
        native keys that changed (None for one that went away). v1 form: `mm.hardware.<path>` per changed leaf (the
        wiring hw.soc is the setup's, never a value) and the whole CSV text of a changed dataset."""
        now = self.calibration_state()
        if self.native:
            return legacy.diff(before, now)
        out = []
        for top, after in now["hardware"].items():
            for path, value in changed_leaves(before["hardware"].get(top), after, str(top)):
                if path == "hw.soc" or path.startswith("hw.soc."):
                    continue
                out.append(("", f"mm.hardware.{path}", value))
        for _, key in DATASETS:
            if now[key] is not None and now[key] != before[key]:
                out.append(("", key, now[key]))
        return out

    def set_coupler_for(self, expt: dict, log=print) -> float | None:
        """What the multimode worker does before every job (job_server/worker.py): ramp the coupler Yokogawa to
        `expt.coupler_current` if given, else `hw.yoko_coupler.current` of the configuration (amperes), in current mode
        with the output on; skipped with `avoid_yoko`. The ramp rate and the largest current are the setup's (labdev
        driver: slew and max_abs_level); the worker's own 5 mA sanity check is kept. -> the current set, or None."""
        expt = expt or {}
        if expt.get("avoid_yoko", False):
            log("coupler: avoid_yoko, left as it is")
            return None
        if "coupler_current" in expt:
            amps, src = float(expt["coupler_current"]), "expt.coupler_current"
        else:
            amps, src = float(self.hardware_cfg.hw.yoko_coupler.current), "hw.yoko_coupler.current"
        if not abs(amps) < 5e-3:
            raise ValueError(f"coupler {amps * 1e3:g} mA from {src} sounds really high: the unit is amperes")
        if isinstance(self.yoko_coupler, _Missing) and self.is_mock:
            log(f"coupler: no source on this simulated setup; would set {amps * 1e3:g} mA from {src}")
            return None
        if isinstance(self.yoko_coupler, _Missing):
            raise RuntimeError("this setup has no coupler flux source (mm_instruments.coupler_flux), so the coupler "
                               "cannot be set as the multimode worker does before every job; pass avoid_yoko=true "
                               "to measure at whatever current it has")
        c = self.yoko_coupler
        for call, arg in (("set_mode", "current"), ("set_output", True)):
            if hasattr(c, call):                 # experiments.mock_hardware.MockYokogawa (offline) has no set_mode
                getattr(c, call)(arg)
        c.ramp_current(amps)
        log(f"coupler: {amps * 1e3:g} mA from {src}")
        return amps

    # ---- construction --------------------------------------------------------------------------------------------
    @classmethod
    def offline(cls, config_set: str = "preload_current", respond=None, workdir=None) -> "LabdevStation":
        from qick import QickConfig
        from experiments.mock_hardware import MockYokogawa
        soccfg = QickConfig(HW.load_soccfg(HW.V2_SNAPSHOT))
        cfg = config.pinned(config_set)
        return cls(cfg, MockQickSocV2(soccfg, respond=respond), soccfg,
                   workdir=Path(workdir or tempfile.mkdtemp(prefix="mmlab-")), user="offline", mock=True,
                   sources={"coupler_flux": MockYokogawa("yoko_coupler", "mock"), "jpa_flux": MockYokogawa("yoko_jpa", "mock")})

    @classmethod
    def from_ctx(cls, ctx, workdir=None) -> "LabdevStation":
        from qick import QickConfig
        dev = ctx.device()
        backend = dev.get("backend") or {}
        workdir = Path(workdir or tempfile.mkdtemp(prefix=f"mmlab-{getattr(ctx, 'setup', 'job')}-"))
        native = legacy.is_native(dev)
        cfg = legacy.to_v1(values_of(dev), dev.get("mm_hw")) if native else config.from_values(dev, dev.get("mm_hw"))
        if backend.get("type") == "sim":
            soccfg = QickConfig(HW.load_soccfg(HW.V2_SNAPSHOT))
            soc, mock = MockQickSocV2(soccfg), True
        else:
            boxes = ctx.instruments.role("qick_box")
            if not boxes:
                raise RuntimeError("the setup has no QICK box instrument (role qick_box)")
            soc, soccfg = boxes[0].board().connect()
            mock = False
        tproc = soccfg["tprocs"][0].get("type")
        if tproc != V2_TPROC:
            raise NotV2(f"the board runs a tProc v1 image ({tproc}); v2 programs need the v2 image. This station does "
                        f"not load firmware: the image is switched by the people who share the board (docs/labdev/port.md)")
        if not mock:
            log = getattr(ctx, "log", None)
            msg = check_board_free(dev.get("mm_busy_check"))
            if callable(log):
                log(msg)
        names = {**INSTRUMENTS, **(dev.get("mm_instruments") or {})}
        bench = ctx.instruments.inst
        sources = {}
        for role, name in names.items():
            if name in bench:
                sources[role] = (Pump if role == "jpa_pump" else FluxSource)(bench[name], name)
        return cls(cfg, soc, soccfg, workdir=workdir, user=getattr(ctx, "job", {}).get("submitted_by", "labdev")
                   if isinstance(getattr(ctx, "job", None), dict) else "labdev", sources=sources, mock=mock,
                   native=native)
