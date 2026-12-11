"""labdev job entry points for the ported experiments.

    bin/labdev submit bf5 mmlab.jobs:run --wait experiment=single_qubit.amplitude_rabi:AmplitudeRabiExperiment \
        expt='{"start": 0, "step": 200, "expts": 51, "reps": 200, ...}'

`run` does what CharacterizationRunner.run_local does (cfg = calibration + datasets + expt; relax_delay override;
acquire; analyze), on a LabdevStation, and stores one labdev run: the Experiment's arrays, its scalar results, the
expt config and the figure of its own display(). `postprocess="module:function"` runs a runner-style postprocessor
`f(station, expt)`; every calibration value it changes in station.hardware_cfg.device is stored as a labdev value
(`mm.hardware.device.<path>`), so the configuration records which run set it.

Trust: `ok` is false until a port defines what makes its result trustworthy (`trusted(expt) -> bool` on the
Experiment class); labdev result lines then show the job as not trusted rather than claiming success.
"""
from __future__ import annotations

import importlib
import io
import json
from copy import deepcopy

import numpy as np

from slab import AttrDict

from .station import LabdevStation

PKG = "mmlab.experiments"


def experiment_class(spec: str):
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod if mod.startswith("mmlab.") else f"{PKG}.{mod}"), cls)


def _callable(spec: str):
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def make(station: LabdevStation, cls, expt: dict) -> object:
    """The Experiment with its cfg, as the runner builds it."""
    e = cls(soccfg=station.soccfg, path=str(station.data_path), prefix=cls.__name__,
            config_file=str(station.hardware_config_file))
    e.im = station.im
    e.cfg = AttrDict(deepcopy(station.plain_cfg()))
    e.cfg.device.storage._ds_storage = station.ds_storage
    e.cfg.device.storage._ds_floquet = station.ds_floquet
    e.cfg._multiphoton = station.hardware_cfg.get("_multiphoton")
    e.cfg.expt = AttrDict(expt)
    if "relax_delay" in e.cfg.expt:
        e.cfg.device.readout.relax_delay = [e.cfg.expt.relax_delay]
    return e


def split_data(data: dict) -> tuple[dict, dict]:
    """-> (arrays, scalars) of an Experiment's data dict: numeric arrays are stored, numbers become results."""
    arrays, scalars = {}, {}
    for k, v in (data or {}).items():
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            scalars[k] = float(v)
            continue
        try:
            a = np.asarray(v)
        except Exception:      # noqa: BLE001
            continue
        if a.dtype.kind in "biufc" and a.size:
            arrays[k] = a.real if a.dtype.kind != "c" else a
    return arrays, scalars


def figure_png(expt, fit: bool = True) -> bytes | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.close("all")
    try:
        import inspect
        expt.display(**({"fit": fit} if "fit" in inspect.signature(expt.display).parameters else {}))
    except Exception as err:   # noqa: BLE001  (a display that fails must not lose the data)
        print(f"display failed: {err!r}")
        return None
    if not plt.get_fignums():
        return None
    buf = io.BytesIO()
    plt.gcf().savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close("all")
    return buf.getvalue()


def changed_leaves(before, after, path="device"):
    """Calibration values a postprocessor changed: [(dotted path, new value)]."""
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


def run(ctx, experiment: str, expt: dict | str | None = None, analyze: bool = True, postprocess: str = "",
        progress: bool = False):
    cls = experiment_class(experiment)
    expt = json.loads(expt) if isinstance(expt, str) else dict(expt or {})
    station = LabdevStation.from_ctx(ctx)
    e = make(station, cls, expt)
    station.set_coupler_for(e.cfg.expt)
    e.acquire(progress=progress)
    if analyze:
        e.analyze()
    before = deepcopy(station.plain_cfg()["device"])
    if postprocess:
        _callable(postprocess)(station, e)
    updates = changed_leaves(before, station.plain_cfg()["device"])
    for key, value in updates:
        ctx.set_param(f"mm.hardware.{key}", value, target="")
    arrays, scalars = split_data(e.data)
    trusted = getattr(cls, "trusted", None)
    result = dict(scalars, ok=bool(trusted(e)) if callable(trusted) else False,
                  trust="experiment rule" if callable(trusted) else "no trust rule for this experiment yet",
                  updated=[k for k, _ in updates])
    name = cls.__name__.removesuffix("Experiment")
    ctx.save(name, arrays, result, cfg=dict(expt=e.cfg.expt, v2_wiring=station.hardware_cfg.get("_v2_report")),
             title=f"{name} (mmlab, tProc v2)", figure=figure_png(e, fit=analyze))
    return result


def autocal(ctx, **params):
    """The autocal ladder as one job, one labdev run per step: mmlab.autocal.autocal (its docstring says how to submit)."""
    from .autocal import autocal as _autocal
    return _autocal(ctx, **params)


def sequential(ctx, name: str, **params):
    """A v1 sequential sweep (JPA current / gain, coupler current, RB depth) as one job: mmlab.sequential.sequential
    (its docstring says how to submit, and which labdev runs it stores)."""
    from .sequential import sequential as _sequential
    return _sequential(ctx, name, **params)
