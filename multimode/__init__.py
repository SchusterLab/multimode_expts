"""Multimode experiments on tProc V2, built on Strumento (branch ``v2``, prototype).

Layers, from the bottom:

- :mod:`multimode.device`: the typed device model (one YAML + two CSVs today), its loader from
  the V1 files, and calibration updates with provenance.
- :mod:`multimode.pack`: turns a device model into a Strumento ``Device`` (wiring + elements).
- :mod:`multimode.gates`: the gate vocabulary (``dev.qubit.pi()``, ``dev.ladder.fock(2)``,
  ``dev.swap("M1-S4")``, ``dev.reset.full()``, ``dev.readout.measure()``).
- :mod:`multimode.experiment`: the experiment base (typed params, ``prep=``, shots kept, HDF5,
  proposed calibration updates).
- :mod:`multimode.experiments`: converted experiments.

Import this package only in the ``v2`` pixi environment (``pixi run -e v2 ...``).
"""

from multimode.device import CalUpdate, DeviceModel, load_v1, load_v1_version
from multimode.experiment import MMExperiment, Outcome, Params, ResetSpec
from multimode.pack import build_device

__all__ = [
    "CalUpdate",
    "DeviceModel",
    "MMExperiment",
    "Outcome",
    "Params",
    "ResetSpec",
    "build_device",
    "load_v1",
    "load_v1_version",
]
