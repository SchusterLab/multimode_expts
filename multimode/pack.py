"""Device model -> Strumento ``Device``: wiring, elements, and the ``dev.<name>`` gate namespaces.

This is a Strumento "pack" in the sense of ``strumento.core.device``: it owns the calibration
schema (:class:`multimode.device.Calibration`) and the element composition. It reuses Strumento
core (wiring, IR, compiler, program, mock) and none of the ``cqed`` pack: our ladder, swap and
reset gates do not map onto the cqed elements (see docs/v2/strumento-spike-report.md).
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from strumento.core.device import Device
from strumento.core.wiring import Generator, Line, LineRef, ReadoutWiring, Wiring

from multimode import gates
from multimode.device import Calibration, DeviceModel

#: Strumento reads ``pack.CALIBRATION`` for a device composed from a config.
CALIBRATION = Calibration

#: The committed V2 firmware snapshot (``soc.dump_cfg()`` of the board on tProc V2).
SOCCFG_V2 = Path(__file__).resolve().parent.parent / "configs" / "soccfg_snapshot_v2.json"


@dataclass
class _Element:
    name: str
    refs: tuple[LineRef, ...] = ()
    ops_cls: ClassVar[type | None] = None

    def lines(self) -> list[LineRef]:
        return list(self.refs)


def _element(ops: type) -> type:
    return type(f"{ops.__name__}Element", (_Element,), {"ops_cls": ops})


QUBIT, SIDEBAND, MANIPULATE, STORAGE, COUPLER = (
    LineRef("qubit", "drive"),
    LineRef("sideband", "main"),
    LineRef("manipulate", "main"),
    LineRef("storage", "main"),
    LineRef("coupler", "flux"),
)
PROBE = LineRef("readout", "probe")


def wiring(model: DeviceModel) -> Wiring:
    ln = model.lines

    def line(name: str, role: str, spec) -> Line:
        return Line(name=name, generators=[Generator(role=role, dac_ch=spec.dac, nyquist=spec.nyquist)])

    return Wiring(
        lines={
            "qubit": line("qubit", "drive", ln.qubit),
            "sideband": line("sideband", "main", ln.sideband),
            "manipulate": line("manipulate", "main", ln.manipulate),
            "storage": line("storage", "main", ln.storage),
            "coupler": line("coupler", "flux", ln.coupler),
            "readout": line("readout", "probe", ln.readout),
        },
        readout=ReadoutWiring(dac_ch=ln.readout.dac, adc_chs=[ln.readout_adc],
                              trig_offset=model.calib.readout.trig_offset_us),
    )


def compose_elements(model: DeviceModel) -> dict[str, _Element]:
    out: dict[str, _Element] = {
        "qubit": _element(gates.QubitOps)("qubit", (QUBIT,)),
        "ladder": _element(gates.LadderOps)("ladder", (QUBIT, SIDEBAND)),
        "swap": _element(gates.SwapOps)("swap", (COUPLER,)),
        "reset": _element(gates.ResetOps)("reset"),
        "readout": _element(gates.ReadoutOps)("readout"),
    }
    for name in model.calib.modes:
        out[name] = _element(gates.ModeOps)(name, (MANIPULATE,))
    return out


def build_device(model: DeviceModel, soccfg: dict | str | Path | None = None) -> Device:
    """A Strumento ``Device`` for ``model``; ``dev.model`` is the model it was built from.

    ``soccfg``: the board's ``dump_cfg()`` dict, a path to its JSON, or None for the committed
    V2 snapshot. Programs compile against it, so it must match the loaded firmware.
    """
    if soccfg is None:
        soccfg = SOCCFG_V2
    if not isinstance(soccfg, dict):
        soccfg = json.loads(Path(soccfg).read_text(encoding="utf-8"))
    dev = Device(
        wiring=wiring(model),
        calib=model.calib,
        soccfg_snapshot=soccfg,
        elements=compose_elements(model),
        pack=sys.modules[__name__],
    )
    dev.model = model
    return dev
