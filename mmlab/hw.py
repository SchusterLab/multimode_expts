"""The v1 -> v2 hardware translation: channels, gains and the readout trigger offset.

Channels. A v1 config names generators and readouts by their index in the v1 firmware (`hw.soc.dacs.qubit.ch: [2]`).
Indices are not stable across bitstreams, the physical ports are: v1 gen 2 is DAC tile 2 block 2 ("22"). So a role is
carried over by its port: v1 index -> DAC/ADC name in the v1 description -> index of the generator/readout on that
port in the v2 description. A role whose port the v2 bitstream does not have is left unmapped (ch None) and any use of
it fails with the reason. On the BF5 v2 image (qick_216_rfbv2.bit, built with 0.2.418): gens 0-5 keep their indices
(DACs 20-23, 30, 31); storage_in (v1 gen 6, a mux4 on DAC 00) has no port; both v1 readouts (PFB channels on ADC 20)
land on the one dynamic readout of ADC 20.

Gains. Calibrations and sweeps stay in v1 DAC units (integers up to maxv = 32766) so v1 and v2 share one calibration
store during the move. The register a generator gets is the same in both: v1 writes the integer, v2 writes
float_gain * maxv for arb, const and flat_top alike (both halve the flat_top plateau internally; qick 0.2.450 asm_v2
`_set_gain`). So `gain_v2 = gain_dac / maxv` is exact at the register. Whether the DAC output is physically the same
on the new bitstream is one same-day comparison on the device (BACKLOG in docs/labdev/port.md).

Trigger offset. v1 `device.readout.trig_offset` is in v1 tProc cycles (430.08 MHz on the v1 image; 450 -> 1.046 us).
v2 times are in us. `device.readout.trig_offset_us` wins when present.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
V1_SNAPSHOT = REPO / "configs" / "soccfg_snapshot.json"
V2_SNAPSHOT = REPO / "configs" / "soccfg_snapshot_v2.json"
V1_TPROC_MHZ = 430.08          # f_time of the v1 image's axis_tproc64x32_x8 (configs/soccfg_snapshot.json)
DAC_ROLES = ("qubit", "readout", "manipulate_in", "storage_in", "flux_low", "flux_high", "sideband")
ADC_ROLES = ("readout", "cavity_out")


class Unmapped(RuntimeError):
    """A role whose port the v2 bitstream does not have."""


def load_soccfg(path: Path | str) -> dict:
    return json.loads(Path(path).read_text())


def _first(v):
    return v[0] if isinstance(v, (list, tuple)) else v


def port_of_gen(soccfg: dict, ch: int) -> str:
    return str(soccfg["gens"][ch]["dac"])


def port_of_ro(soccfg: dict, ch: int) -> str:
    return str(soccfg["readouts"][ch]["adc"])


def gen_on_port(soccfg: dict, dac: str) -> int | None:
    hits = [i for i, g in enumerate(soccfg["gens"]) if str(g["dac"]) == dac]
    return hits[0] if hits else None


def ro_on_port(soccfg: dict, adc: str) -> int | None:
    hits = [i for i, r in enumerate(soccfg["readouts"]) if str(r["adc"]) == adc]
    return hits[0] if hits else None


def translate(hw_soc: dict, v1: dict, v2: dict) -> tuple[dict, dict]:
    """-> (v2 hw.soc, report). Same shape as the v1 `hw.soc` (lists per role), indices moved to the v2 image.
    The report says, per role, v1 index, port and v2 index (None when the port is missing)."""
    out = copy.deepcopy(hw_soc)
    report = {}
    for role, d in (hw_soc.get("dacs") or {}).items():
        chs = d["ch"] if isinstance(d["ch"], list) else [d["ch"]]
        new = []
        for c in chs:
            port = port_of_gen(v1, int(c))
            g = gen_on_port(v2, port)
            new.append(g)
            report[f"dac.{role}"] = dict(v1=int(c), port=f"DAC {port}", v2=g, v1_type=v1["gens"][int(c)]["type"],
                                       v2_type=None if g is None else v2["gens"][g]["type"])
        out["dacs"][role]["ch"] = new
        out["dacs"][role]["type"] = ["full" if c is not None else None for c in new]
    for role, d in (hw_soc.get("adcs") or {}).items():
        chs = d["ch"] if isinstance(d["ch"], list) else [d["ch"]]
        new = []
        for c in chs:
            port = port_of_ro(v1, int(c))
            r = ro_on_port(v2, port)
            new.append(r)
            report[f"adc.{role}"] = dict(v1=int(c), port=f"ADC {port}", v2=r, v1_type=v1["readouts"][int(c)].get("ro_type"),
                                       v2_type=None if r is None else v2["readouts"][r].get("ro_type"))
        out["adcs"][role]["ch"] = new
    return out, report


def gain(gain_dac, maxv: int = 32766) -> float:
    """v1 DAC units -> v2 fraction of full scale (exact at the register, see the module docstring)."""
    g = float(gain_dac) / maxv
    if not -1.0 <= g <= 1.0:
        raise ValueError(f"gain {gain_dac} DAC units is past full scale ({maxv})")
    return g


def trig_offset_us(readout: dict, q: int = 0) -> float:
    if "trig_offset_us" in readout:
        return float(_first(readout["trig_offset_us"]) if q == 0 else readout["trig_offset_us"][q])
    v = readout["trig_offset"]
    return float(v[q] if isinstance(v, list) else v) / V1_TPROC_MHZ
