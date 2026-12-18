"""Compile golden of the M1 timelines (mmlab/m1.py) on the pinned config set: the compiled pulse list at the first and
the last point of each sweep, plus the compiler's report (as tests/labdev/sequencer_golden.py does for the qubit). A
"no change" pin (docs/testing.md); the equivalence and sim tests are the evidence. Regenerate in the engine's env and
read the diff before committing it:

    PYTHONPATH=".;../qubit-measurement" ~/.venvs/labdev-mm/Scripts/python.exe -m tests.labdev.m1_golden
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from mmlab import config, legacy
from mmlab import m1 as E
from mmlab.core.device import Device
from mmlab.core.mock import snapshot_soccfg
from mmlab.core.pulse import Sweep
from tests.labdev.sequencer_golden import record

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "m1_golden.json"


def cases(dev):
    m = dev.M1
    sb0, sb1 = m.sideband(0), m.sideband(1)
    return {
        "rung_ramsey_g0-e0": E.rung_ramsey(dev, "g0-e0", Sweep(0.01, 3.71, 75)),
        "rung_ramsey_e1-f1": E.rung_ramsey(dev, "e1-f1", Sweep(0.01, 3.71, 75)),
        "rung_amplitude_rabi_g1-e1": E.rung_amplitude_rabi(dev, "g1-e1", Sweep(0.0, 0.5, 51)),
        "error_amplification_e1-f1_gain": E.error_amplification(dev, "e1-f1", Sweep(0.15, 0.19, 21), n_max=2),
        "error_amplification_g0-e0_hpi": E.error_amplification(dev, "g0-e0", Sweep(0.15, 0.21, 21), kind="hpi",
                                                               n_max=2),
        "error_amplification_f1-g2_freq": E.error_amplification(dev, "f1-g2", Sweep(sb1.freq - 0.2, sb1.freq + 0.2, 21),
                                                                parameter="frequency", n_max=4, n_step=3),
        "sideband_spectroscopy_f1-g2": E.sideband_spectroscopy(dev, 1, Sweep(1985, 2005, 201)),
        "sideband_length_rabi_f0-g1": E.sideband_length_rabi(dev, 0, Sweep(0.0075, 1.0, 50)),
        "sideband_chevron_f0-g1": E.sideband_chevron(dev, 0, Sweep(sb0.freq - 5, sb0.freq, 11), Sweep(0.0075, 1.0, 25)),
        "n1_map_f0-g1": E.n1_map(dev, 0, Sweep(sb0.freq - 0.6, sb0.freq + 0.6, 49), Sweep(0.45, 0.62, 5)),
        "parity_delay": E.parity_delay(dev, Sweep(0.01, 4.0, 200)),
        "parity_frequency": E.parity_frequency(dev, Sweep(m.freq - 30, m.freq + 30, 101)),
        "cavity_ramsey": E.cavity_ramsey(dev, Sweep(0.01, 1.0, 100)),
        "cavity_kerr": E.cavity_kerr(dev, Sweep(0.01, 1.0, 50), Sweep(0.2, 1.0, 5)),
        "parity_gain": E.parity_gain(dev, Sweep(0.0, 1.15, 41)),
        "parity_gain_no_reset": E.parity_gain(dev, Sweep(0.0, 1.15, 41), both_signs=False, reset=False),
        "m1_t1": E.m1_t1(dev, Sweep(0.0, 2000.0, 51)),
    }


def build() -> dict:
    cfg = config.pinned()
    mm_hw = {"dacs": dict(cfg.hw.soc.dacs), "adcs": {"readout": dict(cfg.hw.soc.adcs.readout)}}
    dev = Device.from_values(legacy.native(cfg), mm_hw)
    cal = SimpleNamespace(wiring=mm_hw)
    soccfg = snapshot_soccfg()
    return {name: record(scan, cal, soccfg) for name, scan in cases(dev).items()}


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(build(), indent=1, sort_keys=True) + "\n")
    print(f"wrote {GOLDEN}")
