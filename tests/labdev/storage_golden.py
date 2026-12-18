"""Compile golden of the storage timelines (mmlab/storage.py) on the pinned config set: the compiled pulse list at the first and
the last point of each sweep, plus the compiler's report (as tests/labdev/sequencer_golden.py does for the qubit). A
"no change" pin (docs/testing.md); the equivalence and sim tests are the evidence. Regenerate in the engine's env and
read the diff before committing it:

    PYTHONPATH=".;../qubit-measurement" ~/.venvs/labdev-mm/Scripts/python.exe -m tests.labdev.storage_golden
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from mmlab import config, legacy
from mmlab import storage as E
from mmlab.core.device import Device
from mmlab.core.mock import snapshot_soccfg
from mmlab.core.pulse import Sweep
from tests.labdev.sequencer_golden import record

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "storage_golden.json"


def cases(dev):
    sw, fl = dev["M1-S4"].swap, dev["M1-S4"].floquet
    return {
        "storage_spectroscopy_S4": E.storage_spectroscopy(dev, 4, Sweep(sw.freq - 16, sw.freq + 16, 401)),
        "storage_length_rabi_S4": E.storage_length_rabi(dev, 4, Sweep(0.02, 2.97, 60)),
        "storage_chevron_S4": E.storage_chevron(dev, 4, Sweep(sw.freq - 0.6, sw.freq + 0.6, 11), Sweep(0.02, 4.92, 50)),
        "storage_error_amplification_S4_freq": E.storage_error_amplification(
            dev, 4, Sweep(sw.freq - 0.15, sw.freq + 0.15, 75), n_max=4),
        "storage_error_amplification_S4_gain": E.storage_error_amplification(
            dev, 4, Sweep(0.85 * sw.gain, 1.15 * sw.gain, 75), parameter="gain", n_max=2, n_step=1),
        "floquet_error_amplification_S4_freq": E.floquet_error_amplification(
            dev, 4, Sweep(fl.freq - 0.05, fl.freq + 0.05, 50), n_max=1, n_start=1),
        "stark_amplification_S4_from_S6": E.stark_amplification(dev, 4, 6, Sweep(-3, 3, 51), n_pulses=(0, 8)),
        "storage_t1_S6": E.storage_t1(dev, 6, Sweep(0.0, 2000.0, 41)),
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
