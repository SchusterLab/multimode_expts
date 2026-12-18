"""Compile golden of the qubit timelines (mmlab/qubit.py): for each experiment on the pinned config set, the compiled
pulse list (mmlab.core.compile.schedule: line, time, frequency, gain, length, phase, branch) at the first and the last
point of its sweep, plus the compiler's report (lines, loops, reads, envelopes). A change in the compiler or in a
timeline shows as a diff of tests/data/sequencer_golden.json.

This is a "no change" pin (docs/testing.md), not evidence of correctness: the equivalence tests and the sim tests are.
Regenerate in the engine's env and read the diff before committing it:

    PYTHONPATH=".;../qubit-measurement" ~/.venvs/labdev-mm/Scripts/python.exe -m tests.labdev.sequencer_golden
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from mmlab import config, legacy
from mmlab import qubit as Q
from mmlab.core.compile import compile as tl_compile
from mmlab.core.compile import roles_of, schedule
from mmlab.core.device import Device
from mmlab.core.mock import snapshot_soccfg
from mmlab.core.pulse import Sweep

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "sequencer_golden.json"


def cases(q):
    fge, fef, fro = q.ge.freq, q.ef.freq, q.readout.freq
    return {
        "resonator_spectroscopy": Q.resonator_spectroscopy(q, Sweep(fro - 0.75, fro + 0.75, 151)),
        "qubit_spectroscopy_ge": Q.qubit_spectroscopy(q, Sweep(fge - 5, fge + 5, 101), gain=0.003, length=1.0),
        "qubit_spectroscopy_ef": Q.qubit_spectroscopy(q, Sweep(fef - 5, fef + 5, 101), 0.003, 1.0, "ef"),
        "amplitude_rabi_ge": Q.amplitude_rabi(q, Sweep(0, 0.5, 101)),
        "amplitude_rabi_ef": Q.amplitude_rabi(q, Sweep(0, 0.5, 101), "ef"),
        "length_rabi_ge": Q.length_rabi(q, Sweep(0.01, 0.2, 20)),
        "length_rabi_const": Q.length_rabi(q, Sweep(0.02, 1.0, 50), gain=0.05, pulse_type="const"),
        "ramsey_ge": Q.ramsey(q, Sweep(0.01, 10.01, 101), 1.0),
        "ramsey_ef": Q.ramsey(q, Sweep(0.01, 10.01, 101), 1.0, "ef"),
        "ramsey_ge_active_reset": Q.ramsey(q, Sweep(0.01, 10.01, 101), 0.1, active_reset_first=True),
        "t1_ge": Q.t1(q, Sweep(0, 1000, 101)),
        "t1_ef": Q.t1(q, Sweep(0, 300, 61), "ef"),
        "echo_cp": Q.echo(q, Sweep(0, 100, 51), detuning=0.2),
        "echo_cpmg_2": Q.echo(q, Sweep(0, 100, 51), detuning=0.0, num_pi=2, cpmg=True),
        "single_shot": Q.single_shot(q),
        "single_shot_active_reset": Q.single_shot(q, active_reset_first=True),
        "error_amplification_ge_pi_gain": Q.error_amplification(q, Sweep(0.9 * q.ge.pi().gain, 1.1 * q.ge.pi().gain, 21),
                                                                n_max=2),
        "error_amplification_ge_hpi_freq": Q.error_amplification(q, Sweep(fge - 0.5, fge + 0.5, 21), kind="hpi",
                                                                 parameter="frequency", n_max=2),
    }


def _round(x):
    if isinstance(x, float):
        return round(x, 6)
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    return x


def record(scan, cal, soccfg) -> dict:
    tl = scan.timeline if scan.outer is None else scan.outer.build(scan.outer.values[-1])
    prog, rep = tl_compile(tl, soccfg, cal.wiring, reps=1)
    roles = roles_of(cal.wiring)
    out = dict(report={k: rep[k] for k in ("lines", "loops", "reads", "pulses", "envelopes", "feedback")})
    pts = {"first": {a: 0 for a, _ in rep["loops"]}, "last": {a: n - 1 for a, n in rep["loops"]}}
    for k, idx in pts.items():
        out[k] = [{kk: v for kk, v in r.items() if kk not in ("name", "ch")} for r in schedule(prog, idx, roles)]
    return _round(json.loads(json.dumps(out, default=str)))


def build() -> dict:
    cfg = config.pinned()
    mm_hw = {"dacs": dict(cfg.hw.soc.dacs), "adcs": {"readout": dict(cfg.hw.soc.adcs.readout)}}
    cal = SimpleNamespace(q=Device.from_values(legacy.native(cfg), mm_hw).q, wiring=mm_hw)
    soccfg = snapshot_soccfg()
    return {name: record(scan, cal, soccfg) for name, scan in cases(cal.q).items()}


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(build(), indent=1, sort_keys=True) + "\n")
    print(f"wrote {GOLDEN}")
