"""The storage additions to the compiler (phase 3): a hardware repeat compiles to a tProc loop whose schedule is the
unrolled train pulse by pulse (phases affine on the loop, frame coupling included), the program does not grow with
the depth, and a preload_flattop pulse is one arb waveform of 6 sigma + plateau. Runs in the labdev env
(`uv run tools/test_labdev.py tests/labdev/test_storage_core.py`)."""
from __future__ import annotations

import pytest

from mmlab.core.compile import compile as tl_compile
from mmlab.core.compile import roles_of, schedule
from mmlab.core.device import Device
from mmlab.core.mock import snapshot_soccfg
from mmlab.core.sim import StorageModel
from mmlab.core.timeline import Timeline, delay, play, repeat

SOCCFG = snapshot_soccfg()
WIRING = {"dacs": {"qubit": {"ch": [2], "nyquist": [1]}, "readout": {"ch": [5], "nyquist": [1]},
                   "manipulate_in": {"ch": [3], "nyquist": [2]}, "sideband": {"ch": [0], "nyquist": [1]},
                   "flux_low": {"ch": [1], "nyquist": [1]}, "flux_high": {"ch": [1], "nyquist": [1]}},
          "adcs": {"readout": {"ch": [0]}}}


@pytest.fixture(scope="module")
def dev():
    return Device.from_values(StorageModel().ideal_storage_values(), WIRING, strict=True)


def _train(dev, n, hw):
    a, b = dev["M1-S4"].floquet, dev["M1-S5"].floquet
    body = [play(a.pulse(), a.frame), delay(0.0225), play(b.pulse(), b.frame), delay(0.0225)]
    return Timeline(delay(0.2), repeat(n, *body, hw=hw), delay(1.0), **dev.floquet_frames([4, 5]))


def _rows(prog):
    return [(r["kind"], r.get("line"), round(r["t"], 6), r.get("freq"), r.get("gain"), r.get("length"),
             round((r.get("phase") or 0.0) % 360, 6)) for r in schedule(prog, roles=roles_of(WIRING))]


def test_hardware_repeat_plays_the_unrolled_train(dev):
    un, _ = tl_compile(_train(dev, 12, False), SOCCFG, WIRING)
    hw, rep = tl_compile(_train(dev, 12, True), SOCCFG, WIRING)
    assert rep["hw_repeats"] == {"rep0": 12} and rep["loops"] == []
    a, b = _rows(un), _rows(hw)
    assert len(a) == len(b) == 24
    assert [x[:6] for x in a] == [x[:6] for x in b]
    assert [x[6] for x in a] == pytest.approx([x[6] for x in b], abs=1e-4)      # qick's phase register step
    assert len({x[6] for x in b}) > 2                                          # the ledger moves the phases
    # the program does not grow with the depth
    deep, _ = tl_compile(_train(dev, 400, True), SOCCFG, WIRING)
    assert len(deep.macro_list) == len(hw.macro_list)


def test_preload_flattop_is_one_arb_waveform(dev):
    p = dev["M1-S4"].floquet.pulse()
    prog, _ = tl_compile(Timeline(play(p)), SOCCFG, WIRING)
    (row,) = schedule(prog, roles=roles_of(WIRING))
    f = SOCCFG["gens"][1]["f_fabric"]
    assert row["style"] == "arb" and row["line"] == "flux_low"
    s_cyc, f_cyc = prog.us2cycles(p.envelope.sigma, gen_ch=1), prog.us2cycles(p.length, gen_ch=1)   # as v1 / the port
    assert s_cyc >= 1 and row["length"] == pytest.approx((6 * s_cyc + f_cyc) / f, abs=1e-9)
    with pytest.raises(ValueError, match="cannot be swept"):
        from mmlab.core.pulse import Sweep
        tl_compile(Timeline(play(p.with_(length=Sweep(0.05, 0.1, 3)))), SOCCFG, WIRING)


def test_floquet_trains_are_hardware_loops(dev):
    """The Floquet error amplification and the Stark amplification play their trains as tProc loops: 2 x 8 x 4
    pulses compile to the same program size as 2 x 1 x 4."""
    from mmlab import storage as S
    from mmlab.core.pulse import Sweep
    fl = dev["M1-S4"].floquet
    x = Sweep(0.9 * fl.gain, 1.1 * fl.gain, 11)
    scan = S.floquet_error_amplification(dev, 4, x, parameter="gain", n_max=8, n_start=1, reset=False, relax=1.0)
    p1, r1 = tl_compile(scan.outer.build(1), SOCCFG, WIRING)
    p8, r8 = tl_compile(scan.outer.build(8), SOCCFG, WIRING)
    assert r1["hw_repeats"] == {"rep0": 8} and r8["hw_repeats"] == {"rep0": 64}
    assert len(p8.macro_list) == len(p1.macro_list)
    st = S.stark_amplification(dev, 4, 5, Sweep(-3, 3, 7), n_pulses=(6,), reset=False, relax=1.0)
    _, rs = tl_compile(st.outer.build(6), SOCCFG, WIRING)
    assert rs["hw_repeats"] == {"rep0": 2, "rep1": 6, "rep2": 2}
