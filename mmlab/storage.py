"""The storage experiments as timelines (phase 3 of docs/labdev/rebuild.md): the M1-S<k> swaps, the Floquet pulses and
the Floquet phase matrix. Each is a function of the typed device (`dev`, mmlab/core/device.py) that returns a
`mmlab.core.run.Scan`. They replace the ports that autocal's storage and floquet phases run (docs/labdev/sequencer.md,
"Storage").

    labdev submit bf5 mmlab.storage:run name=storage_chevron stor=4 freq=878.2:879.4:11 length=0.02:4.92:50 ...
    labdev submit bf5 mmlab.storage:run name=floquet_error_amplification stor=4 parameter=frequency x=878.35:878.45:50

Swaps (dev["M1-S4"].swap: a flat_top on a flux line; |1> in M1 by dev.prep_fock, or ge/ef/f0-g1 table pulses):
  storage_spectroscopy (the weak line: seeds the chevron window), storage_chevron (frequency x length, one program),
  storage_length_rabi, storage_error_amplification (frequency or gain), storage_t1.
Floquet (dev["M1-S4"].floquet.pulse(): a pi / pi_frac swap; the phase matrix as frame coupling):
  floquet_error_amplification (frequency or gain), stark_amplification (one entry of the phase matrix).

Sequences are the ports' step by step (tests/labdev/test_storage_equivalence.py), with v1's table spacing (10 ns before
and after a table pulse). Where a timeline differs from its port, the function's docstring says so (DEVIATION) and the
equivalence test checks the difference exactly. Common deviations: as mmlab/qubit.py and mmlab/m1.py (no zero-gain
phase-reset pulses, swept values snap and x is the played value), and
  * sweeps that the port ran as one program per point are hardware sweeps: the chevron's frequency and length, the
    length Rabi, the spectroscopy frequency, the Stark amplification's phase (one program per pulse count);
  * the f0-g1 pulse of the 'man' gate uses its ladder sigma (M1:ladder.f0-g1.pi.sigma; v1's 'man' gate used
    "":manipulate.ramp_sigma; 0.005 us in both on every stored set);
  * Floquet pulses go on the flux line of the swap rule (below 1800 MHz flux_low; v1's error-amplification gate used
    1000 MHz): both roles are generator 1 on bf5, so the programs are the same.

Estimators are fitting/'s (docs/labdev/fitting-contract.md), wrapped for a Scan at the end of this module.
"""
from __future__ import annotations

import numpy as np

from mmlab.core.device import Swap, flux_line
from mmlab.core.pulse import CONST, Pulse, Sweep
from mmlab.core.run import Coord, Data, Outer, Scan
from mmlab.core.timeline import Timeline, branch, delay, measure, play, repeat
from mmlab.qubit import (
    EA_GAP,
    _readout_tail,
    _relax,
    _with_curve,
    fit_qubit_line,
    parse_sweep,
)

MODE = "M1"
TABLE_GAP = 0.01            # v1 custom_pulse: 10 ns before and after a table pulse
EA_SETTLE = 0.2             # error amplification: wait before the preparation (v1 sync_all(0.2 us))
SB_TAIL = 0.05              # v1 sync_all(0.05 us) before the readout (sideband general, flux spectroscopy)
FLOQUET_GAP = 2 / 430.08    # scramble_sync_cycles = 2 v1 tProc cycles between Floquet pulses (the 0.15 mA calibration)
DUMP_GAP = 0.2              # v1 man_stor_swap: sync_all(0.2 us) after a storage dump swap
DUMP_ROW = "M1-D2"          # v1 man_reset: the M1 dump (reset_dump_mode 2)


def _sweep(s, name):
    return Sweep(s.start, s.stop, s.n, name)


def _table(*pulses) -> list:
    """A v1 gate table: each pulse with TABLE_GAP before and after it."""
    out = []
    for p in pulses:
        out += [delay(TABLE_GAP), play(p), delay(TABLE_GAP)]
    return out


def _m1_photon(dev, mode=MODE) -> tuple[list, list]:
    """(pre, post) of the storage experiments: |1> in M1 as v1's 'qubit ge, qubit ef, man' gates (the error
    amplification and qsim preparations), and back: the f0-g1 and e-f pi pulses (the qubit ends in e when the photon
    is in M1)."""
    m = dev.mode(mode)
    sb, ef = m.sideband(0).pi(), dev.q.ef.pi()
    return _table(dev.q.ge.pi(), ef, sb), _table(sb, ef)


def _ladder_photon(dev, mode=MODE) -> tuple[list, list]:
    """(pre, post) as autocal's stor_spec_pre / stor_rabi_pre: |1> in M1 by the photon ladder (prep_photon: g0-e0,
    e0-f0, f0-g1 multiphoton pulses), then f0-g1 and e0-f0 back."""
    m = dev.mode(mode)
    return [dev.prep_fock(mode, 1)], _table(m.sideband(0).pi(), m.rung("ef", 0).pi())


# ---- composites -------------------------------------------------------------------------------------------------------
def man_dump(dev, chi_dressed: bool = True, mode: str = MODE, row: str = DUMP_ROW) -> Timeline:
    """v1 man_reset: 0.1 us, then the M1 -> dump flat_top pulses on flux_high (M1-D2: swap.freq, swap.gain, swap.pi;
    ramps of "":storage.ramp_sigma), back to back, at the offsets -(chi_ge + chi_ef), -chi_ge, 0 from the dump
    frequency (the qubit may still be in f or e; chi_dressed=False: the bare line only), then 2 us."""
    m = dev.mode(mode)
    base = Swap(row, dev.values.get(row, {}), dev.values.get("", {})).pi(line="flux_high")
    offs = [-(m.chi_ge + m.chi_ef), -m.chi_ge, 0.0] if chi_dressed else [0.0]
    ops = [delay(0.1)]
    for k, off in enumerate(offs):
        ops.append(play(base.with_(freq=base.freq + off, name=f"{row}.dump{k}")))
    ops.append(delay(2.0))
    return Timeline(*ops, name="man_dump")


def active_reset_full(dev, man: bool = True, storages=(), ef: bool = True, herald: bool = False,
                      mode: str = MODE) -> Timeline:
    """v1 MM_base.active_reset as the storage and Floquet ports call it (get_active_reset_params): 50 ns, [the M1
    dump], read and pi_ge if excited, 2 us; [pi_ef, 50 ns, read and pi_ge, 2 us]; [for each storage: its swap pi (a
    table pulse) and 0.2 us, then the bare M1 dump]; [herald read, 2 us]. Reads reset_ge, reset_ef, herald."""
    q = dev.q
    ar = q.active_reset
    ro = ar.readout.with_(threshold=ar.threshold)
    fb = dict(settle=ar.settle, margin=ar.margin)
    ops: list = [delay(0.05)]
    if man:
        ops.append(man_dump(dev, mode=mode))
    ops += [branch(ro, play(ar.pi_ge), name="reset_ge", **fb), delay(ar.wait)]
    if ef:
        ops += [play(ar.pi_ef), delay(0.05), branch(ro, play(ar.pi_ge), name="reset_ef", **fb), delay(ar.wait)]
    for s in storages:
        ops += [*_table(dev.pair(s).swap.pi()), delay(DUMP_GAP), man_dump(dev, chi_dressed=False, mode=mode)]
    if herald:
        ops += [measure(ro, "herald"), delay(ar.wait)]
    return Timeline(*ops, name="active_reset_full")


# ---- swaps ------------------------------------------------------------------------------------------------------------
def storage_spectroscopy(dev, stor, freq: Sweep, gain: float = 1000 / 32766, length: float = 5.0, mode: str = MODE,
                         reps: int = 250, relax: float = 500.0) -> Scan:
    """The weak M1-S<k> line (port rf_flux_spectroscopy_f0g1 with autocal's stor_spec_pre): |1> in M1 by the ladder, a
    const flux pulse with its frequency swept (one hardware loop; the port ran one program per point), the photon back
    to the qubit (f0-g1, e0-f0), 50 ns, readout. The qubit reads e where the photon stayed in M1; the swap empties M1
    (a dip). DEVIATIONS: one program; the flux pulse is `length` long (the port's default flux_v1_length_clock played
    it 7.7 % longer, v1 tProc cycles on a v2 generator); no 25 ns sync before the readout, as the port.
    Estimator: fitting.spectroscopy.fit_lorentzian on the principal-axis signal; `freq` is the weak line (it places
    the chevron window, autocal's _spec_eval)."""
    f = _sweep(freq, "freq")
    pre, post = _ladder_photon(dev, mode)
    p = dev.pair(stor)
    probe = Pulse(flux_line(f), f, float(gain), float(length), CONST, name=f"probe_{p.target}")
    q = dev.q
    tl = Timeline(pre, play(probe), post, delay(SB_TAIL), measure(q.readout), delay(_relax(q, relax)),
                  name="storage_spectroscopy")
    return Scan(f"storage_spectroscopy_{p.target}", tl, [Coord("freq", "MHz", f.values(), param="freq")],
                fit_qubit_line, reps=reps,
                meta=dict(stor=p.target, freq=[f.start, f.stop, f.n], gain=gain, length=length, mode=mode,
                          relax=_relax(q, relax)))


def _swap_test(dev, stor, length, freq, gain, mode, relax):
    """The sideband-general sequence (port sideband_general with stor_rabi_pre): |1> in M1 by the ladder, the swap (a
    table pulse), the photon back (f0-g1, e0-f0), 50 ns, 25 ns, readout."""
    sw = dev.pair(stor).swap
    over: dict = dict(length=length)
    if freq is not None:
        over["freq"] = freq
    if gain is not None:
        over["gain"] = gain
    pre, post = _ladder_photon(dev, mode)
    return Timeline(pre, _table(sw.pi(**over)), post, delay(SB_TAIL), _readout_tail(dev.q, relax=relax),
                    name="storage_swap")


def storage_length_rabi(dev, stor, length: Sweep, freq: float | None = None, gain: float | None = None,
                        mode: str = MODE, reps: int = 300, relax: float = 2500.0) -> Scan:
    """Swap length Rabi (port sideband_general, autocal's storage.<row>.len_rabi): the plateau is a hardware sweep (one
    program; the port ran one per length). The qubit reads e while the photon is in M1: the first minimum is the swap
    pi. Estimator: fitting.rabi.fit_length_rabi; `pi_length` is M1-S<k>:swap.pi (hpi = pi / 2)."""
    L = _sweep(length, "length")
    tl = _swap_test(dev, stor, L, freq, gain, mode, relax)
    p = dev.pair(stor)
    return Scan(f"storage_length_rabi_{p.target}", tl, [Coord("length", "us", L.values(), param="length")],
                fit_swap_rabi, reps=reps,
                meta=dict(stor=p.target, length=[L.start, L.stop, L.n], freq=freq, gain=gain, mode=mode,
                          relax=_relax(dev.q, relax)))


def storage_chevron(dev, stor, freq: Sweep, length: Sweep, gain: float | None = None, mode: str = MODE,
                    reps: int = 200, relax: float = 2500.0) -> Scan:
    """The swap length Rabi over a frequency window at the stored (working) gain: frequency (outer) x plateau (inner),
    both hardware sweeps in one program (the port ran one length-Rabi job per frequency, autocal's SweepRunner).
    Estimator: the rows' rates against the frequency (fitting.chevron, AUTOCAL_STORAGE checks: the resonance row
    starts at the photon-in-M1 level, f0 inside the window): `freq` = f0, `pi_length` = pi / Omega."""
    f, L = _sweep(freq, "freq"), _sweep(length, "length")
    tl = _swap_test(dev, stor, L, f, gain, mode, relax)
    p = dev.pair(stor)
    return Scan(f"storage_chevron_{p.target}", tl,
                [Coord("freq", "MHz", f.values(), param="freq"), Coord("length", "us", L.values(), param="length")],
                fit_storage_chevron, reps=reps,
                meta=dict(stor=p.target, freq=[f.start, f.stop, f.n], length=[L.start, L.stop, L.n], gain=gain,
                          mode=mode, relax=_relax(dev.q, relax)))


def _ea_scan(dev, name, base: Pulse, frame: str, x: Sweep, parameter, ns, pi_frac, phase, gap, pre, post, reset,
             reps, relax, meta, final="e", hw=False, check="swap", fine=False):
    """The error-amplification rows. hw: the trains are hardware loops (Floquet: up to 2 x 8 x 40 pulses)."""
    sw = _sweep(x, "x")

    def group(p, ph, k):
        return repeat(k, play(p.with_(phase=ph)), delay(gap), hw=hw)

    def build(n):
        if n == 0:                            # no pulse: the x loop still runs (a zero wait on its axis), as the port
            pulses: list = [delay(Sweep(0.0, 0.0, sw.n, "x"))]
        elif parameter == "gain":
            pulses = [group(base.with_(gain=sw), base.phase, 2 * n * pi_frac)]
        elif parameter == "frequency":
            # v1: the first group at register phase 0, then groups at phase + 180, phase, phase + 180, ...
            p, a, b = base.with_(freq=sw), (phase + 180) % 360, phase % 360
            pulses = [group(p, 0.0, pi_frac)]
            rest = 2 * n - 1
            if hw and pi_frac == 1:
                pulses.append(repeat(rest // 2, play(p.with_(phase=a)), delay(gap), play(p.with_(phase=b)), delay(gap),
                                     hw=True))
                pulses += [group(p, a, 1)] if rest % 2 else []
            else:
                pulses += [group(p, a if k % 2 == 0 else b, pi_frac) for k in range(rest)]
        else:
            raise ValueError("parameter must be 'gain' or 'frequency'")
        return Timeline(reset, delay(EA_SETTLE), pre, pulses, post, _readout_tail(dev.q, relax=relax),
                        name="error_amplification")

    q = dev.q
    fit = (_fit_swap_ea(q.readout.Ig, q.readout.Ie, parameter, fine, final) if check == "swap"
           else _fit_floquet_ea(q.readout.Ig, q.readout.Ie, final))
    return Scan(name, None, [Coord("x", "fraction" if parameter == "gain" else "MHz", sw.values(), param=parameter[:4])],
                fit, reps=reps, outer=Outer("n", tuple(ns), build),
                meta=dict(meta, x=[x.start, x.stop, x.n], parameter=parameter, n=list(ns), phase=phase, final=final,
                          relax=_relax(q, relax)))


def _ns(n_start, n_max, n_step):
    return tuple(int(n) for n in np.arange(n_start, n_max + n_step, n_step))


def storage_error_amplification(dev, stor, x: Sweep, parameter: str = "frequency", kind: str = "pi", n_max: int = 12,
                                n_start: int = 0, n_step: int = 2, phase: float = 0.0, fine: bool = False,
                                mode: str = MODE, reps: int = 50, relax: float = 2500.0) -> Scan:
    """Error amplification of the M1-S<k> swap (port error_amplification, pulse type ['storage', row, kind, 0];
    autocal's storage.<row>.ea_*: n 0..12 in steps of 2 for a frequency scan, 0..6 in steps of 1 (coarse gain) or
    0..12 in steps of 2 (fine gain)): 0.2 us, ge pi, e-f pi, f0-g1 (|1> in M1, table pulses), N repetitions (gain:
    2 N pi_frac pulses; frequency: 2 N groups at phases 0, phase+180, phase, ...), EA_GAP after each pulse, f0-g1 and
    e-f back, 25 ns, readout. One timeline per N. Estimator: the product of the rows scaled to e (the photon back in
    M1 after an even number of full swaps), fitting.storage.fit_swap_ea and check_swap_ea (SWAP_EA_AUTOCAL; `fine`:
    the fine-scan rule, the product fit and the mirror centre must agree); `best` is the frequency (MHz) or gain
    (fraction): the value check_swap_ea gives (the mirror centre on a coarse frequency scan whose product fit is off)."""
    p = dev.pair(stor)
    sw = p.swap
    base = sw.pi() if kind == "pi" else sw.hpi()
    pre, post = _m1_photon(dev, mode)
    return _ea_scan(dev, f"storage_error_amplification_{p.target}_{parameter}", base, "", x, parameter,
                    _ns(n_start, n_max, n_step), 1 if kind == "pi" else 2, phase, EA_GAP, pre, post, [], reps, relax,
                    dict(stor=p.target, kind=kind, mode=mode, fine=fine), fine=fine)


def floquet_error_amplification(dev, stor, x: Sweep, parameter: str = "frequency", n_max: int | None = None,
                                n_start: int = 0, n_step: int = 1, phase: float = 0.0, gap: float = FLOQUET_GAP,
                                reset: bool = True, mode: str = MODE, reps: int = 100, relax: float = 200.0) -> Scan:
    """Error amplification of the Floquet pulse (port error_amplification, pulse type ['floquet', row, 'pi/N', 0],
    autocal's floquet.<row>.ea_*: n 0..7 (frequency) or 0..8 (gain)): [active reset with the M1 dump and this
    storage's dump], 0.2 us, ge pi, e-f pi, f0-g1, 2 N pi_frac Floquet pulses (frequency: 2 N groups of pi_frac at phases
    0, phase+180, ...), `gap` after each (scramble_sync_cycles: 2 v1 cycles), f0-g1 and e-f back, 25 ns, readout.
    Estimator: the product scaled to e, fitting.error_amplification.fit_error_amplification and
    fitting.storage.check_floquet_ea (FLOQUET_EA_AUTOCAL, the 11-07 rule): `best`."""
    p = dev.pair(stor)
    fl = p.floquet
    n_max = (7 if parameter == "frequency" else 8) if n_max is None else n_max
    pre, post = _m1_photon(dev, mode)
    rst = [active_reset_full(dev, man=True, storages=[stor], mode=mode)] if reset else []
    return _ea_scan(dev, f"floquet_error_amplification_{p.target}_{parameter}", fl.pulse(), fl.frame, x, parameter,
                    _ns(n_start, n_max, n_step), fl.pi_frac, phase, gap, pre, post, rst, reps, relax,
                    dict(stor=p.target, mode=mode, gap=gap, reset=reset), hw=True, check="floquet")


def stark_amplification(dev, stor_a, stor_b, advance: Sweep, n_pulses=(0, 8, 16, 24, 32, 40), gap: float = FLOQUET_GAP,
                        reset: bool = True, limits: str | None = None, mode: str = MODE, reps: int = 100,
                        relax: float = 100.0) -> Scan:
    """One entry of the Floquet phase matrix, M1-S<A>:floquet.phase_from.M1-S<B> (port SidebandStarkAmplification,
    autocal's floquet.phase_*): [active reset with the M1 dump and the dumps of A and B], ge pi, e-f pi, f0-g1 (|1> in
    M1), pi_frac(A) / 2 Floquet pulses of A in frame A (half a swap), n pairs of B pulses at 0 and 180 deg in frame B,
    pi_frac(A) / 2 pulses of A, f0-g1, 25 ns, readout; `gap` after each Floquet pulse. The three trains are hardware
    loops (repeat(..., hw=True)). The candidate entry is the frame
    coupling B -> A, swept (`advance`): each B pulse adds it to frame A, so the second half of A plays at
    2 n advance (the port's phase), and the photon ends in S<A> (qubit in g) when it equals the matrix entry.
    DEVIATION: the phase is a hardware sweep (one program per pulse count; the port ran one per point).
    Estimator: per pulse count the success g, the product over the counts, its periodic Gaussian peak
    (fitting.error_amplification) and fitting.storage.check_stark_phase with STARK_AUTOCAL[limits] (limits: "coarse"
    or "fine"; default by the scan: coarse when it spans more than 10 deg): `phase_from` (deg)."""
    pa, pb = dev.pair(stor_a), dev.pair(stor_b)
    a, b = pa.floquet, pb.floquet
    adv = _sweep(advance, "advance")
    m = dev.mode(mode)
    q = dev.q
    rst = [active_reset_full(dev, man=True, storages=[stor_a, stor_b], mode=mode)] if reset else []
    pre, _ = _m1_photon(dev, mode)
    post = _table(m.sideband(0).pi())
    half = a.pi_frac // 2

    def build(n):
        return Timeline(rst, pre, repeat(half, play(a.pulse(), a.frame), delay(gap), hw=True),
                        repeat(int(n), play(b.pulse(), b.frame), delay(gap), play(b.pulse(phase=180.0), b.frame),
                               delay(gap), hw=True),
                        repeat(half, play(a.pulse(), a.frame), delay(gap), hw=True), post, _readout_tail(q, relax=relax),
                        frames={a.frame: 0.0, b.frame: 0.0}, couplings={b.frame: {a.frame: adv}},
                        name="stark_amplification")

    return Scan(f"stark_amplification_{pa.target}_from_{pb.target}", None, [Coord("advance", "deg", adv.values())],
                _fit_stark(q.readout.Ig, q.readout.Ie, limits or ("coarse" if abs(adv.stop - adv.start) > 10 else "fine")),
                reps=reps, outer=Outer("n", tuple(int(n) for n in n_pulses), build),
                meta=dict(a=pa.target, b=pb.target, advance=[adv.start, adv.stop, adv.n], n=list(n_pulses), gap=gap,
                          reset=reset, mode=mode, relax=_relax(q, relax)))


def storage_t1(dev, stor, wait: Sweep, mode: str = MODE, reps: int = 200, relax: float = 2500.0) -> Scan:
    """T1 of a storage mode: |1> in the storage (dev.prep_storage), wait (swept), the swap back, f0-g1 and e-f back,
    25 ns, readout: the qubit reads e while the photon is still there. Estimator: fitting.decay.fit_t1 (`T1`)."""
    from mmlab.qubit import fit_decay
    p = dev.pair(stor)
    w = _sweep(wait, "wait")
    _, post = _m1_photon(dev, mode)
    tl = Timeline(dev.prep_storage(stor, "1", mode), delay(w), _table(p.swap.pi()), post,
                  _readout_tail(dev.q, relax=relax), name="storage_t1")
    return Scan(f"storage_t1_{p.target}", tl, [Coord("wait", "us")], fit_decay, reps=reps,
                meta=dict(stor=p.target, wait=[w.start, w.stop, w.n], mode=mode, relax=_relax(dev.q, relax)))


# ---- estimators (fitting/), wrapped for a Scan -------------------------------------------------------------------------
def _principal(z) -> np.ndarray:
    from mmlab.m1 import _principal as pr
    return pr(z)


def _oriented(d: Data) -> np.ndarray:
    """The principal-axis signal, signed so that it follows I (the readout puts e at higher I: the photon-in-M1
    level is high)."""
    z = _principal(d.z["m"])
    zm = np.asarray(d.z["m"])
    c = np.corrcoef(np.ravel(z), np.ravel(zm.real))[0, 1] if np.ptp(zm.real) > 0 else 1.0
    return -z if c < 0 else z


def fit_storage_chevron(d: Data) -> dict:
    """fitting.chevron.fit_chevron with STORAGE_FIT (rows from half a period) and check_chevron (AUTOCAL_STORAGE: the
    resonance row starts at the photon-in-M1 level, rows on both sides of f0) on the oriented principal-axis signal:
    `freq` = f0, `pi_length` = pi / Omega (M1-S<k>:swap.pi)."""
    from fitting.chevron import AUTOCAL_STORAGE, STORAGE_FIT, check_chevron
    from fitting.chevron import fit_chevron as fit
    from fitting.contract import judge
    r = dict(fit(d.x["freq"], d.x["length"], _oriented(d), **STORAGE_FIT))
    if r.get("ok"):
        r = judge(r, check_chevron(r, **AUTOCAL_STORAGE))
    r["freq"], r["freq_err"] = r.get("f0"), r.get("f0_err")
    return {k: v for k, v in r.items() if k != "_rows"}


def fit_swap_rabi(d: Data) -> dict:
    """fitting.rabi.fit_length_rabi and check_rabi (SWAP_AUTOCAL: starts at the photon-in-M1 level, at least 6 points
    per period) on the oriented principal-axis signal: `pi_length` is M1-S<k>:swap.pi."""
    from fitting.contract import judge
    from fitting.rabi import SWAP_AUTOCAL, check_rabi, fit_length_rabi
    x = d.x["length"]
    r = dict(fit_length_rabi(x, _oriented(d)))
    if r.get("ok"):
        r = judge(r, check_rabi(r, **SWAP_AUTOCAL))
    return _with_curve(r, x)


def _product(d: Data, ig: float, ie: float, final: str):
    from fitting.error_amplification import ea_product
    return ea_product(np.asarray(d.z["m"]).real, (ig, ie), final)


def _fit_swap_ea(ig: float, ie: float, param: str, fine: bool, final: str = "e"):
    def fit(d: Data) -> dict:
        """The rows scaled to `final`, their product, fitting.storage.fit_swap_ea (product peak, mirror centre, sharp
        peak) and check_swap_ea (SWAP_EA_AUTOCAL): `best` is the checked value; `recentre` says to move the window."""
        from fitting.storage import SWAP_EA_AUTOCAL, check_swap_ea, fit_swap_ea
        x = np.asarray(d.x["x"], float)
        try:
            prod = _product(d, ig, ie, final)
        except Exception as ex:       # noqa: BLE001
            return dict(ok=False, reason=f"product failed: {ex}")
        r = dict(fit_swap_ea(x, prod, rows=np.asarray(d.z["m"]).real))
        if r.get("ok"):
            v = check_swap_ea(r, param="frequency" if param.startswith("freq") else "gain", fine=fine,
                              baseline=not param.startswith("freq") and not fine, step=float(x[1] - x[0]),
                              **SWAP_EA_AUTOCAL)
            if v["reason"]:
                r.update(ok=False, reason=v["reason"])
            r.update(best=v["value"], how=v["how"], recentre=v["recentre"])
        else:
            r["best"] = np.nan
        r["best_err"] = r.get("center_err")
        r = {k: v for k, v in r.items() if k not in ("_x", "_y")}
        r["_arrays"] = dict(product=prod)
        return _with_curve(r, x)
    return fit


def _fit_floquet_ea(ig: float, ie: float, final: str = "e"):
    def fit(d: Data) -> dict:
        """The rows scaled to `final`, their product, the Gaussian peak (fitting.error_amplification) and
        fitting.storage.check_floquet_ea (FLOQUET_EA_AUTOCAL): `best`."""
        from fitting.error_amplification import fit_error_amplification
        from fitting.storage import FLOQUET_EA_AUTOCAL, check_floquet_ea
        x = np.asarray(d.x["x"], float)
        try:
            prod = _product(d, ig, ie, final)
        except Exception as ex:       # noqa: BLE001
            return dict(ok=False, reason=f"product failed: {ex}")
        r = dict(fit_error_amplification(x, prod))
        v = check_floquet_ea(r, x, prod, **FLOQUET_EA_AUTOCAL)
        if v["reason"]:
            r.update(ok=False, reason=v["reason"])
        r.update(best=v["value"] if not v["reason"] else r.get("center", np.nan), best_err=r.get("center_err"),
                 recentre=v["recentre"])
        r = {k: v for k, v in r.items() if k not in ("_x", "_y")}
        r["_arrays"] = dict(product=prod)
        return _with_curve(r, x)
    return fit


def _fit_stark(ig: float, ie: float, limits: str = "fine"):
    def fit(d: Data) -> dict:
        """The rows (one per B pulse count) scaled to g (the photon ends in the storage), their product, the periodic
        Gaussian peak (fitting.error_amplification.fit_error_amplification(periodic=True), as the port's Experiment)
        and fitting.storage.check_stark_phase (STARK_AUTOCAL[limits]): `phase_from` = the peak (deg)."""
        from fitting.contract import judge
        from fitting.error_amplification import fit_error_amplification
        from fitting.storage import STARK_AUTOCAL, check_stark_phase
        x = np.asarray(d.x["advance"], float)
        try:
            prod = _product(d, ig, ie, "g")
        except Exception as ex:       # noqa: BLE001
            return dict(ok=False, reason=f"product failed: {ex}")
        r = dict(fit_error_amplification(x, prod, periodic=True))
        if r.get("ok"):
            r = judge(r, check_stark_phase(r, x, **STARK_AUTOCAL[limits]))
        r = {k: v for k, v in r.items() if k not in ("_x", "_y")}
        r["phase_from"], r["phase_from_err"] = r.get("center"), r.get("center_err")
        r["limits"] = limits
        r["_arrays"] = dict(product=prod)
        return _with_curve(r, x)
    return fit


# ---- the job entry ----------------------------------------------------------------------------------------------------
EXPERIMENTS = dict(storage_spectroscopy=storage_spectroscopy, storage_length_rabi=storage_length_rabi,
                   storage_chevron=storage_chevron, storage_error_amplification=storage_error_amplification,
                   floquet_error_amplification=floquet_error_amplification, stark_amplification=stark_amplification,
                   storage_t1=storage_t1)
INTS = ("reps", "n_max", "n_start", "n_step", "stor", "stor_a", "stor_b")
BOOLS = ("reset", "fine")
STRS = ("kind", "parameter", "mode", "limits")


def build(dev, name: str, **params) -> Scan:
    """The experiment `name` with job parameters (sweeps as 'start:stop:n'; n_pulses as '0,8,16'; counts to int,
    flags to bool, other numbers to float)."""
    if name not in EXPERIMENTS:
        raise KeyError(f"no storage experiment {name!r}; there are {sorted(EXPERIMENTS)}")
    kw: dict = {}
    for k, v in params.items():
        if k in STRS:
            kw[k] = str(v)
        elif k == "n_pulses":
            kw[k] = tuple(int(x) for x in (v.split(",") if isinstance(v, str) else v))
        elif isinstance(v, str) and ":" in v:
            kw[k] = parse_sweep(v)
        elif k in INTS:
            kw[k] = int(v)
        elif k in BOOLS:
            kw[k] = v.lower() in ("1", "true", "yes") if isinstance(v, str) else bool(v)
        elif isinstance(v, str):
            kw[k] = float(v)
        else:
            kw[k] = v
    return EXPERIMENTS[name](dev, **kw)


def run(ctx, name: str, coupler_A: float | str | None = None, avoid_yoko: bool | str = False, sim=None,
        device_overrides: str | dict | None = None, **params):
    """A labdev job: one storage experiment, one run (as mmlab.m1:run). Needs a native configuration.
    device_overrides: {target: {key: value}} (JSON text on the command line) laid over the configuration for this job
    only (nothing is written)."""
    import json

    from mmlab.core.device import Device, values_of
    from mmlab.core.run import run as run_scan
    from mmlab.qubit import _plain_params, set_coupler
    d = ctx.device()
    values = values_of(d)
    over = json.loads(device_overrides) if isinstance(device_overrides, str) else (device_overrides or {})
    for t, kv in over.items():
        values.setdefault(t, {}).update(kv)
    dev = Device.from_values(values, d.get("mm_hw"))
    scan = build(dev, name, **params)
    if str(avoid_yoko).lower() not in ("1", "true", "yes"):
        amps = dev.get("", "coupler.current") if coupler_A in (None, "") else float(coupler_A)
        if amps is None:
            raise RuntimeError("no coupler current: pass coupler_A (A) or avoid_yoko=true")
        set_coupler(ctx, amps, log=getattr(ctx, "log", print) if callable(getattr(ctx, "log", None)) else print)
    tl0 = next(iter(scan.timelines()))[1]
    return run_scan(ctx, scan, wiring=d.get("mm_hw"), sim=sim,
                    extra=dict(experiment=f"storage.{name}", job_params=_plain_params(params), coupler_A=coupler_A,
                               device_overrides=over, reads=list(tl0.reads())))
