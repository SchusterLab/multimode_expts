"""v1 pulse tables whose channel row holds a line code, not a gen index (private helper of the F3 ports).

Some v1 programs (phase_sweep, phase_sweep_averager, active_reset_single_shot) play their pre/mid/post tables with
their own loop instead of MM_base.custom_pulse: row 4 is a line code that the program maps to a line, and the codes
differ between programs (phase_sweep: 4 storage, 6 manipulate; active_reset_single_shot: 4 manipulate, 6 storage).
Each row plays as v1 did:
  * shape "gaussian" (only that spelling): arb, Gaussian of sigma row 6, 4 sigma long;
  * shape "flat_top": flat_top with 4-sigma Gaussian ramps (MM_base.custom_pulse uses 6 sigma on some lines; these
    programs did not), plateau row 2;
  * anything else: const of length row 2;
at t='auto' on its line (v1 setup_and_pulse(t='auto'): when the last pulse on that generator ends, with no sync
before), then v1 sync_all(). Frequencies MHz, gains DAC units, phases degrees, lengths us.
"""
from __future__ import annotations

PHASE_SWEEP_CODES = {1: "flux_low", 2: "qubit", 3: "flux_high", 4: "storage_in", 5: "sideband", 6: "manipulate_in"}
ACTIVE_RESET_SS_CODES = {1: "flux_low", 2: "qubit", 3: "flux_high", 4: "manipulate_in", 5: "sideband", 6: "storage_in"}


def play_coded_table(prog, table, codes: dict, prefix: str, advance_phase: float = 0.0):
    if table is None:
        return
    dacs = prog.cfg.hw.soc.dacs
    for j in range(len(table[0])):
        code = table[4][j]
        if code not in codes:
            raise ValueError(f"{prefix}: line code {code!r} is not one of {sorted(codes)} (v1 replayed the previous "
                             "row's line or failed)")
        role = codes[code]
        ch = prog._ch(dacs[role].ch)
        if ch is None:
            prog._unmapped(role)
        ch = int(ch)
        freq, gain, length = float(table[0][j]), table[1][j], float(table[2][j])
        phase, shape, sigma = float(table[3][j]) + advance_phase, table[5][j], float(table[6][j])
        name = prog._name(f"{prefix}{ch}")
        if shape == "gaussian":
            prog.add_pulse(ch=ch, name=name, style="arb", envelope=prog._gauss_env(ch, sigma, 4), freq=freq,
                           phase=phase, gain=prog.g(gain, ch))
        elif shape == "flat_top":
            prog.add_pulse(ch=ch, name=name, style="flat_top", envelope=prog._gauss_env(ch, sigma, 4), freq=freq,
                           phase=phase, gain=prog.g(gain, ch), length=length)
        else:
            prog.add_pulse(ch=ch, name=name, style="const", freq=freq, phase=phase, gain=prog.g(gain, ch),
                           length=length)
        prog.pulse(ch=ch, name=name, t="auto")
        prog.delay_auto()


def v1_threshold_branch(prog, threshold, label: str, settle_us: float = 0.1, after_us: float = 2.0):
    """The active-reset branch of the v1 standalone programs (active_reset_single_shot, fast_reset_test), after a
    readout started with prog._readout(): v1 measure(wait=True, syncdelay=2 us), wait_all(0.1 us), read I, sync_all,
    condj(I < threshold). Here: wait for the data (settle), move the reference to the readout end + 2 us, then jump.
    `threshold` is expt.threshold (per readout sample), scaled by the readout length in readout cycles as v1."""
    prog.wait_auto(settle_us)
    prog.delay_auto(after_us)
    prog.read_and_jump(ro_ch=prog.adc_ch, component="I", threshold=int(threshold * prog.readout_lengths_adc[0]),
                       test="<", label=label)
