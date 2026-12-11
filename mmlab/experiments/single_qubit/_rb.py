"""Helpers shared by the randomized-benchmarking ports (rb_BSgate, rb_BSgate_postselection,
rb_BSgate_postselection_storage, rb_ziqian).

BS_GATES: v1's beam-splitter gate table (dual-rail RB programs): gate number -> (phase deg, BS pulses per gate).
play_bs_running_list: v1's gate loop of the dual-rail RB programs (bs_repeat, gates_per_wait), on play_bs_gate.
rb_shots: the per-read single shots of one RB program in v1's collect_shots_rb layout, (read_num, reps).
histogram_ge: v1's g/e single-shot calibration, run with the v2 HistogramProgram (mmlab single_shot port).
"""
from __future__ import annotations

# 1: X, 2: Y, 3: X/2, 4: Y/2, 5: -X/2, 6: -Y/2 (0: identity, nothing played)
BS_GATES = {1: (0, 2), 2: (90, 2), 3: (0, 1), 4: (90, 1), 5: (180, 1), 6: (-90, 1)}


def play_bs_running_list(prog, cfg, running_list):
    """v1: for each gate, `bs_repeat` times play_bs_gate(phase, times), with the 10 ns wait after the gate only when
    its index is a multiple of gates_per_wait."""
    e = cfg.expt
    factor, per_wait = int(e.bs_repeat), int(e.gates_per_wait)
    for idx, ii in enumerate(running_list):
        if ii not in BS_GATES:
            continue
        phase, times = BS_GATES[ii]
        for _ in range(factor):
            prog.play_bs_gate(cfg, phase=phase, times=times, wait=idx % per_wait == 0)


def rb_shots(prog, read_num: int):
    """-> I, Q of the last round, each (read_num, reps) as v1's di_buf.reshape((read_num, reps), order='F').
    The read count is taken from the program and must equal v1's hard-coded read_num."""
    i, q = prog.collect_shots()
    if i.shape[-1] != read_num:
        raise RuntimeError(f"the program made {i.shape[-1]} reads per shot; v1's analysis expects {read_num}")
    return i.reshape(-1, read_num).T.copy(), q.reshape(-1, read_num).T.copy()


def histogram_ge(expt, sscfg, progress=False):
    """g then e single shots with the v2 HistogramProgram on `sscfg` (v1 mutated its pulse_e / pulse_f there, kept).
    -> dict Ig, Qg, Ie, Qe: flat per-shot arrays of every read in time order, as v1's HistogramProgram.collect_shots."""
    from mmlab.experiments.single_qubit.single_shot import HistogramProgram
    soc = expt.im[expt.cfg.aliases.soc]
    data = {}
    for key, (pe, pf) in (("g", (False, False)), ("e", (True, False))):
        sscfg.expt.pulse_e, sscfg.expt.pulse_f = pe, pf
        prog = HistogramProgram(soccfg=expt.soccfg, cfg=sscfg)
        prog.acquire_iq(soc, progress=progress)
        data[f"I{key}"], data[f"Q{key}"] = prog.collect_shots()
    return data


def histogram_fit(expt, data, readout_per_round, threshold):
    """v1's Histogram (fitting.fit_display_classes) analysis of the calibration shots -> fids, angle, thresholds,
    confusion_matrix written into `data`."""
    from fitting.fit_display_classes import Histogram
    fitter = Histogram(data=data, span=expt.cfg.expt.span, verbose=False, readout_per_round=readout_per_round,
                       threshold=threshold, config=expt.cfg, station=expt.im)
    fitter.analyze(plot=False)
    for k in ("fids", "angle", "thresholds", "confusion_matrix"):
        data[k] = fitter.results[k]
    return data

