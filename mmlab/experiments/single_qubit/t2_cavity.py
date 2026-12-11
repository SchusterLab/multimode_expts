"""Cavity Ramsey on tProc v2. v1: experiments/single_qubit/t2_cavity.py (analyze, display and save_data inherited).

Ported: CavityRamseyProgram, CavityRamseyExperiment. Not ported: CavityRamseyGainSweepExperiment.

Sequence as v1: reset_and_sync, [active reset], [prepulse], then
  * user_defined_pulse = [True, freq, gain, sigma, length, line]: [qubit ge pi first if prep_e_first], a Gaussian
    (length 0) or flat-top pulse on `line` (1 flux_low, 2 qubit, 3 flux_high, 4 manipulate, 0 sideband, 6 storage_in)
    at phase 0, 0.01 us;
  * storage_ramsey[0]: the M{man_mode_no}-S{storage_ramsey[1]} pi swap table, 0.01 us; elif coupler_ramsey: the
    custom_coupler_pulse table, 0.01 us; elif man_ramsey[0]: the multiphoton f0-g1 pi table, 0.01 us;
then the wait (swept), 0.01 us, and the second pulses: [storage / coupler: the flux line's pulse again], elif
[man_ramsey: the cavity line's pulse again], [user pulse: the cavity line's pulse again], each followed by 0.01 us; sync,
[postpulse]; with a user pulse the slow qubit pi (device.qubit.pulses.slow_pi_ge), otherwise [the parity table if
parity_meas]; measure_wrapper. The 0.01 / 0.2 us waits are v1 tProc cycles (4 / 86 cycles at 430.08 MHz).

"Again" is v1's register replay: v1 played the second pulse with a bare `pulse(ch)`, i.e. whatever pulse was last set
up on that generator, with the phase register replaced by the swept phase on the phase-update line (the flux line if
storage_ramsey[2] or coupler_ramsey, else the cavity line). The port finds that last pulse in the same order (prepulse
table, prep_e_first, user pulse, storage / coupler / f0-g1 table; zero-gain const rows are waits and set nothing),
declares it again with the swept phase (or its own phase if its line is not the phase-update line), and raises if the
line had no such pulse (v1 then replayed a reset or active-reset pulse). An opt_cont row is replayed with its
optimal-control envelope (the base loads it once per line and file); an all-zero one raises (v1 skipped it).

Sweep (one hardware loop "wait"): the wait, `start` + `step` * k us, as v1 in tProc cycles (round(t * 430.08)), snapped
to the nearest 399.36 MHz v2 cycle (mmlab _sweeps.wait_sweep); the second-pulse phase k * 360 * ramsey_freq * step
(mod 360). v1 added the phase in chunks of at most 85 deg, each rounded to a phase register step (2^-32 turn): the
difference is below 1e-6 deg.

Deviations from v1 and v1 behaviour kept:
  * storage_ramsey and man_ramsey both on: v1 overwrote the storage table with the f0-g1 table, so the storage branch
    played the f0-g1 pi (on its own line) while the flux line was chosen from the storage frequency. Kept.
  * echoes[0]: v1 builds the echo tables with MM_dual_rail_base and fails (UnboundLocalError) without storage_ramsey or
    man_ramsey; not ported, raises.
  * qubit_drive_pulse: v1 only printed a register map; ignored.
  * slow_pi_ge type must be 'flat_top', 'arb' or 'const' (the v1 qick styles); 'gauss' failed in v1 too.
  * v1 acquire() expanded scalar cfg entries into per-qubit lists; done here too. v1 printed expts and debug lines.
  * Shots: v2 runs reps outermost; idata/qdata are returned in v1's flat (expts, reps, reads) order.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.MM_base import MM_base
from experiments.single_qubit.t2_cavity import CavityRamseyExperiment as _V1Experiment
from mmlab.base import FLAT_TOP, GAUSS, MMProgramV2
from mmlab.hw import V1_TPROC_MHZ
from mmlab.experiments.single_qubit._sweeps import v1_shot_order, v1_sync_us, wait_sweep

LINES = {1: "flux_low_ch", 2: "qubit_chs", 3: "flux_high_ch", 6: "storage_ch", 0: "f0g1_ch", 4: "man_ch"}


class CavityRamseyProgram(MMProgramV2):
    # ---- the v1 "last pulse set up on a generator" bookkeeping ------------------------------------------------------
    def _rows(self, table):
        """Pulse specs of a custom_pulse table, in play order (zero-gain const rows are waits: skipped, as v1)."""
        rows = [list(r) for r in table]
        out = []
        for j in range(len(rows[0])):
            shape, gain = rows[5][j], rows[1][j]
            if not (isinstance(shape, (list, tuple)) or shape in GAUSS or shape in FLAT_TOP
                    or shape == "preload_flattop") and float(gain) == 0:
                continue
            out.append(dict(ch=self._ch(rows[4][j]), freq=float(rows[0][j]), gain=gain, length=float(rows[2][j]),
                            phase=float(rows[3][j]), shape=shape, sigma=float(rows[6][j])))
        return out

    def _declare_replay(self, spec, name, phase):
        ch, shape = spec["ch"], spec["shape"]
        common = dict(ch=ch, name=name, freq=spec["freq"], phase=phase, gain=self.g(spec["gain"], ch))
        if spec.get("env") is not None:                                    # the user pulse
            extra = dict(length=spec["length"]) if spec["style"] == "flat_top" else {}
            self.add_pulse(style=spec["style"], envelope=spec["env"], **common, **extra)
        elif isinstance(shape, (list, tuple)):
            env = self._opt_cont_env(ch, shape[1], shape[2])                # the same envelope, loaded once
            if env is None:
                raise ValueError("replaying an all-zero opt_cont pulse: v1 skipped that row, so it replayed an "
                                 "earlier pulse on the line; not ported")
            self.add_pulse(style="arb", envelope=env, **common)
        elif shape in GAUSS:
            self.add_pulse(style="arb", envelope=self._gauss_env(ch, spec["sigma"], 4), **common)
        elif shape in FLAT_TOP:
            self.add_pulse(style="flat_top", envelope=self._gauss_env(ch, spec["sigma"], self._ramp_mult(ch)),
                           length=spec["length"], **common)
        elif shape == "preload_flattop":
            self.add_pulse(style="arb", envelope=self._preload_flattop_env(ch, spec["length"], spec["sigma"]), **common)
        else:
            self.add_pulse(style="const", length=spec["length"], **common)

    def _replay(self, ch, history, name, phase_sweep):
        last = [s for s in history if s["ch"] == ch]
        if not last:
            raise ValueError(f"CavityRamsey: v1 replays the last pulse set up on gen {ch}, but this sequence sets none "
                             "there before the wait (v1 would replay a reset pulse); not ported")
        spec = last[-1]
        self._declare_replay(spec, name, phase_sweep if ch == self.phase_ch else spec["phase"])
        return name

    def _table(self, cfg, key, flag):
        e = cfg.expt
        if not e.get(flag):
            return None
        return self.get_prepulse_creator(e[key]).pulse.tolist() if e.gate_based else e[key]

    # ---- program ---------------------------------------------------------------------------------------------------
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, q = cfg.expt, self.qubits[0]
        udp = e.user_defined_pulse
        if udp[5] not in LINES:
            raise ValueError(f"user_defined_pulse[5] = {udp[5]}: not a line (v1 failed with an AttributeError)")
        self.cavity_ch = self._ch(getattr(self, LINES[udp[5]]))
        if self.cavity_ch is None:
            self._unmapped(LINES[udp[5]].replace("_chs", "").replace("_ch", ""))
        if e.echoes[0]:
            raise NotImplementedError("echoes: v1 builds the echo tables with MM_dual_rail_base; not ported")

        self.creator_table, self.flux_ch = None, None
        if e.storage_ramsey[0]:
            creator = self.get_prepulse_creator([["storage", f"M{e.man_mode_no}-S{e.storage_ramsey[1]}", "pi", 0]])
            self.creator_table = creator.pulse.tolist()
            freq = creator.pulse[0][0]
            self.flux_ch = self._ch(self.flux_low_ch if freq < 1800 else self.flux_high_ch)
        if e.man_ramsey[0]:
            self.creator_table = self.get_prepulse_creator([["multiphoton", "f0-g1", "pi", 0]]).pulse.tolist()
        if e.coupler_ramsey:
            freq = e.custom_coupler_pulse[0][0]
            self.flux_ch = self._ch(self.flux_low_ch if freq < 1800 else self.flux_high_ch)

        if (e.storage_ramsey[0] and e.storage_ramsey[2]) or e.coupler_ramsey:
            self.phase_ch = self.flux_ch
        elif e.man_ramsey[0] or udp[0]:
            self.phase_ch = self.cavity_ch
        else:
            raise ValueError("CavityRamsey: no phase-update line (v1 failed with an AttributeError): set "
                             "user_defined_pulse[0], man_ramsey[0], coupler_ramsey or storage_ramsey[2]")

        # the pulses set up before the wait, in v1's order
        history = []
        self.pre_table = self._table(cfg, "pre_sweep_pulse", "prepulse")
        if self.pre_table is not None:
            history += self._rows(self.pre_table)
        self.prep_e_table = None
        if udp[0]:
            if e.get("prep_e_first"):
                self.prep_e_table = self.get_prepulse_creator([["qubit", "ge", "pi", 0]]).pulse.tolist()
                history += self._rows(self.prep_e_table)
            ch = self.cavity_ch
            sigma = float(udp[3])
            env = self._gauss_env(ch, sigma, 4)
            flat = self.us2cycles(float(udp[4]), gen_ch=ch) != 0           # v1: user_length == 0 -> Gaussian
            user = dict(ch=ch, freq=float(udp[1]), gain=udp[2], length=float(udp[4]), phase=0.0, shape=None,
                        sigma=sigma, env=env, style="flat_top" if flat else "arb")
            self._declare_replay(user, "user_test", 0.0)
            history.append(user)
        if e.storage_ramsey[0] or e.man_ramsey[0]:
            history += self._rows(self.creator_table)
        elif e.coupler_ramsey:
            history += self._rows(e.custom_coupler_pulse)

        n = int(e.expts)
        self.add_loop("wait", n)
        self.wait = wait_sweep(self, "wait", round(float(e.start) * V1_TPROC_MHZ) / V1_TPROC_MHZ,
                               round(float(e.step) * V1_TPROC_MHZ) / V1_TPROC_MHZ, n)
        phase_step = (360 * float(e.ramsey_freq) * float(e.step)) % 360
        phase = QickSweep1D("wait", 0, phase_step * (n - 1))

        self.second = []
        if e.storage_ramsey[0] or e.coupler_ramsey:
            self.second.append((self.flux_ch, self._replay(self.flux_ch, history, "ramsey_2_flux", phase)))
        elif e.man_ramsey[0]:
            self.second.append((self.cavity_ch, self._replay(self.cavity_ch, history, "ramsey_2_cav", phase)))
        if udp[0]:
            name = "ramsey_2_cav" if "ramsey_2_cav" in self.pulses else self._replay(self.cavity_ch, history,
                                                                                     "ramsey_2_cav", phase)
            self.second.append((self.cavity_ch, name))

        if udp[0]:                                                          # the slow qubit pi before the readout
            p, qch = cfg.device.qubit.pulses.slow_pi_ge, self._ch(self.qubit_chs)
            style = p.type[q]
            common = dict(ch=qch, name="slow_pi_ge", freq=float(cfg.device.qubit.f_ge[q]), phase=0,
                          gain=self.g(p.gain[q], qch))
            env = self._gauss_env(qch, float(p.sigma[q]), 4)
            if style == "flat_top":
                self.add_pulse(style="flat_top", envelope=env, length=float(p.length[q]), **common)
            elif style == "arb":
                self.add_pulse(style="arb", envelope=env, **common)
            elif style == "const":
                self.add_pulse(style="const", length=float(p.length[q]), **common)
            else:
                raise ValueError(f"slow_pi_ge type {style!r}: v1 passed it to setup_and_pulse as a qick style "
                                 "('flat_top', 'arb' or 'const')")
        self.parity_meas_pulse = self.get_parity_str(e.man_mode_no, return_pulse=True, second_phase=180, fast=False)
        self.delay_auto(200 / V1_TPROC_MHZ)                                 # v1 sync_all(200)

    def _body(self, cfg):
        e = cfg.expt
        gap = v1_sync_us(0.01)
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if self.pre_table is not None:
            self.custom_pulse(cfg, self.pre_table, prefix="pre_")
        if e.user_defined_pulse[0]:
            if self.prep_e_table is not None:
                self.custom_pulse(cfg, self.prep_e_table, prefix="pre")
            self.pulse(ch=self.cavity_ch, name="user_test", t="auto")
            self.delay_auto(gap)
        if e.storage_ramsey[0]:
            self.custom_pulse(cfg, self.creator_table, prefix=f"Storage{e.storage_ramsey[1]}")
            self.delay_auto(gap)
        elif e.coupler_ramsey:
            self.custom_pulse(cfg, e.custom_coupler_pulse, prefix="CustomCoupler")
            self.delay_auto(gap)
        elif e.man_ramsey[0]:
            self.custom_pulse(cfg, self.creator_table, prefix=f"Manipulate{e.man_ramsey[1]}")
            self.delay_auto(gap)
        self.delay_auto()
        self.delay(self.wait, tag="wait")
        self.delay_auto()
        self.delay_auto(gap)
        for ch, name in self.second:
            self.pulse(ch=ch, name=name, t=0)
            self.delay_auto(gap)
        self.delay_auto()
        post = self._table(cfg, "post_sweep_pulse", "postpulse")
        if post is not None:
            self.custom_pulse(cfg, post, prefix="post_")
        if not e.user_defined_pulse[0]:
            if e.parity_meas:
                self.custom_pulse(cfg, self.parity_meas_pulse, prefix="ParityMeas")
        else:
            self.pulse(ch=self._ch(self.qubit_chs), name="slow_pi_ge", t="auto")
        self.measure_wrapper()


class CavityRamseyExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        prog = CavityRamseyProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][-1], avgq[0][-1]          # readout 0, last read (after any reset lanes)
        I, Q = prog.collect_shots()
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq,
                         amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq),
                         idata=v1_shot_order(I), qdata=v1_shot_order(Q))
        return self.data
