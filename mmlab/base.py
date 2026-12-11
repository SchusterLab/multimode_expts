"""MMProgramV2: the v2 counterpart of MM_base + MMAveragerProgram / MMRAveragerProgram.

Porting a v1 program (docs/labdev/port.md has the full table):
  * subclass MMProgramV2 instead of MMAveragerProgram / MMRAveragerProgram / MMNDAveragerProgram;
  * `initialize()` -> `_initialize(self, cfg)`, starting with `self.MM_base_initialize()`;
    `body()` -> `_body(self, cfg)`; a register sweep in `update()` becomes `self.add_loop(name, n)` in _initialize and a
    `QickSweep1D(name, start, stop)` on the swept pulse parameter (gains through `self.gsweep`, DAC units in);
  * `set_pulse_registers(...); pulse(ch)` -> `self.add_pulse(...)` once + `self.pulse(ch, name, t=0)`;
    `sync_all(self.us2cycles(t))` -> `self.delay_auto(t)` (the shim `sync_all(cycles)` exists for inherited helpers);
  * gains stay in DAC units in configs and sweeps: `self.g(gain_dac)` gives the v2 fraction (mmlab/hw.py);
  * frequencies stay in MHz, phases in degrees, lengths in us: no freq2reg/deg2reg/us2cycles for pulse parameters.

Inherited unchanged from MM_base (pure: pulse tables, gate names, datasets): get_prepulse_creator, prep_man_photon,
compound_storage_gate, man_stor_swap, coup_stor_swap, prep_* state preparation, get_parity_str, dual-rail tables, the
active-reset bookkeeping (get_active_reset_params, active_reset_read_num, lane_layout). Methods that emitted v1
instructions are rewritten below, including the waveform features: custom_pulse(waveform_preload=) with
load_opt_ctrl_pulse (inline optimal-control I/Q), custom_pulse_with_preloaded_wfm (gate tables, the gate-based prepulse),
add_preloaded_flat_top, register_long_pulse / play_long_pulse(_rise/_const/_fall). Each docstring lists its deviations.

Envelope memory: each generator holds `maxlen` samples of envelopes (BF5 v2 image: 65536 = 10.3 us on gens 0-7, 16384
on gen 8). Envelopes are shared wherever v1 shared or could share them (one per line and shape: Gaussians, preloaded
flat tops, opt_cont files, long-pulse ramps); an overflow raises EnvelopeMemoryError while the program is built, listing
the generator's envelopes, the pulses using them and the pulse that needed the new one.

Names kept from v1 but now in physical units: self.f_ge, self.f_ef, self.f_ge_reg[q], self.f_res_reg[q] are MHz;
self.pi_ge_gain etc. stay DAC units (the pulses here convert); self.readout_lengths_adc is the readout length in readout
cycles (what acquire() normalises by and the feedback threshold is scaled by, as in v1).
"""
from __future__ import annotations

import itertools
from contextlib import contextmanager
from numbers import Integral

import numpy as np
from qick.asm_v2 import AsmInst, AveragerProgramV2, Pulse, QickSweep1D, ReadWmem, StandardGenManager, WriteReg
from qick.helpers import gauss as _qick_gauss

from slab import AttrDict
from experiments.MM_base import MM_base
from experiments.board_resources import BoardResourceError

from . import hw as HW

GAUSS = ("gaussian", "gauss", "g")
FLAT_TOP = ("flat_top", "f")


def int32(raw: int) -> int:
    """A 32-bit register value (0 .. 2**32-1, e.g. deg2reg) as the signed literal the tProc v2 assembler takes."""
    raw = int(raw) % 2 ** 32
    return raw - 2 ** 32 if raw >= 2 ** 31 else raw


class EnvelopeMemoryError(BoardResourceError):
    """The envelopes declared on a generator need more samples than its envelope memory (soccfg maxlen) holds."""


class PhasePulse(Pulse):
    """qick's Pulse macro (same timeline bookkeeping), but each waveform is sent from the waveform registers with its
    phase field replaced at run time: per waveform `REG_WR r_wave <- wmem[w]`, `REG_WR w_phase <- phase`, `WPORT_WR
    port <- r_wave`. `phase` is a raw 32-bit phase register value (int) or the name of a data register holding one.
    The declared pulse in waveform memory is not changed."""

    def expand(self, prog):
        insts = []
        tproc_ch = prog.soccfg['gens'][self.ch]['tproc_ch']
        t_reg = self.t_regs['t']
        imm_time = isinstance(t_reg, Integral)
        if not imm_time:
            insts.append(self.set_timereg(prog, "t"))
        src = int32(self.phase) if isinstance(self.phase, Integral) else self.phase
        for wave in prog.pulses[self.name].get_wavenames():
            insts.append(ReadWmem(name=wave))
            insts.append(WriteReg(dst="w_phase", src=src))
            inst = {'CMD': 'WPORT_WR', 'DST': str(tproc_ch), 'SRC': 'r_wave'}
            if imm_time:
                inst['TIME'] = '@' + str(t_reg)
            insts.append(AsmInst(inst=inst, addr_inc=1))
        return insts


# ---- live preview ---------------------------------------------------------------------------------------------------
# A job sets LIVE (mmlab.jobs.live_preview) to f(prog, avg, note), where avg is what qick's acquire() returns for the
# data so far (one array per readout channel, shape (reads, *sweep dims, 2)). MMProgramV2.finish_round calls it while
# a round runs (every LIVE_PERIOD_S, averaging the complete repetitions so far) and after each round (all rounds so far).
# Only the averaged path ('accumulated'); decimated and run_rounds acquisitions are not previewed. A failing sink is
# switched off for the rest of the acquisition, never allowed to stop it.
LIVE = None
LIVE_PERIOD_S = 0.5


class MMProgramV2(AveragerProgramV2, MM_base):
    # Feedback timing (v1: wait_after_readout 0.10 us, wait_fin 2.0 us). Measured on BF5 (v2 image, 2026-12-11, active
    # reset + herald, e kept): settle 0.05 us fails (52 %), 0.10 us partly (83-90 %), 0.15 and 0.20 us work (98-99 %,
    # runs chg8d, cv8fy, c6g2j); the margin makes no difference. Per job: cfg.expt.feedback_settle_us / _margin_us.
    FEEDBACK_SETTLE_US = 0.20
    FEEDBACK_MARGIN_US = 0.0
    FEEDBACK_WAIT_FIN_US = 2.0
    CUSTOM_PULSE_SYNC = 0.01

    def __init__(self, soccfg, cfg, reps=None, final_delay=0.0, **kw):
        cfg = AttrDict(cfg)
        cfg.update(cfg.get("expt", {}))
        self._names = itertools.count()
        self._envs: dict = {}
        self._env_context = None
        reps = int(reps if reps is not None else cfg.expt.get("reps", 1))
        AveragerProgramV2.__init__(self, soccfg, reps=reps, final_delay=final_delay, cfg=cfg, **kw)

    # ---- live preview (LIVE above) -------------------------------------------------------------------------------
    def finish_round(self):
        sink = LIVE
        if sink is None or self.acquire_params.get("type") != "accumulated":
            return super().finish_round()
        import time
        import qick.qick_asm as qa
        prog, real_tqdm, state = self, qa.tqdm, dict(count=0, at=time.time(), sink=sink)

        def bar(*a, **k):
            b = real_tqdm(*a, **k)
            up = b.update

            def update(n=1):
                r = up(n)
                state["count"] += n
                if state["sink"] is not None and time.time() - state["at"] > LIVE_PERIOD_S:
                    state["at"] = time.time()
                    prog._live_send(state, prog._live_partial(state["count"]), "running")
                return r
            b.update = update
            return b

        qa.tqdm = bar
        try:
            more = super().finish_round()
        finally:
            qa.tqdm = real_tqdm
        done = len(self.rounds_buf)
        total = done + self.acquire_params["rounds_remaining"]
        self._live_send(state, self._summarize_accumulated(self.rounds_buf), f"round {done}/{total}")
        return more

    def _live_partial(self, count: int):
        """The average of the complete repetitions so far in this round, with the finished rounds; None when the
        repetitions are not the outermost loop (then a partial round is not a set of whole sweeps)."""
        if self.avg_level != 0 or not self.loop_dims:
            return None
        reps = self.loop_dims[0]
        per_rep = int(np.prod(self.loop_dims[1:])) if len(self.loop_dims) > 1 else 1
        k = min(reps, count // max(per_rep, 1))
        if k < 1:
            return None
        part = self._average_buf([b[:k] for b in self.acc_buf], length_norm=True,
                                 remove_offset=self.acquire_params["remove_offset"])
        if not self.rounds_buf:
            return part
        w = k / reps
        prev = self._summarize_accumulated(self.rounds_buf)
        n = len(self.rounds_buf)
        return [(p * n + c * w) / (n + w) for p, c in zip(prev, part)]

    def _live_send(self, state: dict, avg, note: str) -> None:
        if avg is None or state["sink"] is None:
            return
        try:
            state["sink"](self, avg, note)
        except Exception as ex:                    # a preview must never stop an acquisition
            state["sink"] = None
            import logging
            logging.getLogger(__name__).warning("live preview switched off: %r", ex)

    def make_program(self):
        # qick stores cfg.copy(), which turns an AttrDict into a plain dict (shallow); the v1 helpers need attributes
        self.cfg = AttrDict(self.cfg)
        super().make_program()

    # ---- naming --------------------------------------------------------------------------------------------------
    def _name(self, prefix: str) -> str:
        return f"{prefix}_{next(self._names)}"

    def g(self, gain_dac, ch: int | None = None) -> float:
        maxv = self.soccfg["gens"][ch]["maxv"] if ch is not None else 32766
        return HW.gain(gain_dac, maxv)

    def gsweep(self, loop: str, start_dac, stop_dac, ch: int | None = None):
        """A gain sweep given in DAC units (as v1 start/step configs are)."""
        return QickSweep1D(loop, self.g(start_dac, ch), self.g(stop_dac, ch))

    # ---- v1 shims for inherited helpers ----------------------------------------------------------------------------
    def sync_all(self, t: int = 0):
        """v1 sync_all(cycles): cycles of the tProc clock, as v1 callers computed them with us2cycles."""
        self.delay_auto(self.cycles2us(int(t)) if t else 0.0)

    def wait_all(self, t: int = 0):
        self.wait_auto(self.cycles2us(int(t)) if t else 0.0)

    @staticmethod
    def _ch(c):
        return c[0] if isinstance(c, (list, tuple, np.ndarray)) else c

    @staticmethod
    def _unmapped(role: str):
        raise HW.Unmapped(f"the {role} line has no port on this firmware image (see mmlab/hw.py and the setup's mm_hw)")

    # ---- configuration ---------------------------------------------------------------------------------------------
    def parse_config(self):
        cfg = self.cfg
        self.cfg.update(cfg.expt)
        try:
            self.qubits = self.cfg.expt.qubits
        except AttributeError:
            self.qubits = self.cfg.expt.qubit
        q = self.qubits[0]
        soc = cfg.hw.soc
        self.adc_chs = soc.adcs.readout.ch
        self.res_chs, self.res_ch_types = soc.dacs.readout.ch, soc.dacs.readout.type
        self.qubit_chs = self.qubit_ch = soc.dacs.qubit.ch
        self.qubit_ch_types = self.qubit_ch_type = soc.dacs.qubit.type
        self.man_ch, self.man_ch_type = soc.dacs.manipulate_in.ch, soc.dacs.manipulate_in.type
        self.flux_low_ch, self.flux_low_ch_type = soc.dacs.flux_low.ch, soc.dacs.flux_low.type
        self.flux_high_ch, self.flux_high_ch_type = soc.dacs.flux_high.ch, soc.dacs.flux_high.type
        self.f0g1_ch, self.f0g1_ch_type = soc.dacs.sideband.ch, soc.dacs.sideband.type
        self.storage_ch, self.storage_ch_type = soc.dacs.storage_in.ch, soc.dacs.storage_in.type

        dev = cfg.device
        self.f_ge, self.f_ef = dev.qubit.f_ge[q], dev.qubit.f_ef[q]
        self.f_ge_pi_fast = dev.multiphoton.pi["gn-en"].frequency[0]
        self.f_ge_hpi_fast = dev.multiphoton.hpi["gn-en"].frequency[0]
        self.f_ge_reg, self.f_ef_reg = [self.f_ge], [self.f_ef]
        self.f_res_reg = list(dev.readout.frequency)
        self.readout_length_us = [float(x) for x in dev.readout.readout_length]
        self.readout_lengths_adc = [self.us2cycles(L, ro_ch=self._ch(r)) for L, r in zip(self.readout_length_us, self.adc_chs)]
        self.trig_offset_us = [HW.trig_offset_us(dev.readout, i) for i in range(len(self.adc_chs))]

        p = dev.qubit.pulses
        self.pi_ge_sigma_us, self.hpi_ge_sigma_us = p.pi_ge.sigma[0], p.hpi_ge.sigma[0]
        self.pi_ef_sigma_us, self.hpi_ef_sigma_us = p.pi_ef.sigma[0], p.hpi_ef.sigma[0]
        self.pi_ge_sigma_fast_us = dev.multiphoton.pi["gn-en"].sigma[0]
        self.hpi_ge_sigma_fast_us = dev.multiphoton.hpi["gn-en"].sigma[0]
        self.pi_ge_gain, self.hpi_ge_gain = p.pi_ge.gain[q], p.hpi_ge.gain[q]
        self.pi_ef_gain, self.hpi_ef_gain = p.pi_ef.gain[q], p.hpi_ef.gain[q]
        self.pi_ge_gain_fast = dev.multiphoton.pi["gn-en"].gain[0]
        self.hpi_ge_gain_fast = dev.multiphoton.hpi["gn-en"].gain[0]

        if not hasattr(dev.storage, "_ds_storage") or not hasattr(dev.storage, "_ds_floquet"):
            raise ValueError("swap datasets not attached to cfg (mmlab.config attaches them)")
        self.dataset, self.dataset_floquet = dev.storage._ds_storage, dev.storage._ds_floquet
        self.ramp_sigma_us = dev.manipulate.ramp_sigma
        mp = getattr(cfg, "_multiphoton", None)
        if mp is None:
            import yaml
            mp = yaml.safe_load((HW.REPO / "configs" / dev.multiphoton_config.file).read_text())
        self.multiphoton_cfg = AttrDict(mp)

    def MM_base_initialize(self):
        """Declare the lines, the readout, the standard qubit pulses and the readout pulse (v1 MM_base_initialize)."""
        self.parse_config()
        cfg, q = self.cfg, self.qubits[0]
        soc = cfg.hw.soc
        self.res_ch, self.adc_ch = self._ch(self.res_chs[q]), self._ch(self.adc_chs[q])
        self.declare_gen(ch=self.res_ch, nqz=soc.dacs.readout.nyquist[q])
        self.declare_readout(ch=self.adc_ch, length=self.readout_length_us[q])
        # readout_phrst (trial, 2026-12-11): reset the readout generator's and the readout's DDS phases at every
        # readout, so the IQ phase is the same after every bitstream load (without it the two free-running DDS keep
        # the phase offset of the load: stable within a session, different after each switch, so the hardware
        # branching threshold goes stale).
        self.readout_phrst = bool(cfg.expt.get("readout_phrst", False))
        self.add_readoutconfig(ch=self.adc_ch, name="readout_cfg", freq=self.f_res_reg[q], gen_ch=self.res_ch,
                               **({"phrst": 1} if self.readout_phrst else {}))
        declared = {self.res_ch}
        for role in ("qubit", "manipulate_in", "sideband", "flux_low", "flux_high", "storage_in"):
            ch = self._ch(soc.dacs[role].ch)
            if ch is None or ch in declared:
                continue
            self.declare_gen(ch=ch, nqz=self._ch(soc.dacs[role].nyquist))
            declared.add(ch)
        self.declared_gens = sorted(declared)
        self.initialize_waveforms()
        self.add_pulse(ch=self.res_ch, name="readout", ro_ch=self.adc_ch, style="const", freq=self.f_res_reg[q],
                       phase=cfg.device.readout.phase[q], gain=self.g(cfg.device.readout.gain[q], self.res_ch),
                       length=self.readout_length_us[q], **({"phrst": 1} if self.readout_phrst else {}))
        self.send_readoutconfig(ch=self.adc_ch, name="readout_cfg", t=0)
        self.parity_pulse = self.get_parity_str(1, return_pulse=True, second_phase=180)
        self.delay_auto(0.2)

    mm_init = MM_base_initialize

    def _gauss_env(self, ch, sigma_us, mult) -> str:
        key = ("g", ch, round(sigma_us, 9), mult)
        if key not in self._envs:
            name = self._name(f"env_g{ch}")
            self.add_gauss(ch=ch, name=name, sigma=sigma_us, length=sigma_us * mult)
            self._envs[key] = name
        return self._envs[key]

    def _named_arb(self, ch, name, sigma_us, mult, freq, gain_dac, phase=0.0):
        self.add_pulse(ch=ch, name=name, style="arb", envelope=self._gauss_env(ch, sigma_us, mult), freq=freq,
                       phase=phase, gain=self.g(gain_dac, ch))

    def initialize_waveforms(self):
        qch = self._ch(self.qubit_chs)
        self._named_arb(qch, "pi_qubit_ge", self.pi_ge_sigma_us, 4, self.f_ge, self.pi_ge_gain)
        self._named_arb(qch, "hpi_qubit_ge", self.hpi_ge_sigma_us, 4, self.f_ge, self.hpi_ge_gain)
        self._named_arb(qch, "pi_qubit_ef", self.pi_ef_sigma_us, 4, self.f_ef, self.pi_ef_gain)
        self._named_arb(qch, "hpi_qubit_ef", self.hpi_ef_sigma_us, 4, self.f_ef, self.hpi_ef_gain)
        self._named_arb(qch, "pi_qubit_ge_fast", self.pi_ge_sigma_fast_us, 4, self.f_ge_pi_fast, self.pi_ge_gain_fast)
        self._named_arb(qch, "hpi_qubit_ge_fast", self.hpi_ge_sigma_fast_us, 4, self.f_ge_hpi_fast, self.hpi_ge_gain_fast)

    # ---- measurement ---------------------------------------------------------------------------------------------
    def _readout(self, q: int = 0):
        """Play the readout tone and trigger the ADC at its offset, at the current reference time."""
        if getattr(self, "readout_phrst", False):
            self.send_readoutconfig(ch=self.adc_ch, name="readout_cfg", t=0)
        self.pulse(ch=self.res_ch, name="readout", t=0)
        self.trigger(ros=[self.adc_ch], t=self.trig_offset_us[q])

    def measure_wrapper(self):
        """v1: sync_all(10 cycles); measure(wait=True, syncdelay=relax_delay)."""
        q = self.cfg.expt.qubits[0]
        self.delay_auto(self.cycles2us(10))
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(self.cfg.device.readout.relax_delay[q]))

    def _settle(self):
        e = self.cfg.expt
        return float(e.get("feedback_settle_us", self.FEEDBACK_SETTLE_US)), float(e.get("feedback_margin_us", self.FEEDBACK_MARGIN_US))

    def _threshold_int(self, q: int = 0) -> int:
        return int(self.cfg.device.readout.threshold[q] * self.readout_lengths_adc[q])

    def _read_and_branch(self, label: str, q: int = 0):
        """After _readout(): wait for the data, move the reference past the readout, jump to `label` if I < threshold.
        What follows (until self.label(label)) plays only when the qubit read as excited."""
        settle, margin = self._settle()
        self.wait_auto(settle)
        self.delay_auto(settle + margin)
        self.read_and_jump(ro_ch=self.adc_ch, component="I", threshold=self._threshold_int(q), test="<", label=label)

    def _conditional_pi_ge(self, label: str, q: int = 0):
        self._read_and_branch(label, q)
        self.pulse(ch=self._ch(self.qubit_chs), name="pi_qubit_ge", t=0)
        self.label(label)

    def active_reset(self, man_reset=False, storage_reset=False, coupler_reset=False, ef_reset=True,
                     pre_selection_reset=True, prefix="base", use_qubit_man_reset=False, pre_selection_parity=False,
                     man_idx=1, parity_fast=False):
        """v1 MM_base.active_reset, same order and readout lanes: [man dump], ge reset, [ef reset], [qubit-based M reset],
        [storage dumps], [coupler], [g herald], [parity herald]."""
        cfg, q = AttrDict(self.cfg), 0
        wait_fin = self.FEEDBACK_WAIT_FIN_US
        self.delay_auto(0.05)
        if man_reset and not use_qubit_man_reset:
            for m in cfg.expt.get("man_reset_modes", [1]):
                self.man_reset(man_idx=m, dump_mode_idx=cfg.expt.get("reset_dump_mode", 2))
        self._readout(q)
        self._conditional_pi_ge(self._name(prefix + "LABEL_1"), q)
        self.delay_auto(wait_fin)
        if ef_reset:
            self.pulse(ch=self._ch(self.qubit_chs), name="pi_qubit_ef", t=0)
            self.delay_auto(0.05)
            self._readout(q)
            self._conditional_pi_ge(self._name(prefix + "LABEL_2"), q)
            self.delay_auto(wait_fin)
        if use_qubit_man_reset and man_reset:
            creator = self.get_prepulse_creator([["multiphoton", "f0-g1", "pi", 0], ["qubit", "ef", "pi", 0]])
            self.custom_pulse(self.cfg, creator.pulse, prefix="man_reset_qubit")
            self._readout(q)
            self._conditional_pi_ge(self._name(prefix + "LABEL_3"), q)
            self.delay_auto(wait_fin)
        if storage_reset:
            stors = np.arange(1, 8) if storage_reset is True else storage_reset
            smap = {int(s): int(m) for s, m in cfg.expt.get("storage_man_modes", {}).items()}
            mans = cfg.expt.get("man_reset_modes", [man_idx])
            for s in stors:
                m = smap.get(int(s), mans[0]) if (len(mans) == 1 or not smap) else smap[int(s)]
                self.man_stor_swap(man_idx=m, stor_idx=s)
                self.man_reset(man_idx=m, chi_dressed=False)
        if coupler_reset:
            self.coup_stor_swap(man_idx=1)
            self.man_reset(0, chi_dressed=False)
            self.man_reset(1, chi_dressed=False)
        if pre_selection_reset:
            self.post_selection_measure(parity=False, man_idx=man_idx, parity_fast=parity_fast, prefix=prefix + "pre_select")
        if pre_selection_parity:
            self.post_selection_measure(parity=True, man_idx=man_idx, parity_fast=parity_fast, prefix=prefix + "pre_select_parity")

    def post_selection_measure(self, parity=False, man_idx=1, parity_fast=False, prefix="ps"):
        if parity:
            self.custom_pulse(self.cfg, self.get_parity_str(man_idx, return_pulse=True, second_phase=180, fast=parity_fast),
                              prefix=prefix + "_parity_")
        self._readout(self.cfg.expt.qubits[0])
        self.wait_auto()
        self.delay_auto(2.0)

    def parity_active_reset(self, name="parity_reset", register_label="base", play_parity=True, man_idx=1, final_sync=False):
        q = self.cfg.expt.qubits[0]
        if play_parity:
            self.custom_pulse(self.cfg, self.get_parity_str(man_idx, return_pulse=True, second_phase=180, fast=False), prefix=name)
        self._readout(q)
        self._conditional_pi_ge(self._name(register_label), q)
        self.delay_auto(float(self.cfg.device.readout.relax_delay[q]) if final_sync else self.FEEDBACK_WAIT_FIN_US)

    def pulse_with_phase(self, ch: int, name: str, phase, t=0):
        """Play the declared pulse `name` with its phase set at run time (PhasePulse): `phase` is a raw phase register
        value (as self.deg2reg gives, wraps mod 2**32) or the name of a data register (add_reg) holding one. This is
        v1's "write the phase register, then pulse": one declared pulse (one waveform-memory entry) serves any number
        of phases. Costs 3 instructions per waveform (arb/const 1, flat_top 3) instead of 1."""
        if not isinstance(self._gen_mgrs[ch], StandardGenManager):
            raise RuntimeError(f"pulse_with_phase needs a standard (non-multiplexed) generator; gen {ch} is "
                               f"{type(self._gen_mgrs[ch]).__name__}")
        if not isinstance(phase, (Integral, str)):
            raise TypeError("phase must be a raw register value (int, e.g. self.deg2reg(deg, gen_ch=ch)) or a "
                            "register name")
        self.append_macro(PhasePulse(ch=ch, name=name, t=t, tag=None, phase=phase))

    def _qubit_pulse_copy(self, base: str, phase: float) -> str:
        """A copy of one of the standard qubit pulses (initialize_waveforms) at another phase, declared once."""
        key = ("qcopy", base, round(float(phase) % 360, 9))
        if key not in self._envs:
            src = {"hpi_qubit_ge": (self.hpi_ge_sigma_us, self.f_ge, self.hpi_ge_gain),
                   "hpi_qubit_ge_fast": (self.hpi_ge_sigma_fast_us, self.f_ge_hpi_fast, self.hpi_ge_gain_fast),
                   "pi_qubit_ge": (self.pi_ge_sigma_us, self.f_ge, self.pi_ge_gain)}[base]
            name = self._name(f"{base}_ph")
            self._named_arb(self._ch(self.qubit_chs), name, src[0], 4, src[1], src[2], phase=float(phase) % 360)
            self._envs[key] = name
        return self._envs[key]

    def play_parity_pulse(self, man_mode_no, qubit_no=0, second_phase=180, fast=False):
        """v1 MM_base.play_parity_pulse: pi/2, wait the revival time, pi/2 at `second_phase` (fast: the gn-en pi/2 and
        the revival_time_fast wait, second phase plus the AC-Stark phase of that wait).
        As v1, `man_mode_no` indexes the device.manipulate lists directly (0-based, despite the name); the first pi/2
        plays at t='auto' on the qubit line (after its last pulse) and nothing syncs after the second one."""
        man = self.cfg.device.manipulate
        qch = self._ch(self.qubit_chs)
        revival = float((man.revival_time_fast if fast else man.revival_time)[man_mode_no])
        if fast:
            first = "hpi_qubit_ge_fast"
            theta_2 = (second_phase + 2 * np.pi * man.revival_stark_shift[man_mode_no] * revival * 180 / np.pi) % 360
        else:
            first, theta_2 = "hpi_qubit_ge", second_phase
        second = self._qubit_pulse_copy(first, theta_2)
        self.pulse(ch=qch, name=first, t="auto")
        self.delay_auto(revival)                  # v1: sync_all(); sync_all(us2cycles(revival)) (tProc clock)
        self.pulse(ch=qch, name=second, t=0)

    # ---- joint parity and slow-pi readout (dual rail) ----------------------------------------------------------------
    def play_joint_parity_pulse(self, stor_pair_name, qubit_no=0, second_phase=0, fast=False):
        """v1 MM_base.play_joint_parity_pulse: pi/2 on the qubit, sync, the joint-parity flux pulse (flat_top through
        custom_pulse, dataset row `stor_pair_name`, flux_low below 1800 MHz else flux_high, device.storage.ramp_sigma),
        wait the calibrated time, pi/2 at `second_phase`.
        As v1: the first pi/2 plays at t='auto' on the qubit line; the second is the first one with only its phase
        changed (v1 wrote the phase register), so fast=True plays the gn-en pi/2 twice and adds no AC-Stark phase (v1
        TODO); nothing syncs after the second pi/2."""
        ds = self.cfg.device.storage.get("_ds_storage")
        if ds is None:
            raise ValueError("ds_storage not found in cfg.device.storage._ds_storage")
        jp = ds.get_joint_parity(stor_pair_name)
        if jp is None:
            raise ValueError(f"Joint parity parameters not found for {stor_pair_name}")
        freq_bs, gain, length, wait_time = jp
        dacs = self.cfg.hw.soc.dacs
        flux_ch = dacs.flux_low.ch if freq_bs < 1800 else dacs.flux_high.ch
        qch = self._ch(self.qubit_chs)
        first = "hpi_qubit_ge_fast" if fast else "hpi_qubit_ge"
        second = self._qubit_pulse_copy(first, second_phase)
        self.pulse(ch=qch, name=first, t="auto")
        self.delay_auto()                                   # v1 sync_all()
        self.custom_pulse(self.cfg, [[freq_bs], [int(gain)], [length], [0], [flux_ch], ["flat_top"],
                                     [self.cfg.device.storage.ramp_sigma]], prefix="jp_flux_")
        self.delay_auto(float(wait_time))                   # v1 sync_all(us2cycles(wait_time)) (tProc clock)
        self.pulse(ch=qch, name=second, t=0)

    def joint_parity_active_reset(self, stor_pair_name, name="jp_reset", register_label="jp_label", second_phase=0,
                                  fast=False):
        """v1 MM_base.joint_parity_active_reset: joint parity pulse, readout, conditional ge pi, 2 us (JP_RESET_SYNC_TIME).
        One readout. Kept from v1: the readout starts with the second pi/2 (v1 measure(t='auto') on the readout line,
        whose last pulse had ended), so the readout tone overlaps that pi/2. cfg.expt.jp_sync_before_readout=True waits
        for the pi/2 to end first (not v1). The conditional pi uses the base's feedback timing (docs/labdev/port.md)."""
        q = self.cfg.expt.qubits[0]
        self.play_joint_parity_pulse(stor_pair_name, second_phase=second_phase, fast=fast)
        if self.cfg.expt.get("jp_sync_before_readout", False):
            self.delay_auto()
        self._readout(q)
        self._conditional_pi_ge(self._name(register_label), q)
        self.delay_auto(float(self.JP_RESET_SYNC_TIME))

    def slow_ge_pulse_active_reset(self, name="slow_ge_reset", register_label="base", qubit_idx=0, final_sync=False):
        """v1 MM_base.slow_ge_pulse_active_reset: a slow flat-top ge pi (device.qubit.pulses.very_slow_pi_ge, which
        flips the qubit only when the manipulate mode is empty), readout, conditional ge pi, then relax_delay
        (final_sync) or 2 us. One readout."""
        cfg = self.cfg
        q = cfg.expt.qubits[qubit_idx]
        p = cfg.device.qubit.pulses.very_slow_pi_ge
        self.custom_pulse(cfg, [[cfg.device.qubit.f_ge[q]], [p.gain[q]], [p.length[q]], [0], [self.qubit_chs[q]],
                                ["flat_top"], [p.sigma[q]]], prefix="slow_ge_reset")
        self._readout(q)
        self._conditional_pi_ge(self._name(register_label), q)
        self.delay_auto(float(cfg.device.readout.relax_delay[q]) if final_sync else self.FEEDBACK_WAIT_FIN_US)

    def man_reset(self, man_idx=1, dump_mode_idx=2, chi_dressed=True):
        """v1 man_reset: flat-top dump pulses on the flux-high line, one per qubit-state offset."""
        name = f"M{man_idx}-D{dump_mode_idx}"
        f, gain_dac, length = self.dataset.get_freq(name), self.dataset.get_gain(name), self.dataset.get_pi(name)
        iters = int(self.cfg.get("expt", {}).get("dump_reset_iter_num", 1))
        ch = self._ch(self.flux_high_ch)
        env = self._gauss_env(ch, self.cfg.device.storage.ramp_sigma, 6)
        self.delay_auto(0.1)
        for off in self.man_reset_offsets_mhz(AttrDict(self.cfg), chi_dressed):
            pname = self._name(f"mreset{man_idx}")
            self.add_pulse(ch=ch, name=pname, style="flat_top", envelope=env, freq=f + off, phase=0,
                           gain=self.g(gain_dac, ch), length=length)
            for _ in range(iters):
                # back to back on this line, as v1's sync_all() between them (only this line plays here); t="auto"
                # instead of delay_auto(0) + t=0, whose float leftover (~1e-14 us) made qick warn of a conflict
                self.pulse(ch=ch, name=pname, t="auto")
        self.delay_auto(2.0)

    def reset_and_sync(self):
        """Zero-gain const pulses with phase reset on every drive line (v1: 10 gen cycles each), then sync."""
        if not hasattr(self, "qubit_ch"):
            self.parse_config()
        lines = [(self.qubit_ch, self.f_ge), (self.man_ch, 5000.0), (self.flux_low_ch, 5000.0),
                 (self.flux_high_ch, 5000.0), (self.f0g1_ch, self.f_ge)]
        done = set()
        for c, f in lines:
            ch = self._ch(c)
            if ch is None or ch in done:
                continue
            done.add(ch)
            name = f"phrst_{ch}"
            if name not in self.pulses:       # declared once: a body may reset the phases more than once
                self.add_pulse(ch=ch, name=name, style="const", freq=f, phase=0, gain=0,
                               length=self.cycles2us(10, gen_ch=ch), phrst=1)
            self.pulse(ch=ch, name=name, t=0)
        self.delay_auto(self.cycles2us(10))

    # ---- envelope memory --------------------------------------------------------------------------------------------
    @contextmanager
    def _for_pulse(self, what: str):
        """Name the pulse an envelope is made for, so an envelope-memory overflow can say which pulse needed it."""
        prev, self._env_context = getattr(self, "_env_context", None), what
        try:
            yield
        finally:
            self._env_context = prev

    def envelope_usage(self, ch: int) -> list:
        """-> [(envelope names sharing one memory block, samples, pulses using it)] on generator `ch`, in address
        order. Envelopes declared under several names (add_preloaded_flat_top aliases) are one block."""
        blocks: dict = {}
        for name, env in self.envelopes[ch]["envs"].items():
            blocks.setdefault(env["addr"], ([], len(env["data"])))[0].append(name)
        out = []
        for addr in sorted(blocks):
            names, n = blocks[addr]
            users = [p for p, obj in self.pulses.items()
                     if obj.params.get("envelope") in names and ch in (obj.gen_chs or [])]
            out.append((names, n, users))
        return out

    def add_envelope(self, ch, name, idata=None, qdata=None):
        """qick's add_envelope, with the envelope-memory check done first and reported by pulse: the generator's
        envelopes, their sizes and the pulses that use them, and the pulse the new envelope is for. Raised while the
        program is built (before compile and before any upload)."""
        data = idata if idata is not None else qdata
        n = len(data) if data is not None else 0
        gen = self.soccfg["gens"][ch]
        used = self.envelopes[ch]["next_addr"]
        if "maxlen" in gen and used + n > gen["maxlen"]:
            lines = [f"generator {ch}: envelope memory holds {gen['maxlen']} samples "
                     f"({gen['maxlen'] / gen['samps_per_clk'] / gen['f_fabric']:.2f} us), the envelopes would need "
                     f"{used + n} ({used + n - gen['maxlen']} too many).",
                     f"  new: {name!r}, {n} samples, for {getattr(self, '_env_context', None) or 'an envelope'}",
                     "  already there:"]
            for names, size, users in self.envelope_usage(ch):
                lines.append(f"    {'/'.join(names)}: {size} samples, pulses {users or '(none yet)'}")
            raise EnvelopeMemoryError("\n".join(lines))
        super().add_envelope(ch, name, idata=idata, qdata=qdata)

    # ---- generic pulse tables ------------------------------------------------------------------------------------
    def _ramp_mult(self, ch) -> int:
        """v1 used 6-sigma ramps on gens 0, 1, 3 (sideband, flux, manipulate) and 4 elsewhere: by role here."""
        six = {self._ch(c) for c in (self.f0g1_ch, self.flux_low_ch, self.flux_high_ch, self.man_ch)}
        return 6 if ch in six else 4

    def _preload_flattop_cycles(self, ch, flat_us, sigma_us):
        s_cyc, f_cyc = self.us2cycles(sigma_us, gen_ch=ch), self.us2cycles(flat_us, gen_ch=ch)
        if s_cyc < 1:
            raise ValueError("preload_flattop ramp_sigma is shorter than one generator cycle")
        if f_cyc < 0:
            raise ValueError("preload_flattop length must be non-negative")
        return s_cyc, f_cyc

    def _preload_flattop_env(self, ch, flat_us, sigma_us) -> str:
        """One arb envelope: a 6-sigma Gaussian split around a full-scale plateau (v1 add_preloaded_flat_top). Made
        once per (line, plateau, sigma) and shared by every pulse that needs it (v1 shared it only with
        expt.dedupe_waveforms; here always)."""
        key = ("pft", ch, round(flat_us, 9), round(sigma_us, 9))
        if key in self._envs:
            return self._envs[key]
        spc = int(self.soccfg["gens"][ch]["samps_per_clk"])
        s_cyc, f_cyc = self._preload_flattop_cycles(ch, flat_us, sigma_us)
        maxv = self.soccfg.get_maxv(ch)
        n_ramp, sig = 6 * s_cyc * spc, s_cyc * spc
        ramp = _qick_gauss(mu=n_ramp / 2 - 0.5, si=sig, length=n_ramp, maxv=maxv)
        idata = np.concatenate((ramp[: n_ramp // 2], np.full(f_cyc * spc, maxv), ramp[n_ramp // 2:]))
        name = self._name(f"env_pft{ch}")
        self.add_envelope(ch=ch, name=name, idata=idata, qdata=np.zeros_like(idata))
        self._envs[key] = name
        return name

    def add_preloaded_flat_top(self, ch, name, flat_length_us, ramp_sigma_us):
        """v1 MM_base.add_preloaded_flat_top: a whole Gaussian-ramped flat top (6-sigma ramp split around a full-scale
        plateau of flat_length_us) as one envelope called `name` on gen `ch`; returns its length in generator cycles
        (6 * sigma + plateau), as v1. Play it with add_pulse(style='arb', envelope=name, ...).
        v2: the samples are made once per (line, plateau, sigma) (_preload_flattop_env, also used by custom_pulse's
        'preload_flattop' rows); a second name for the same shape is an alias of the same memory, as v1's
        dedupe_waveforms shared it. As v1, a name already on the line raises. Ramps from qick 0.2.450's gauss helper
        (docs/labdev/port.md, Known deviations)."""
        ch = self._ch(ch)
        if name in self.envelopes[ch]["envs"]:
            raise ValueError(f"waveform {name!r} is already defined on channel {ch}")
        s_cyc, f_cyc = self._preload_flattop_cycles(ch, flat_length_us, ramp_sigma_us)
        with self._for_pulse(f"add_preloaded_flat_top {name!r}"):
            env = self._preload_flattop_env(ch, flat_length_us, ramp_sigma_us)
        self.envelopes[ch]["envs"][name] = self.envelopes[ch]["envs"][env]
        return 6 * s_cyc + f_cyc

    def _opt_cont_env(self, ch, encoding, state) -> str | None:
        """v1 custom_pulse 'opt_cont' branch: the optimal-control waveform of cfg.device.optimal_control[encoding]
        [state].filename (npz: times in ns, I_q/Q_q on the qubit line, I_c/Q_c on the manipulate line), resampled
        linearly to the generator's samples, Q negated, divided by max(|I|, |Q|) and scaled to maxv * maxv_scale - 1.
        None when the waveform is all zero (v1 then skipped the row). Loaded once per (line, encoding, state) (v1
        loaded and stored a copy for every row that played it)."""
        key = ("oc", ch, encoding, state)
        if key in self._envs:
            return self._envs[key]
        import scipy as sp
        data = np.load(self.cfg.device.optimal_control[encoding][state]["filename"], allow_pickle=True)
        if ch == self._ch(self.qubit_ch):
            i, qd, tag = data["I_q"], data["Q_q"], "_q"
        elif ch == self._ch(self.man_ch):
            i, qd, tag = data["I_c"], data["Q_c"], "_m"
        else:
            raise ValueError(f"opt_cont on gen {ch}: only the qubit and manipulate lines have waveforms")
        times_us, qd = data["times"] * 1e-3, -qd
        g = self.soccfg["gens"][ch]
        maxv, spc = g["maxv"] * g["maxv_scale"] - 1, g["samps_per_clk"]
        n = int(spc * self.us2cycles(times_us[-1], gen_ch=ch))
        scale = max(np.max(np.abs(i)), np.max(np.abs(qd)))
        if scale == 0:
            self._envs[key] = None
            return None
        x = np.linspace(0, n, len(times_us))
        fi = sp.interpolate.interp1d(x, i / scale, kind="linear", fill_value=0)
        fq = sp.interpolate.interp1d(x, qd / scale, kind="linear", fill_value=0)
        name = self._name(f"{encoding}_{state}{tag}")
        self.add_envelope(ch=ch, name=name, idata=maxv * fi(np.arange(n)), qdata=maxv * fq(np.arange(n)))
        self._envs[key] = name
        return name

    # ---- optimal control from an inline I/Q table ---------------------------------------------------------------------
    def load_opt_ctrl_pulse(self, pulse_conf, IQ_table):
        """v1 MM_base.load_opt_ctrl_pulse: load an inline optimal-control waveform pair and return its envelope names
        [cavity ('..._man'), qubit ('..._qb')], for custom_pulse(..., waveform_preload=names).

        pulse_conf is a gate list whose first entry names the slot, [['optimal_control', encoding, state, [idx, ..]]]
        (what the closed loop sends); the lines are those of prepulse_creator2.optimal_control (its row 0: qubit, row 1:
        manipulate). IQ_table = {'times', 'I_c', 'Q_c', 'I_q', 'Q_q'}: times in us (not ns as in the npz files).
        As v1: each component resampled linearly onto the generator's samples over us2cycles(times[-1]) cycles, Q
        negated (DAC qdata = -Q), multiplied by maxv * maxv_scale - 1 WITHOUT normalisation (the caller normalises: the
        closed loop sends peak 1; a peak above 1 exceeds the DAC range and qick raises), and a 10 ns sync after each
        of the two loads (here delay_auto(0.01), in _initialize as v1 called it from initialize()).
        Deviations: (a) a gate entry ['opt_cont', encoding, state] (the form of a pre_sweep_pulse row, which v1's
        Wigner tomography passes here) is read as ['optimal_control', encoding, state, [0]]: v1 failed on it with an
        AttributeError (prepulse_creator2 has no 'opt_cont'); (b) IQ_table None raises a ValueError (v1: TypeError);
        (c) envelope names are unique per program ('<enc>_<state>[_<k>]_man/_qb'): v1 re-used the name and qick
        0.2.291 overwrote the entry while still taking new memory. Sample rounding is qick 0.2.450's add_envelope
        (np.round); 0.2.291's conversion was not checked here."""
        import scipy as sp
        if IQ_table is None:
            raise ValueError("load_opt_ctrl_pulse: IQ_table is None (expected {'times', 'I_c', 'Q_c', 'I_q', 'Q_q'})")
        self.IQ_table = IQ_table
        conf = [list(x) for x in pulse_conf]
        if conf[0][0] == "opt_cont":
            conf[0] = ["optimal_control", conf[0][1], conf[0][2], [0]]
        pulse_param = self.get_prepulse_creator(conf).pulse
        qb_channel, cav_channel = int(self._ch(pulse_param[4][0])), int(self._ch(pulse_param[4][1]))
        times = np.asarray(IQ_table["times"], dtype=float)
        comps = {"Ic": np.asarray(IQ_table["I_c"], dtype=float), "Qc": -np.asarray(IQ_table["Q_c"], dtype=float),
                 "Iq": np.asarray(IQ_table["I_q"], dtype=float), "Qq": -np.asarray(IQ_table["Q_q"], dtype=float)}

        def samples(ch, i, q):
            g = self.soccfg["gens"][ch]
            maxv, spc = g["maxv"] * g["maxv_scale"] - 1, g["samps_per_clk"]
            n = spc * self.us2cycles(times[-1], gen_ch=ch)
            x = np.linspace(0, n, len(times))
            t = np.arange(0, int(n))
            return (maxv * sp.interpolate.interp1d(x, i, kind="linear", fill_value=0)(t),
                    maxv * sp.interpolate.interp1d(x, q, kind="linear", fill_value=0)(t))

        encoding, state = conf[0][1], conf[0][2]
        names = []
        for ch, (i, q), tag in ((cav_channel, samples(cav_channel, comps["Ic"], comps["Qc"]), "_man"),
                                (qb_channel, samples(qb_channel, comps["Iq"], comps["Qq"]), "_qb")):
            name = f"{encoding}_{state}{tag}"
            k = 0
            while name in self.envelopes[ch]["envs"]:
                k += 1
                name = f"{encoding}_{state}_{k}{tag}"
            with self._for_pulse(f"load_opt_ctrl_pulse {encoding}/{state} ({tag[1:]} line)"):
                self.add_envelope(ch=ch, name=name, idata=i, qdata=q)
            self.delay_auto(self.CUSTOM_PULSE_SYNC)
            names.append(name)
        return names

    def custom_pulse(self, cfg=None, pulse_data=None, advance_qubit_phase: float = 0, sync_zero_const: bool = True,
                     waveform_preload=None, prefix: str = "pre"):
        """Play a pulse table [[freq MHz], [gain DAC], [length us], [phase deg], [gen], [shape], [sigma us]] in order,
        each pulse 10 ns after the previous one ends (v1 timing: sync before arb/flat-top pulses and after every pulse,
        none after an opt_cont pulse on the qubit line). The caller's table is not modified (v1 mutated its phases).

        waveform_preload (v1): the envelope names returned by load_opt_ctrl_pulse. Then every row must be an
        ['opt_cont', ...] row and there must be as many names as rows (else ValueError, as v1); a row on the qubit line
        plays the name ending in '_qb', one on the manipulate line the name ending in '_man', as arb pulses with the
        row's frequency, phase and gain, without a sync before (as v1) and with none after the qubit row. A row on
        another line raises (v1: NameError or the previous row's waveform)."""
        if pulse_data is None:
            return None
        rows = [list(r) for r in pulse_data]
        rows[3] = [float(x) + advance_qubit_phase for x in rows[3]]
        if waveform_preload is not None:
            if len(waveform_preload) != len(rows[0]):
                raise ValueError("Waveform preload length does not match pulse data length")
            if not all(isinstance(x, (list, tuple)) and x and x[0] == "opt_cont" for x in rows[5]):
                raise ValueError("Waveform preload must be of kind 'opt_cont'")
        gap = self.CUSTOM_PULSE_SYNC
        for j in range(len(rows[0])):
            freq, gain_dac, length, phase = float(rows[0][j]), rows[1][j], float(rows[2][j]), float(rows[3][j])
            ch, shape, sigma = self._ch(rows[4][j]), rows[5][j], float(rows[6][j])
            if ch is None:
                self._unmapped(f"gen {rows[4][j]}")
            ch = int(ch)
            sync_after = True
            name = self._name(f"{prefix}{ch}")
            ctx = self._for_pulse(f"pulse {name!r} (custom_pulse row {j}, {shape}, gen {ch})")
            if waveform_preload is not None:
                if ch == self._ch(self.qubit_ch):
                    env = [w for w in waveform_preload if w.endswith("_qb")]
                    sync_after = False
                    which = "qubit"
                elif ch == self._ch(self.man_ch):
                    env = [w for w in waveform_preload if w.endswith("_man")]
                    which = "manipulation"
                else:
                    raise ValueError(f"waveform_preload: row {j} is on gen {ch}, neither the qubit nor the "
                                     "manipulate line")
                if not env:
                    raise ValueError(f"No waveform found for {which} channel in waveform_preload")
                self.add_pulse(ch=ch, name=name, style="arb", envelope=env[0], freq=freq, phase=phase,
                               gain=self.g(gain_dac, ch))
                self.pulse(ch=ch, name=name, t=0)
            elif isinstance(shape, (list, tuple)) and shape and shape[0] == "opt_cont":
                with ctx:
                    env = self._opt_cont_env(ch, shape[1], shape[2])
                if env is None:
                    continue
                self.add_pulse(ch=ch, name=name, style="arb", envelope=env, freq=freq, phase=phase, gain=self.g(gain_dac, ch))
                self.pulse(ch=ch, name=name, t=0)
                sync_after = ch != self._ch(self.qubit_ch)
            elif shape in GAUSS:
                with ctx:
                    env = self._gauss_env(ch, sigma, 4)
                self.delay_auto(gap)
                self.add_pulse(ch=ch, name=name, style="arb", envelope=env, freq=freq, phase=phase, gain=self.g(gain_dac, ch))
                self.pulse(ch=ch, name=name, t=0)
            elif shape in FLAT_TOP:
                with ctx:
                    env = self._gauss_env(ch, sigma, self._ramp_mult(ch))
                self.delay_auto(gap)
                self.add_pulse(ch=ch, name=name, style="flat_top", envelope=env, freq=freq, phase=phase,
                               gain=self.g(gain_dac, ch), length=length)
                self.pulse(ch=ch, name=name, t=0)
            elif shape == "preload_flattop":
                with ctx:
                    env = self._preload_flattop_env(ch, length, sigma)
                self.delay_auto(gap)
                self.add_pulse(ch=ch, name=name, style="arb", envelope=env, freq=freq, phase=phase, gain=self.g(gain_dac, ch))
                self.pulse(ch=ch, name=name, t=0)
            elif sync_zero_const and float(gain_dac) == 0:
                self.delay_auto(length)
            else:
                self.add_pulse(ch=ch, name=name, style="const", freq=freq, phase=phase, gain=self.g(gain_dac, ch), length=length)
                self.pulse(ch=ch, name=name, t=0)
            if sync_after:
                self.delay_auto(gap)

    # ---- gate tables with the preloaded waveforms (v1 MM_base / MM_rb_base) ------------------------------------------
    # v1 translated the table's gen number by role, not by index (so on BF5 a row on gen 3, the manipulate line, played
    # on flux_high, gen 1; a row on gen 4 on the manipulate line)
    PRELOADED_LINES = {1: "flux_low_ch", 2: "qubit_ch", 3: "flux_high_ch", 6: "storage_ch", 0: "f0g1_ch", 4: "man_ch"}

    def custom_pulse_with_preloaded_wfm(self, cfg, pulse_data, advance_qubit_phase=None, sync_zero_const=False,
                                        prefix="pre", same_storage=False, same_qubit_pulse=False, storage_no=1):
        """v1 MM_base / MM_rb_base.custom_pulse_with_preloaded_wfm, with expt.preloaded_pulses and use_arb_waveform off
        (their defaults in experiment_config.yml). Each row of the table, in order:
          * the gen number is translated by role as v1 (PRELOADED_LINES: 0 sideband, 1 flux_low, 2 qubit, 3 flux_high,
            4 manipulate, 6 storage_in);
          * gauss rows on the qubit line play the preloaded ge pi envelope (pi_ge sigma, 4 sigma: the envelope of
            'pi_qubit_ge', shared) with the row's frequency, phase and gain: the row's sigma is ignored, as v1 (an ef pi
            or a hpi plays with the pi_ge sigma);
          * flat_top rows on the flux lines play the preloaded 6-sigma ramp of device.manipulate.ramp_sigma (v1
            pi_m1si_low / pi_m1si_high; the row's sigma is ignored, as v1) with the row's length;
          * any other row is a const pulse of the row's length, frequency, phase and gain (a 'preload_flattop' row too,
            as v1); with sync_zero_const (default False, as v1) a zero-gain const row is a wait instead;
          * no sync before a pulse; each plays at the reference time and is followed by a 10 ns sync (v1 t='auto' after
            sync_all, then sync_all(10 ns)).
        advance_qubit_phase, same_storage, same_qubit_pulse and storage_no are accepted and unused, as v1 with
        preloaded_pulses off.
        Deviations (where v1 failed): flat_top rows on the sideband line ask v1 for a 'pi_f0g1' envelope that no v1
        code adds (KeyError), so the default gate-based prepulse with an f0-g1 or 'man' row could not run on v1; here
        they, flat_top rows on the qubit or manipulate lines (v1: no envelope) and gauss rows off the qubit line (v1:
        KeyError) play custom_pulse's envelope for the row (row sigma; 4 sigma for gauss, _ramp_mult for flat_top).
        An opt_cont row raises (v1 played a zero-length const). A row gen that is a list is read as its first element
        (v1 kept the previous row's line, or failed on the first row); an unknown gen number raises.
        expt.preloaded_pulses / use_arb_waveform = True raise NotImplementedError: v1's register reuse needs
        MM_rb_base.initialize_pulse_registers, which sets up the 'pi_f0g1' / 'pi_f0g1_arb' / 'pi_m1s<n>_arb'
        envelopes that no v1 code adds, so v1 failed there too. A missing flag counts as False (v1: AttributeError).
        """
        if pulse_data is None:
            return None
        e = self.cfg.get("expt", {})
        for flag in ("preloaded_pulses", "use_arb_waveform"):
            if e.get(flag, False):
                raise NotImplementedError(f"custom_pulse_with_preloaded_wfm with expt.{flag}=True: v1 replays "
                                          "registers set by MM_rb_base.initialize_pulse_registers with envelopes no v1 "
                                          "code adds ('pi_f0g1', 'pi_f0g1_arb', 'pi_m1s<n>_arb'); not ported")
        rows = [list(r) for r in pulse_data]
        gap = self.CUSTOM_PULSE_SYNC
        qch = self._ch(self.qubit_ch)
        flux = {self._ch(self.flux_low_ch), self._ch(self.flux_high_ch)}
        for j in range(len(rows[0])):
            code = self._ch(rows[4][j])
            role = self.PRELOADED_LINES.get(int(code)) if code is not None else None
            if role is None:
                raise ValueError(f"custom_pulse_with_preloaded_wfm: row {j} gen {rows[4][j]!r} is not one of v1's line "
                                 f"numbers {sorted(self.PRELOADED_LINES)}")
            ch = self._ch(getattr(self, role))
            if ch is None:
                self._unmapped(role.replace("_ch", ""))
            ch = int(ch)
            freq, gain_dac, length, phase = float(rows[0][j]), rows[1][j], float(rows[2][j]), float(rows[3][j])
            shape, sigma = rows[5][j], float(rows[6][j])
            name = self._name(f"{prefix}{ch}")
            common = dict(ch=ch, name=name, freq=freq, phase=phase, gain=self.g(gain_dac, ch))
            with self._for_pulse(f"pulse {name!r} (custom_pulse_with_preloaded_wfm row {j}, {shape}, gen {ch})"):
                if isinstance(shape, (list, tuple)):
                    raise ValueError(f"custom_pulse_with_preloaded_wfm: row {j} is {shape}; v1 played it as a "
                                     "zero-length const pulse (failed). Use custom_pulse")
                if shape in GAUSS:
                    env = self._gauss_env(ch, self.pi_ge_sigma_us if ch == qch else sigma, 4)
                    self.add_pulse(style="arb", envelope=env, **common)
                elif shape in FLAT_TOP:
                    if ch in flux:
                        env = self._gauss_env(ch, float(self.cfg.device.manipulate.ramp_sigma), 6)
                    else:
                        env = self._gauss_env(ch, sigma, self._ramp_mult(ch))
                    self.add_pulse(style="flat_top", envelope=env, length=length, **common)
                elif sync_zero_const and float(gain_dac) == 0:
                    self.delay_auto(length + gap)
                    continue
                else:
                    self.add_pulse(style="const", length=length, **common)
            self.pulse(ch=ch, name=name, t=0)
            self.delay_auto(gap)

    # ---- long constant-amplitude pulses (arb rise + const chunks + arb fall) -----------------------------------------
    # qick's const and flat_top lengths are one 16-bit field (< 2**16 generator cycles, 164 us at 399.36 MHz) and an
    # arb pulse is at most one envelope (65536 samples = 10.3 us on gens 0-7, 16384 on gen 8): a long drive is a
    # Gaussian rise, back-to-back const pulses of at most LONG_PULSE_MAX_CHUNK_CYCLES, and a Gaussian fall, as v1.
    LONG_PULSE_MAX_CHUNK_CYCLES = 65000  # margin below 2**16

    def register_long_pulse(self, ch, freq_MHz, gain, rise_time_us, name="long_pulse"):
        """v1 MM_base.register_long_pulse: declare the rise and fall of a long drive on gen `ch` and return the handle
        for play_long_pulse(_rise/_const/_fall).
        As v1: sigma = rise_time_us / 2 in whole generator cycles (>= 1, else ValueError; v1 assert); the rise and
        fall are the two halves of a 4-sigma Gaussian (qick's gauss helper at maxv), arb pulses at `gain` (DAC); the
        const middle plays at gain // 2 (v1's flat_top scaling: same DAC registers as v1); phase 0.
        Handle keys as v1: ch, freq_reg (now MHz, as the base's other *_reg names), gain_arb, gain_const (DAC units),
        rise_name, fall_name (declared pulse names, '<name>_rise' / '<name>_fall'), rise_time_us, sigma_us; plus name.
        v2: the two half envelopes are made once per (line, sigma) and shared by every long pulse with that rise
        time (v1 stored them again per handle). A name already registered raises (v1 overwrote it)."""
        ch = self._ch(ch)
        if ch is None:
            self._unmapped("long pulse")
        ch = int(ch)
        sigma_us = rise_time_us / 2.0
        sigma_cyc = self.us2cycles(sigma_us, gen_ch=ch)
        if sigma_cyc < 1:
            raise ValueError(f"rise_time too small: sigma={sigma_cyc} fabric cycles (need >= 1)")
        rise_name, fall_name = f"{name}_rise", f"{name}_fall"
        if rise_name in self.pulses or fall_name in self.pulses:
            raise ValueError(f"long pulse {name!r} is already registered")
        key = ("lp", ch, sigma_cyc)
        if key not in self._envs:
            spc = int(self.soccfg["gens"][ch]["samps_per_clk"])
            n, sig = 4 * sigma_cyc * spc, sigma_cyc * spc
            g = _qick_gauss(mu=n / 2 - 0.5, si=sig, length=n, maxv=self.soccfg.get_maxv(ch))
            envs = []
            for part, data in (("rise", g[: n // 2]), ("fall", g[n // 2:])):
                env = self._name(f"env_lp{part}{ch}")
                with self._for_pulse(f"long pulse {name!r} {part}"):
                    self.add_envelope(ch=ch, name=env, idata=data, qdata=np.zeros_like(data))
                envs.append(env)
            self._envs[key] = tuple(envs)
        for pname, env in zip((rise_name, fall_name), self._envs[key]):
            self.add_pulse(ch=ch, name=pname, style="arb", envelope=env, freq=float(freq_MHz), phase=0,
                           gain=self.g(int(gain), ch))
        return AttrDict({"ch": ch, "freq_reg": float(freq_MHz), "gain_arb": int(gain), "gain_const": int(gain) // 2,
                         "rise_name": rise_name, "fall_name": fall_name, "rise_time_us": float(rise_time_us),
                         "sigma_us": float(sigma_us), "name": name})

    def _long_pulse_chunk_cycles(self, handle, total_us):
        """v1: total_us in generator cycles, split into near-equal chunks of at most LONG_PULSE_MAX_CHUNK_CYCLES (the
        last takes the remainder). ValueError (v1: assert) for a chunk under 3 cycles or past 2**16."""
        cyc_total = int(self.us2cycles(total_us, gen_ch=handle.ch))
        if cyc_total <= 0:
            return []
        n = max(1, int(np.ceil(cyc_total / self.LONG_PULSE_MAX_CHUNK_CYCLES)))
        base = cyc_total // n
        chunks = [base] * (n - 1) + [base + cyc_total - base * n]
        if min(chunks) < 3:
            raise ValueError(f"per-chunk const length ({min(chunks)} cycles) below QICK minimum of 3")
        if max(chunks) >= 2 ** 16:
            raise ValueError(f"per-chunk const length ({max(chunks)} cycles) exceeds 16-bit limit")
        return chunks

    def play_long_pulse_rise(self, handle):
        """v1: the Gaussian rise (0 -> peak, 2 sigma), at t='auto' on its line (after its last pulse)."""
        self.pulse(ch=handle.ch, name=handle.rise_name, t="auto")

    def play_long_pulse_const(self, handle, total_us):
        """v1: back-to-back const pulses (t='auto') of total_us in all, at gain_const, phase 0. One declared pulse per
        distinct chunk length (at most two per total)."""
        for cyc in self._long_pulse_chunk_cycles(handle, total_us):
            pname = f"{handle.name}_const{cyc}"
            if pname not in self.pulses:
                self.add_pulse(ch=handle.ch, name=pname, style="const", freq=handle.freq_reg, phase=0,
                               gain=self.g(handle.gain_const, handle.ch), length=self.cycles2us(cyc, gen_ch=handle.ch))
            self.pulse(ch=handle.ch, name=pname, t="auto")

    def play_long_pulse_fall(self, handle):
        """v1: the Gaussian fall (peak -> 0, 2 sigma), at t='auto' on its line."""
        self.pulse(ch=handle.ch, name=handle.fall_name, t="auto")

    def play_long_pulse(self, handle, total_flat_us):
        """v1: rise + const(total_flat_us) + fall, back to back."""
        self.play_long_pulse_rise(handle)
        self.play_long_pulse_const(handle, total_flat_us)
        self.play_long_pulse_fall(handle)

    # ---- acquisition in the v1 shapes ------------------------------------------------------------------------------
    def acquire_iq(self, soc, rounds: int | None = None, progress: bool = False):
        """-> (avgi, avgq): per readout channel, arrays (n_reads, *loop_dims), normalised by the readout length (v1:
        avgi[ch][read][...]). The last read is the measurement after any active-reset lanes, as in v1."""
        rounds = int(rounds if rounds is not None else self.cfg.expt.get("rounds", 1))
        d = self.acquire(soc, rounds=rounds, progress=progress)
        return [x[..., 0] for x in d], [x[..., 1] for x in d]

    def collect_shots(self, ro: int = 0):
        """Per-shot I and Q of every read, normalised by the readout length: arrays (*loops incl. reps, n_reads)."""
        raw = self.get_raw()[ro].astype(float) / self.readout_lengths_adc[0]
        return raw[..., 0], raw[..., 1]
