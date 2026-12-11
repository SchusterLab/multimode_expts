"""ECD prepulse + qubit spectroscopy on tProc v2. v1: experiments/qubit_cavity/ecd.py (analyze, display, save_data
inherited).

Ported: ECDProgram, ECDExperiment. Not ported: PulseProbeVoltSweepSpectroscopyExperiment (v1 builds a
PulseProbeSpectroscopyProgram that ecd.py does not define or import, and sets a DC source handed in by the caller;
the station has no such source).

Sweep: the probe frequency, `start` + `step` * k for k < `expts` (MHz), one hardware loop inside reps (v1 order).

Sequence per shot (as v1): phase reset (base reset_and_sync); [qubit_ge: ge pi]; [qubit_ef: ef pi]; [f0g1_cavity > 0:
ge pi, ef pi, f0-g1 flat_top]; sync; a zero-gain const pulse of `man_delay` manipulate-generator cycles on the
manipulate line (it delays the cavity pulses after the qubit pulses); [ECD_pulse: the ECD segments, below]; sync; the
probe (flat_top, Gaussian ramps of `sigma` us, 4 sigma, plateau `length` us, gain `gain`, phase 0); 50 ns (or, with
`wait_qubit`, device.qubit.cycles_add_to_R v1 tProc cycles); readout; relax_delay.

ECD segments (file `pulse_fname` + '.npy': two arrays, cavity then qubit, rows [complex amplitude in DAC units,
sigma in ns]). For each segment, as v1: skip it when the cavity sigma is 0 cycles; else
  * qubit off, cavity off: zero-gain const pulses of the qubit and cavity sigma on the two lines;
  * qubit on, cavity off: a Gaussian on the qubit line (sigma, 4 sigma long, f_ge, phase arg(amp) deg, gain
    int(|amp|)) and a zero-gain const of the cavity sigma on the manipulate line;
  * qubit off, cavity on: a zero-gain const of the qubit sigma on the qubit line and a Gaussian on the manipulate line
    (device.manipulate.f_ge[cavity_name]);
  * both on: nothing (v1 has no branch for it; kept).
Every segment pulse plays at t='auto' (right after the previous pulse on its own line; v1 setup_and_pulse, same
semantics on v2), with no sync between segments, so the two lines run independently, as v1. Note (v1, kept): a
Gaussian lasts 4 sigma while the zero-gain partner lasts 1 sigma, so the lines drift apart.

v1 behaviour kept although it looks wrong (flag to change it):
  * v1 converted the segment sigmas with us2cycles(t) without gen_ch (tProc cycles, 430.08 MHz) and wrote them to the
    generators (399.36 MHz): the played sigmas and zero-gain lengths were round(t * 430.08) / 399.36 us, 7.7% long.
    Same for the f0-g1 ramp sigma. The port plays v1's lengths unless `expt.ecd_v1_length_clock=False` (then the file's
    sigmas). Fix on `main` first.

Other deviations from v1:
  * v1 read device.QM.pulses.f0g1 in initialize() whatever f0g1_cavity was; the BF5 config has no device.QM, so v1
    always failed there. The port reads it only for f0g1_cavity > 0 and raises a ValueError naming it when it is missing.
  * `wait_qubit` reads device.qubit.cycles_add_to_R, which the BF5 config does not have: ValueError (v1:
    AttributeError). When set, it is counted in v1 tProc cycles.
  * normalize=True raises NotImplementedError (v1 normalize_calib runs v1 programs); experiment_config.yml sets it True.
  * The phase reset does not reach storage_in (no port on the v2 image, see mmlab/hw.py).
  * A zero-length zero-gain segment pulse (sigma under half a cycle) is not played (it lasts nothing).
  * v1 printed each cavity segment's amplitude and sigma; the port does not.
  * v1 declared only the readout and qubit generators; the base declares every line.
  * v1's 200-cycle sync after initialize is 200 / 430.08 MHz.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.qubit_cavity.ecd import ECDExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 synci(200)


def v1_cycles(t_us: float) -> int:
    """v1 us2cycles(t) without gen_ch: tProc cycles, rounded."""
    return int(np.round(float(t_us) * HW.V1_TPROC_MHZ))


def load_ecd_file(fname: str):
    """The two arrays of an ECD pulse file (`fname` + '.npy'): cavity rows, then qubit rows."""
    with open(str(fname) + ".npy", "rb") as f:
        cav = np.load(f)
        qub = np.load(f)
    return cav, qub


def require_qm_f0g1(cfg):
    qm = cfg.device.get("QM")
    if qm is None or "pulses" not in qm or "f0g1" not in qm.pulses:
        raise ValueError("f0g1_cavity > 0 needs device.QM.pulses.f0g1 (freq, length, gain, sigma), which this config "
                         "does not have (v1 read it in every run and failed without it)")
    return qm.pulses.f0g1


class ECDSegments:
    """Plays v1's ECD segment list on a MMProgramV2 (shared by ECDProgram and ECDReadSpecProgram)."""

    def __init__(self, prog, qch, mch, f_q, f_cav, v1_clock=True):
        self.p, self.qch, self.mch, self.f_q, self.f_cav, self.v1_clock = prog, qch, mch, f_q, f_cav, v1_clock

    def length_us(self, t_us: float, ch: int) -> float:
        """A segment sigma (us, from the file) as played on gen `ch`: v1's tProc cycles on the generator, or t_us."""
        if self.v1_clock:
            return self.p.cycles2us(v1_cycles(t_us), gen_ch=ch)
        return float(t_us)

    def wait(self, ch, f, t_us):
        L = self.length_us(t_us, ch)
        if self.p.us2cycles(L, gen_ch=ch) < 1:
            return None
        name = self.p._name(f"ecd_wait{ch}")
        self.p.add_pulse(ch=ch, name=name, style="const", freq=f, phase=0, gain=0, length=L)
        self.p.pulse(ch=ch, name=name, t="auto")
        return name

    def gauss(self, ch, f, t_us, amp):
        env = self.p._gauss_env(ch, self.length_us(t_us, ch), 4)
        name = self.p._name(f"ecd_g{ch}")
        self.p.add_pulse(ch=ch, name=name, style="arb", envelope=env, freq=f,
                         phase=float(np.angle(amp) / np.pi * 180) % 360, gain=self.p.g(int(np.abs(amp)), ch))
        self.p.pulse(ch=ch, name=name, t="auto")
        return name

    def play(self, cav, qub, gauss_allowed=True, sync_each=False):
        for idx, cav_arr in enumerate(cav):
            qub_arr = qub[idx]
            amp_c, s_c = cav_arr[0], float(np.real(cav_arr[1])) * 1e-3
            amp_q, s_q = qub_arr[0], float(np.real(qub_arr[1])) * 1e-3
            if abs(v1_cycles(s_c)) < 1:                                  # v1: zero-length segment
                continue
            c_on, q_on = int(np.abs(amp_c)) != 0, int(np.abs(amp_q)) != 0
            if (c_on or q_on) and not gauss_allowed:
                raise NotImplementedError(
                    f"ECD segment {idx} drives the {'cavity' if c_on else 'qubit'}: v1 ECDReadSpec builds it with "
                    "add_gauss_ecd_specific1, which nothing defines (v1 failed here too)")
            if not c_on and not q_on:
                self.wait(self.qch, self.f_q, s_q)
                self.wait(self.mch, self.f_cav, s_c)
            elif q_on and not c_on:
                self.gauss(self.qch, self.f_q, s_q, amp_q)
                self.wait(self.mch, self.f_cav, s_c)
            elif c_on and not q_on:
                self.wait(self.qch, self.f_q, s_q)
                self.gauss(self.mch, self.f_cav, s_c, amp_c)
            if sync_each:
                self.p.delay_auto()


class ECDProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if "qubits" not in e:
            e.qubits = [e.qubit]
        self.MM_base_initialize()
        q = self.qubits[0]
        qch, mch, sch = self._ch(self.qubit_chs), self._ch(self.man_ch), self._ch(self.f0g1_ch)
        if mch is None:
            self._unmapped("manipulate_in")
        v1_clock = e.get("ecd_v1_length_clock", True)
        self.f_cav = float(cfg.device.manipulate.f_ge[e.cavity_name])
        self.add_loop("freq", int(e.expts))
        self.add_pulse(ch=qch, name="probe", style="flat_top", envelope=self._gauss_env(qch, float(e.sigma), 4),
                       freq=QickSweep1D("freq", e.start, e.start + e.step * (e.expts - 1)), phase=0,
                       gain=self.g(e.gain, qch), length=float(e.length))
        if e.f0g1_cavity > 0:
            f = require_qm_f0g1(cfg)
            k = int(e.f0g1_cavity) - 1
            s = float(f.sigma[0] if isinstance(f.sigma, (list, tuple)) else f.sigma)
            s_us = self.cycles2us(v1_cycles(s), gen_ch=sch) if v1_clock else s
            self.add_pulse(ch=sch, name="f0g1", style="flat_top", envelope=self._gauss_env(sch, s_us, 4),
                           freq=float(f.freq[k]), phase=0, gain=self.g(f.gain[k], sch), length=float(f.length[k]))
        self.man_delay_us = self.cycles2us(int(e.man_delay), gen_ch=mch)          # v1: manipulate-generator cycles
        if self.man_delay_us > 0:
            self.add_pulse(ch=mch, name="man_delay", style="const", freq=self.f_cav, phase=0, gain=0,
                           length=self.man_delay_us)
        self.segments = None
        if e.ECD_pulse:
            self.segments = load_ecd_file(e.pulse_fname)
        self.ecd = ECDSegments(self, qch, mch, float(cfg.device.qubit.f_ge[q]), self.f_cav, v1_clock)
        self.wait_after_us = 0.05
        if e.wait_qubit:
            c = cfg.device.qubit.get("cycles_add_to_R")
            if c is None:
                raise ValueError("wait_qubit: device.qubit.cycles_add_to_R is not in the config (v1 failed here too)")
            self.wait_after_us = int(c[q] if isinstance(c, (list, tuple)) else c) / HW.V1_TPROC_MHZ
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        qch, mch = self._ch(self.qubit_chs), self._ch(self.man_ch)
        self.reset_and_sync()
        if e.qubit_ge:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto()
        if e.qubit_ef:
            self.pulse(ch=qch, name="pi_qubit_ef", t=0)
            self.delay_auto()
        if e.f0g1_cavity > 0:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto()
            self.pulse(ch=qch, name="pi_qubit_ef", t=0)
            self.delay_auto()
            self.pulse(ch=self._ch(self.f0g1_ch), name="f0g1", t=0)
            self.delay_auto()
        self.delay_auto()
        if self.man_delay_us > 0:
            self.pulse(ch=mch, name="man_delay", t="auto")
        if self.segments is not None:
            self.ecd.play(*self.segments)
        self.delay_auto()
        self.pulse(ch=qch, name="probe", t=0)
        self.delay_auto(self.wait_after_us)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class ECDExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        if e.get("normalize"):
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        prog = ECDProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.qspec = self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][0], avgq[0][0]
        xpts = e.start + e.step * np.arange(e.expts)
        self.data = dict(xpts=xpts, avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq),
                         phases=np.angle(avgi + 1j * avgq))
        return self.data
