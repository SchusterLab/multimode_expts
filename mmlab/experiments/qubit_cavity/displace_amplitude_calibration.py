"""Displacement amplitude calibration on tProc v2. v1: experiments/qubit_cavity/displace_amplitude_calibration.py
(analyze, display and save_data inherited).

Ported: DisplaceCalibrationProgram, DisplaceCalibrationExperiment. One program per displacement gain (a Python loop
in acquire(): gain_start + gain_step * k for k < gain_expts, DAC units), as v1.

Sequence per shot (as v1): ge pi/2 (hpi_ge sigma and gain, f_ge, phase 0), 50 ns; repeat_time x [displacement D(+a)
(phase 0, gain amp_placeholder), wait tp, D(-a r) (phase 180, gain int(amp_placeholder * r)), sync, D(-a r), wait tp,
D(+a) (phase 0), 50 ns]; ge pi/2 (phase 0 for check_type 'X', else -90 deg), 50 ns, readout, relax_delay. The
displacements are 4-sigma Gaussians on the manipulate line (v1: man_chs[0]) at device.manipulate.f_ge[0]
(cavity_name 0) or f_ge[1] (any other cavity_name), as v1.

Units as v1:
  * expt.displace_sigma is in manipulate-generator cycles (v1 passed it straight to add_gauss): sigma =
    displace_sigma / 399.36 MHz (gen 3 runs at 399.36 MHz on both images).
  * expt.tp is in v1 tProc cycles (v1 sync_all(tp)): tp / 430.08 MHz.
  * r = cos(2 pi chi / 4 (2 tp + 3 * 4 sigma)) / cos(2 pi chi / 4 * 4 sigma), chi = expt.guessed_chi.

v1 behaviour kept although it looks wrong (flag to change it):
  * v1 converted the displacement length 4 * displace_sigma (generator cycles) to us with cycles2us (the tProc clock,
    430.08 MHz) when it computed r, so r used a pulse 7.1% shorter than the one played. The port computes r as v1 unless
    `expt.disp_cal_v1_ratio_clock=False` (then the played length, generator clock). Fix on `main` first.

Other deviations from v1:
  * v1 was a plain AveragerProgram (no phase reset, only the readout and qubit lines declared); here the base
    declares every line (MM_base_initialize) and the readout is the base's (readout length without v1's +1 ADC cycle).
  * v1's 200-cycle sync after initialize is 200 / 430.08 MHz; waits are in us (v1 tProc grid 2.325 ns, v2 2.504 ns).
  * A gain above 32766 DAC units (amp_placeholder or amp_placeholder * r) raises (v1 wrote it to the register).
  * v1's acquire() expanded scalar cfg entries into per-qubit lists; done here too.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.qubit_cavity.displace_amplitude_calibration import DisplaceCalibrationExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 sync_all(200)
MAX_GAIN = 32766


def _check_gain(g, what):
    if abs(int(g)) > MAX_GAIN:
        raise ValueError(f"{what} = {int(g)} DAC units is above {MAX_GAIN} (v1 wrote it to the register)")
    return int(g)


def displace_ratio(chi, tp_us, disp_len_us):
    """v1's gain ratio of the return displacements."""
    return (np.cos(np.pi * 2 * chi / 4 * (2 * tp_us + 3 * disp_len_us))
            / np.cos(np.pi * 2 * chi / 4 * disp_len_us))


class DisplaceCalibrationProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        self.MM_base_initialize()
        q = self.qubits[0]
        qch, mch = self._ch(self.qubit_chs), self._ch(self.man_ch)
        if mch is None:
            self._unmapped("manipulate_in")
        p = cfg.device.qubit.pulses
        hpi_env = self._gauss_env(qch, float(p.hpi_ge.sigma[q]), 4)
        hpi_gain = self.g(p.hpi_ge.gain[q], qch)
        f_ge = float(cfg.device.qubit.f_ge[q])
        self.add_pulse(ch=qch, name="hpi_init", style="arb", envelope=hpi_env, freq=f_ge, phase=0, gain=hpi_gain)
        post_phase = 0.0 if e.check_type == "X" else -90.0
        self.add_pulse(ch=qch, name="hpi_post", style="arb", envelope=hpi_env, freq=f_ge, phase=post_phase % 360,
                       gain=hpi_gain)

        f_cav = float(cfg.device.manipulate.f_ge[0 if e.cavity_name == 0 else 1])
        self.displace_sigma_us = self.cycles2us(int(e.displace_sigma), gen_ch=mch)     # v1: generator cycles
        self.tp_us = int(e.tp) / HW.V1_TPROC_MHZ                                       # v1: tProc cycles
        disp_len_v1 = int(e.displace_sigma) * 4 / HW.V1_TPROC_MHZ                       # v1 cycles2us (tProc clock)
        disp_len = 4 * self.displace_sigma_us
        use_v1 = e.get("disp_cal_v1_ratio_clock", True)
        self.ratio = float(displace_ratio(float(e.guessed_chi), self.tp_us, disp_len_v1 if use_v1 else disp_len))
        amp = _check_gain(e.amp_placeholder, "amp_placeholder")
        amp_back = _check_gain(int(e.amp_placeholder * self.ratio), "int(amp_placeholder * ratio)")
        env = self._gauss_env(mch, self.displace_sigma_us, 4)
        self.add_pulse(ch=mch, name="disp_out", style="arb", envelope=env, freq=f_cav, phase=0, gain=self.g(amp, mch))
        self.add_pulse(ch=mch, name="disp_back", style="arb", envelope=env, freq=f_cav, phase=180,
                       gain=self.g(amp_back, mch))
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        qch, mch = self._ch(self.qubit_chs), self._ch(self.man_ch)
        self.pulse(ch=qch, name="hpi_init", t=0)
        self.delay_auto(0.05)
        for _ in range(int(e.repeat_time)):
            self.pulse(ch=mch, name="disp_out", t=0)
            self.delay_auto(self.tp_us)
            self.pulse(ch=mch, name="disp_back", t=0)
            self.delay_auto()
            self.pulse(ch=mch, name="disp_back", t=0)
            self.delay_auto(self.tp_us)
            self.pulse(ch=mch, name="disp_out", t=0)
            self.delay_auto(0.05)
        self.pulse(ch=qch, name="hpi_post", t=0)
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class DisplaceCalibrationExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        amp_list = e["gain_start"] + e["gain_step"] * np.arange(e["gain_expts"])
        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        for amp in tqdm(amp_list, disable=not progress):
            e.amp_placeholder = int(amp)
            prog = DisplaceCalibrationProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            avgi, avgq = avgi[0][0], avgq[0][0]
            data["xpts"].append(amp)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data
