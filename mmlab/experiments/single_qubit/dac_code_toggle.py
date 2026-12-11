"""DAC code-toggle test of the small-level drive floor on the qubit line, on tProc v2. v1:
experiments/single_qubit/dac_code_toggle.py (build_envelope, analyze and display inherited / reused).

Ported: DacCodeToggleProgram, DacCodeToggleExperiment. As v1, one program per waveform of cfg.expt.waveforms; each
plays on the qubit line: 'zero' nothing, 'pi' the calibrated pi_ge Gaussian (product mode, f_ge), any other kind the
envelope of v1's build_envelope (with the v2 generator's fs and samples per clock: 6389.76 Msps, 16, as v1) played
with outsel='input' (no DDS: the envelope samples are the DAC codes) and gain register 32767; then measure_wrapper.
As v1 the program does not call MM_base_initialize (the envelope needs most of the qubit envelope memory): it declares
the readout, the qubit line and its own pulses only.

Gain register 32767: qick 0.2.450 takes gains as a fraction of maxv = 32766 and refuses more than 1, so the port
declares the pulse at full scale and then writes 32767 into its waveform's gain field (`_set_gain_register`), so that
the envelope value 4k + 1 gives the 14-bit code k exactly, as the v1 docstring requires.
Deviations: the readout window is the base's (v1: one ADC cycle longer). xpts: none, as v1 (avgi/avgq per waveform).
"""
from __future__ import annotations

import numpy as np

from experiments.single_qubit.dac_code_toggle import GAIN_INPUT, build_envelope
from experiments.single_qubit.dac_code_toggle import DacCodeToggleExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.hw import V1_TPROC_MHZ


def _set_gain_register(prog, pulse_name: str, gainreg: int):
    """Write a raw gain register value into every waveform of a declared (unswept) pulse."""
    for w in prog.pulses[pulse_name].waveforms:
        wave = w if not isinstance(w, str) else prog._get_wave(w)
        wave.gain = int(gainreg)


class DacCodeToggleProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.parse_config()
        q = self.qubits[0]
        soc, dev = cfg.hw.soc, cfg.device
        self.res_ch, self.adc_ch = self._ch(self.res_chs[q]), self._ch(self.adc_chs[q])
        qch = self.qch = self._ch(self.qubit_chs[q])
        self.declare_gen(ch=self.res_ch, nqz=soc.dacs.readout.nyquist[q])
        self.declare_readout(ch=self.adc_ch, length=self.readout_length_us[q])
        self.add_readoutconfig(ch=self.adc_ch, name="readout_cfg", freq=self.f_res_reg[q], gen_ch=self.res_ch)
        self.declare_gen(ch=qch, nqz=self._ch(soc.dacs.qubit.nyquist))
        self.add_pulse(ch=self.res_ch, name="readout", ro_ch=self.adc_ch, style="const", freq=self.f_res_reg[q],
                       phase=dev.readout.phase[q], gain=self.g(dev.readout.gain[q], self.res_ch),
                       length=self.readout_length_us[q])
        self.send_readoutconfig(ch=self.adc_ch, name="readout_cfg", t=0)
        wf = cfg.expt.wf
        self.kind = wf["kind"]
        if self.kind == "pi":
            self._named_arb(qch, "pi_ge", self.pi_ge_sigma_us, 4, self.f_ge, self.pi_ge_gain)
        elif self.kind != "zero":
            gen = self.soccfg["gens"][qch]
            env = build_envelope(wf, fs_mhz=gen["fs"], f_mhz=dev.qubit.f_ge[q], samps_per_clk=gen["samps_per_clk"])
            self.add_envelope(ch=qch, name="wf_env", idata=env, qdata=np.zeros_like(env))
            self.add_pulse(ch=qch, name="wf", style="arb", envelope="wf_env", freq=0, phase=0, gain=1.0,
                           outsel="input")
            _set_gain_register(self, "wf", GAIN_INPUT)
        self.delay_auto(200 / V1_TPROC_MHZ)                                  # v1 sync_all(200)

    def _body(self, cfg):
        self.delay_auto()
        if self.kind == "pi":
            self.pulse(ch=self.qch, name="pi_ge", t=0)
        elif self.kind != "zero":
            self.pulse(ch=self.qch, name="wf", t=0)
        self.measure_wrapper()


class DacCodeToggleExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        avgi, avgq = [], []
        for wf in self.cfg.expt.waveforms:
            self.cfg.expt.wf = wf
            prog = DacCodeToggleProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            i, q = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            avgi.append(np.asarray(i[0][-1]).reshape(()))
            avgq.append(np.asarray(q[0][-1]).reshape(()))
        self.cfg.expt.pop("wf", None)
        self.data = dict(avgi=np.array(avgi, dtype=float), avgq=np.array(avgq, dtype=float))
        return self.data
