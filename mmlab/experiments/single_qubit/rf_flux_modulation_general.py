"""RF flux modulation (length sweep) on tProc v2. v1: experiments/single_qubit/rf_flux_modulation_general.py (analysis
and display inherited).

Sweep: the plateau length of the RF flux pulse, `start` + `step` * k (us), one program per point in a Python loop, as
v1. Sequence as v1: const drive on the cavity line (manipulate_drive = [freq MHz, gain DAC, length us]),
`delay_man2flux` us, [if length > 0: flat_top RF pulse on flux_low / flux_high (flux_drive = ['low'|'high', freq MHz,
gain DAC, ramp sigma us], 4-sigma ramps), sync], resolved qubit pi (qubit_resolved_pi = [freq, gain, length, sigma]:
flat_top, 4-sigma ramps), sync, 0.05 us, readout (v1 measure(): no 10-cycle sync), relax_delay.

v1 clock bug (kept by default, report): v1 converted the cavity-drive length, the RF ramp sigma, the RF plateau length
and the resolved-pi plateau length with us2cycles() without gen_ch (430.08 MHz tProc cycles) and wrote them into
generator registers counting 399.36 MHz fabric cycles: those four played ~7.7 % longer than requested. The port plays
v1's lengths unless `expt.rf_v1_length_clock=False`. The resolved-pi ramp sigma had gen_ch in v1 (no error).
displaced_cavity='storage' drives storage_in, which has no port on the v2 image: it raises (mmlab/hw.py).
Deviations: v1 declared only the readout and qubit generators (the cavity and flux lines played with whatever Nyquist
zone the board had); MMProgramV2 declares every line with its configured zone. Readout length without v1's +1 cycle.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.single_qubit.rf_flux_modulation_general import RfModulationGeneralExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.experiments.qsim._v1_clock import v1_length_on_gen_us
from mmlab.experiments.single_qubit._v1_small import measure_v1


class RfModulationGeneralProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        self.MM_base_initialize()
        dacs = cfg.hw.soc.dacs
        v1 = bool(e.get("rf_v1_length_clock", True))
        self.cav_ch = self._ch((dacs.storage_in if e.displaced_cavity == "storage" else dacs.manipulate_in).ch)
        if self.cav_ch is None:
            self._unmapped("storage_in")
        self.rf_ch = self._ch((dacs.flux_low if e.flux_drive[0] == "low" else dacs.flux_high).ch)
        qch = self._ch(self.qubit_chs)
        md, fd, rp = e.manipulate_drive, e.flux_drive, e.qubit_resolved_pi
        self.add_pulse(ch=self.cav_ch, name="cav_drive", style="const", freq=float(md[0]), phase=0,
                       gain=self.g(md[1], self.cav_ch), length=v1_length_on_gen_us(self, float(md[2]), self.cav_ch, v1))
        self.has_rf = float(e.length_placeholder) > 0
        if self.has_rf:
            sig = v1_length_on_gen_us(self, float(fd[3]), self.rf_ch, v1)
            self.add_pulse(ch=self.rf_ch, name="rf_test", style="flat_top", envelope=self._gauss_env(self.rf_ch, sig, 4),
                           freq=float(fd[1]), phase=0, gain=self.g(fd[2], self.rf_ch),
                           length=v1_length_on_gen_us(self, float(e.length_placeholder), self.rf_ch, v1))
        self.add_pulse(ch=qch, name="pi_qubit_resolved", style="flat_top",
                       envelope=self._gauss_env(qch, float(rp[3]), 4), freq=float(rp[0]), phase=0,
                       gain=self.g(rp[1], qch), length=v1_length_on_gen_us(self, float(rp[2]), qch, v1))

    def _body(self, cfg):
        e = cfg.expt
        self.pulse(ch=self.cav_ch, name="cav_drive", t=0)
        self.delay_auto(float(e.delay_man2flux))
        if self.has_rf:
            self.pulse(ch=self.rf_ch, name="rf_test", t=0)
            self.delay_auto()
        self.pulse(ch=self._ch(self.qubit_chs), name="pi_qubit_resolved", t=0)
        self.delay_auto()
        self.delay_auto(0.05)
        measure_v1(self, self.qubits[0])


class RfModulationGeneralExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        lengths = e.start + e.step * np.arange(e.expts)
        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        for length in tqdm(lengths, disable=not progress):
            e.length_placeholder = float(length)
            prog = RfModulationGeneralProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            avgi, avgq = avgi[0][0], avgq[0][0]
            data["xpts"].append(length)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
        for k, a in data.items():
            data[k] = np.array(a)
        self.data = data
        return data
