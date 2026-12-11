"""Time-of-flight calibration on tProc v2. v1: experiments/single_qubit/rfsoc_tof_calibration.py (analysis and display
inherited).

As v1: one const pulse on the readout line (`frequency` MHz, `gain` DAC, `pulse_length` us) and one decimated capture
of `readout_length` us on the readout ADC, triggered `trig_offset` v1 tProc cycles (430.08 MHz) after the pulse
starts; one shot per round, `reps` rounds averaged in software (v1: soft_avgs = reps, reps = 1); relax_delay after.
Data as v1: i, q, amps, phases of the averaged decimated trace (qick acquire_decimated).

Deviations:
  * the trace is sampled by the v2 dynamic readout of ADC 20, not v1's PFB readout: the sample spacing and the trace
    length in samples differ from v1, and so does the meaning of display()'s `adc_trig_offset` mark (in samples);
    the readout's IQ offset is not removed (remove_offset=False: the raw trace, as v1's qick returned it; it had no
    such option);
  * `trig_offset` stays in v1 tProc cycles (as the v1 expt config has it) and is converted to us; the v2 calibration
    of device.readout is in us (trig_offset_us, docs/labdev/port.md), so a result must be converted before it is
    stored there;
  * the v1 mux4 / int4 readout branches are gone (full-speed generators only); the program declares only the readout
    generator and ADC, as v1.
"""
from __future__ import annotations

import numpy as np

from experiments.single_qubit.rfsoc_tof_calibration import ToFCalibrationExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2


def _at(v, q=0):
    return v[q] if isinstance(v, (list, tuple)) else v


class ToFCalibrationProgram(MMProgramV2):
    def __init__(self, soccfg, cfg, **kw):
        super().__init__(soccfg, cfg, reps=1, **kw)

    def _initialize(self, cfg):
        e, soc = cfg.expt, cfg.hw.soc
        self.res_ch, self.adc_ch = int(_at(soc.dacs.readout.ch)), int(_at(soc.adcs.readout.ch))
        self.declare_gen(ch=self.res_ch, nqz=_at(soc.dacs.readout.nyquist))
        self.declare_readout(ch=self.adc_ch, length=float(e.readout_length))
        self.add_readoutconfig(ch=self.adc_ch, name="tof_ro", freq=float(e.frequency), gen_ch=self.res_ch)
        self.add_pulse(ch=self.res_ch, name="tof_pulse", ro_ch=self.adc_ch, style="const", freq=float(e.frequency),
                       phase=0, gain=self.g(e.gain, self.res_ch), length=float(e.pulse_length))
        self.send_readoutconfig(ch=self.adc_ch, name="tof_ro", t=0)
        self.delay_auto(200 / HW.V1_TPROC_MHZ)            # v1 synci(200)

    def _body(self, cfg):
        e = cfg.expt
        self.pulse(ch=self.res_ch, name="tof_pulse", t=0)
        self.trigger(ros=[self.adc_ch], t=float(e.trig_offset) / HW.V1_TPROC_MHZ)
        self.wait_auto()
        self.delay_auto(float(_at(cfg.device.readout.relax_delay)))


class ToFCalibrationExperiment(_V1Experiment):
    def acquire(self, progress=False):
        prog = ToFCalibrationProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        iq = prog.acquire_decimated(self.im[self.cfg.aliases.soc], rounds=int(self.cfg.expt.reps), progress=progress,
                                    remove_offset=False)
        i, q = iq[0][:, 0], iq[0][:, 1]
        self.data = {k: np.array(v) for k, v in dict(i=i, q=q, amps=np.abs(i + 1j * q),
                                                         phases=np.angle(i + 1j * q)).items()}
        return self.data
