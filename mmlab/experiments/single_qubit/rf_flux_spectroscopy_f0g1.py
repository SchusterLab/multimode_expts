"""RF flux (sideband) spectroscopy on tProc v2. v1: experiments/single_qubit/rf_flux_spectroscopy_f0g1.py (analyze and
display inherited).

Sweep: the frequency of a const pulse on a flux line, `start` + `step` * k MHz for k < `expts`, one program per point
in a Python loop, as v1. flux_drive = [line, (unused), gain_dac, length_us]; line 'low' / 'high' (the flux_low /
flux_high role) or a v1 generator index (carried to the v2 generator on the same DAC port, mmlab/hw.py).
Sequence as v1: [active reset], sync, [prepulse], sync, the flux pulse (phase 0), sync, [postpulse], 0.05 us (v1 tProc
cycles), readout, relax_delay (v1 measure(): no 10-cycle sync, no phase reset).

No peripheral: v1 does not set the coupler Yokogawa (or any instrument) in this experiment. The coupler current is set
by whoever runs the job (v1: the worker ramps it before each job unless expt.avoid_yoko), not here.

Deviations from v1 and v1 behaviour kept:
  * v1 flux pulse length: us2cycles(flux_drive[3]) without gen_ch, i.e. v1 tProc cycles (430.08 MHz) in the
    generator's length register, so the pulse was ~7.7 % longer than labelled. Kept by default;
    `expt.flux_v1_length_clock=False` plays the labelled length (same flag as the qsim flux ports).
  * active_reset: v1 called self.active_reset() with its DEFAULT arguments (ge and ef reset, g herald), not
    get_active_reset_params(cfg); kept. Only the last read is used, as v1.
  * v1 declared unused qubit waveforms (pi_test_ramp etc.) and re-declared the flux generator; not reproduced.
  * expt.qubits is set to [expt.qubit[0]] when missing (the v2 base reads qubits; v1 copied expt.qubit into
    self.qubits).
  * idata/qdata (active_reset only, as v1): per point, the shots flat in (reps, reads) order as v1's di_buf.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.single_qubit.rf_flux_spectroscopy_f0g1 import FluxSpectroscopyF0g1Experiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.qsim._v1_clock import v1_length_on_gen_us
from mmlab.experiments.single_qubit._sweeps import v1_sync_us


class FluxSpectroscopyF0g1Program(MMProgramV2):
    def _rf_ch(self, cfg):
        line = cfg.expt.flux_drive[0]
        if line == "low":
            return self._ch(self.flux_low_ch)
        if line == "high":
            return self._ch(self.flux_high_ch)
        if isinstance(line, (int, np.integer)) and not isinstance(line, bool):
            v1 = HW.load_soccfg(HW.V1_SNAPSHOT)
            ch = HW.gen_on_port(self.soccfg, HW.port_of_gen(v1, int(line)))
            if ch is None:
                raise HW.Unmapped(f"v1 gen {line} (DAC {HW.port_of_gen(v1, int(line))}) has no port on this image")
            return ch
        raise ValueError(f"Invalid flux drive option {line}. Must be 'low' or 'high' or an integer.")

    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        ch = self.rf_ch = self._rf_ch(cfg)
        if ch not in self.declared_gens:
            self.declare_gen(ch=ch, nqz=1)          # v1: nqz=1 for an integer channel
        length = v1_length_on_gen_us(self, float(e.flux_drive[3]), ch, e.get("flux_v1_length_clock", True))
        self.add_pulse(ch=ch, name="rf", style="const", freq=float(e.frequency), phase=0,
                       gain=self.g(e.flux_drive[2], ch), length=length)
        self.delay_auto(v1_sync_us(0.2))

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        if e.active_reset:
            self.active_reset()                     # v1: default arguments
        self.delay_auto()
        if e.prepulse:
            self.custom_pulse(cfg, e.pre_sweep_pulse, prefix="pre")
        self.delay_auto()
        self.pulse(ch=self.rf_ch, name="rf", t=0)
        self.delay_auto()
        if e.postpulse:
            self.custom_pulse(cfg, e.post_sweep_pulse, prefix="post")
        self.delay_auto(v1_sync_us(0.05))
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[0]))


class FluxSpectroscopyF0g1Experiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if "qubits" not in e:
            e.qubits = [int(np.atleast_1d(e.qubit)[0])]
        xpts = e.start + e.step * np.arange(e.expts)
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": [], "idata": [], "qdata": []}
        soc = self.im[self.cfg.aliases.soc]
        for f in tqdm(xpts, disable=not progress):
            e.frequency = float(f)
            prog = FluxSpectroscopyF0g1Program(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(soc)
            avgi, avgq = avgi[0][-1], avgq[0][-1]
            data["xpts"].append(f)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
            if e.active_reset:
                I, Q = prog.collect_shots()
                data["idata"].append(I.ravel())
                data["qdata"].append(Q.ravel())
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data
