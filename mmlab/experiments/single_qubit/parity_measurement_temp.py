"""Repeated parity measurement on tProc v2. v1: experiments/single_qubit/parity_measurement_temp.py (analyze and
display inherited).

Sequence as v1: phase reset, [active reset], 0.1 us, [prepulse (MM_base pulse table) and 2 us], then parity_number
times: 50 ns, readout followed by 2.5 us, ge pi/2 (phase 0), wait device.manipulate.revival_time[man_no - 1], ge pi/2
(phase 180); then 5 v1 tProc cycles, readout, relax_delay. The pi/2 is hpi_ge (sigma, 4 sigma, gain) at
device.qubit.f_ge_idle. The program repeats `expts` times with nothing swept (v1 update() is empty); xpts are
start + step * k as v1's RAveragerProgram reports them.

Kept from v1 although it looks wrong:
  * the data are read 0 (v1 avgi[0][0]): with active reset that is the first reset readout, otherwise the first
    parity-train readout, never the final measurement;
  * device.qubit.f_ge_idle is required (no BF5 config has it; v1 failed with a KeyError): ValueError here, no fall back;
  * the parity pulses are hpi_ge at f_ge_idle, not the base's parity pulse (device.manipulate revival with the
    calibrated f_ge).
Deviations: v1 counted parity_number + 1 reads (+3 with active reset) whatever the reset lanes; here the read count is
what the program plays (base active_reset: 2 or 3 reset reads). The readout window has no extra cycle (v1 +1).
normalize=True is not ported. Reps run outermost (v2); idata/qdata are in v1's flat (expts, reps, reads) order.
"""
from __future__ import annotations

import numpy as np

from experiments.MM_base import MM_base
from experiments.single_qubit.parity_measurement_temp import ParityTempExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._sweeps import v1_shot_order
from mmlab.experiments.single_qubit.phase_sweep import idle_freqs


class ParityTempProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, q, qch = cfg.expt, self.qubits[0], self._ch(self.qubit_chs)
        f_ge, _ = idle_freqs(cfg, q)
        p = cfg.device.qubit.pulses
        env = self._gauss_env(qch, float(p.hpi_ge.sigma[q]), 4)
        for name, ph in (("pi2_test_ram", 0), ("pi2_test_ram_180", 180)):
            self.add_pulse(ch=qch, name=name, style="arb", envelope=env, freq=f_ge, phase=ph,
                           gain=self.g(p.hpi_ge.gain[q], qch))
        self.parity_wait = float(cfg.device.manipulate.revival_time[int(e.man_no) - 1])
        self.add_loop("expt", int(e.expts))
        self.delay_auto(200 / HW.V1_TPROC_MHZ)                        # v1 sync_all(200)

    def _body(self, cfg):
        e, q, qch = cfg.expt, self.qubits[0], self._ch(self.qubit_chs)
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.delay_auto(0.1)
        if e.prepulse:
            self.custom_pulse(cfg, e.pre_sweep_pulse, prefix="preetr_")
            self.delay_auto(2.0)
        for _ in range(int(e.readout_no_placeholder)):
            self.delay_auto(0.05)
            self._readout(q)
            self.wait_auto()
            self.delay_auto(2.5)
            self.pulse(ch=qch, name="pi2_test_ram", t=0)
            self.delay_auto(self.parity_wait)
            self.pulse(ch=qch, name="pi2_test_ram_180", t=0)
        self.delay_auto(5 / HW.V1_TPROC_MHZ)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class ParityTempExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if e.get("normalize"):
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        e.readout_no_placeholder = int(e["parity_number"])
        prog = ParityTempProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][0], avgq[0][0]                            # v1: read 0
        I, Q = prog.collect_shots()
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq,
                         amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq),
                         idata=v1_shot_order(I), qdata=v1_shot_order(Q))
        return self.data
