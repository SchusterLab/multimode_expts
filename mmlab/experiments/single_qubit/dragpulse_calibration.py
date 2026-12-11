"""DRAG calibration (pulse train, single shots) on tProc v2. v1: experiments/single_qubit/dragpulse_calibration.py
(the v1 Experiment has no analyze/display of its own; the module's `hist` helper is imported unchanged).

Sequence as v1: phase reset of every line, sync, [CheckEF: ge pi, sync], `pulse_round` x (pulse at phase 0, sync,
same pulse at phase 180, sync, sync), [CheckEF: ge pi, sync], 0.05 us, readout (v1 measure(): no 10-cycle sync),
relax_delay. The pulse is
  * CheckEF: the DRAG envelope 'pi_ef_drag' (sigma Drag_sigma[1], 4 sigma long, beta Drag_beta[0]) at f_ef, gain
    Drag_gain[1];
  * otherwise: the plain Gaussian ge pi envelope (pi_ge sigma, 4 sigma) at f_ge, gain Drag_gain[0].
Data: I, Q = every shot's integrated readout / readout length (v1 di_buf / readout_length_adc), flat arrays.

Kept from v1 although it looks wrong (report, not fixed):
  * the ge path plays the Gaussian, not the DRAG 'pi_ge_drag' envelope v1 built from Drag_sigma[0] (never played);
  * Drag_beta[0] is used for the ef envelope too (Drag_beta[1] unused);
  * delta: v1 passed freq2reg(f_ef - f_ge, gen_ch=qubit), a frequency REGISTER value (~1e8 here), as add_DRAG's
    delta, which qick takes in MHz (qick 0.2.450's add_DRAG documents MHz; 0.2.291's is assumed the same, not
    checked): the DRAG quadrature was ~1e-8 of its nominal size, i.e. v1 played a Gaussian. The port passes the same
    number (the qubit generator's frequency register is the same on the v2 image) unless `expt.drag_v1_delta=False`,
    which passes f_ef - f_ge in MHz. Check v1's qick before relying on either.
Deviations: v1 reset_and_sync also pulsed storage_in, which has no port on the v2 image (the base skips it).
MMProgramV2 declares every line (v1: readout and qubit only) and uses the readout length without v1's +1 cycle.
"""
from __future__ import annotations

from experiments.single_qubit.dragpulse_calibration import DragCalibrationExperiment as _V1Experiment
from experiments.single_qubit.dragpulse_calibration import hist  # noqa: F401  (v1 helper, unchanged)
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._v1_small import measure_v1


class DragCalibrationProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if "qubits" not in e:
            e.qubits = [e.qubit]
        self.MM_base_initialize()
        qch = self._ch(self.qubit_chs)
        if e.CheckEF:
            df = float(self.f_ef - self.f_ge)
            delta = float(self.freq2reg(df, gen_ch=qch)) if e.get("drag_v1_delta", True) else df
            self.drag_delta = delta
            sigma = float(e.Drag_sigma[1])
            name = self._name("env_drag_ef")
            self.add_DRAG(ch=qch, name=name, sigma=sigma, length=4 * sigma, delta=delta, alpha=float(e.Drag_beta[0]))
            freq, gain, self.train = self.f_ef, e.Drag_gain[1], ("pi_ef_drag_0", "pi_ef_drag_180")
        else:
            name = self._gauss_env(qch, self.pi_ge_sigma_us, 4)
            freq, gain, self.train = self.f_ge, e.Drag_gain[0], ("pi_ge_train_0", "pi_ge_train_180")
        for pname, ph in zip(self.train, (0.0, 180.0)):
            self.add_pulse(ch=qch, name=pname, style="arb", envelope=name, freq=freq, phase=ph, gain=self.g(gain, qch))
        self.delay_auto(200 / HW.V1_TPROC_MHZ)            # v1 sync_all(200)

    def _body(self, cfg):
        e, qch = cfg.expt, self._ch(self.qubit_chs)
        self.reset_and_sync()
        self.delay_auto()
        if e.CheckEF:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto()
        for _ in range(int(e.pulse_round)):
            for pname in self.train:
                self.pulse(ch=qch, name=pname, t=0)
                self.delay_auto()
            self.delay_auto()
        if e.CheckEF:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto()
        self.delay_auto(0.05)
        measure_v1(self, self.qubits[0])

    def collect_shots(self, ro: int = 0):
        i, q = super().collect_shots(ro)
        return i.reshape(-1), q.reshape(-1)


class DragCalibrationExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        prog = DragCalibrationProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        data = dict()
        data["I"], data["Q"] = prog.collect_shots()
        self.data = data
        return data
