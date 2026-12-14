"""Readout measurement efficiency and noise (tProc v2, new: no v1 counterpart). Analysis: fitting/readout_efficiency.py.

Three experiments, each made to be compared at the same readout pulse (device.readout: frequency, length, phase):

MeasDephasingExperiment: Ramsey with the readout tone between the pi/2 pulses. reset_and_sync, hpi_ge (phase 0),
  10 ns, the readout tone (const, readout frequency and length, gain swept: expt.gain_start..gain_stop in DAC units,
  gain_expts points, linear), expt.ring_us after the tone ends, hpi_ge with phase 360 k / phase_expts (k = 0 ..
  phase_expts-1), measure. Two hardware loops (gain outer, phase inner); avgi/avgq[gain, phase]. The ADC is not
  triggered during the tone. The fringe amplitude against gain gives the measurement-induced dephasing
  exp(-beta(gain)) of the whole pulse including ring-up and ring-down; the fringe phase gives the Stark phase.

ReadoutSNRExperiment: single shots of g and e (pi_ge) at each readout gain in expt.gains (DAC units), mmlab
  single_shot HistogramProgram (no active reset); Ig/Qg/Ie/Qe[n_gain, reps]. Gives the separation and the noise of the
  box-integrated readout at each gain.

ReadoutTraceExperiment: averaged decimated traces of the readout response with the qubit in g and in e (pi_ge):
  readout pulse as device.readout, capture of expt.trace_us starting expt.trace_trig_us after the pulse starts;
  i/q[state, sample], t_us[sample]. One shot per round, expt.reps rounds (the decimated buffer is not averaged). Gives the ring-up and ring-down, where the integration window sits, and the
  matched-filter separation compared with the box window.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from slab import AttrDict
from slab.experiment import Experiment
from experiments.trust import TrustRule
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit.single_shot import HistogramProgram


def _q0(v):
    return v[0] if isinstance(v, (list, tuple)) else v


class MeasDephasingProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, q = cfg.expt, self.qubits[0]
        ng, nph = int(e.gain_expts), int(e.phase_expts)
        self.add_loop("gain", ng)
        self.add_loop("phase", nph)
        self.add_pulse(ch=self.res_ch, name="meas_tone", style="const", freq=self.f_res_reg[q],
                       phase=cfg.device.readout.phase[q],
                       gain=self.gsweep("gain", float(e.gain_start), float(e.gain_stop), self.res_ch),
                       length=self.readout_length_us[q])
        qch = self._ch(self.qubit_chs)
        self.add_pulse(ch=qch, name="hpi_2", style="arb", envelope=self._gauss_env(qch, self.hpi_ge_sigma_us, 4),
                       freq=self.f_ge, phase=QickSweep1D("phase", 0.0, 360.0 * (nph - 1) / nph),
                       gain=self.g(self.hpi_ge_gain, qch))

    def _body(self, cfg):
        e, qch = cfg.expt, self._ch(self.qubit_chs)
        self.reset_and_sync()
        self.pulse(ch=qch, name="hpi_qubit_ge", t=0)
        self.delay_auto(0.01)
        self.pulse(ch=self.res_ch, name="meas_tone", t=0)
        self.delay_auto(float(e.ring_us))
        self.pulse(ch=qch, name="hpi_2", t=0)
        self.delay_auto()
        self.measure_wrapper()


class _Base(Experiment):
    def __init__(self, soccfg=None, path="", prefix=None, config_file=None, progress=None):
        super().__init__(soccfg=soccfg, path=path, prefix=prefix or type(self).__name__, config_file=config_file,
                         progress=progress)

    def _prep(self):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))

    def display(self, data=None, **kw):
        from fitting import readout_efficiency as F
        return F.display(self, data if data is not None else self.data)


class MeasDephasingExperiment(TrustRule, _Base):
    """expt: gain_start, gain_stop, gain_expts, phase_expts, ring_us, reps, qubits=[0]."""

    def acquire(self, progress=False, debug=False):
        self._prep()
        e = self.cfg.expt
        prog = MeasDephasingProgram(soccfg=self.soccfg, cfg=self.cfg)
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        ng, nph = int(e.gain_expts), int(e.phase_expts)
        self.prog = prog
        self.data = dict(gains=np.linspace(float(e.gain_start), float(e.gain_stop), ng),
                         phases_deg=360.0 * np.arange(nph) / nph,
                         avgi=np.asarray(avgi[0][-1]).reshape(ng, nph), avgq=np.asarray(avgq[0][-1]).reshape(ng, nph))
        return self.data

    def analyze(self, data=None, **kw):
        from fitting import readout_efficiency as F
        d = data if data is not None else self.data
        fit = F.fit_dephasing(d)
        self.data.update(fit)
        self.trust_result = F.assess_dephasing(d["gains"], fit)       # labdev ok (fitting/readout_efficiency.py)
        return self.data


class ReadoutSNRExperiment(TrustRule, _Base):
    """expt: gains (list, DAC units), reps (shots per state per gain), qubits=[0]."""

    def acquire(self, progress=False, debug=False):
        self._prep()
        e = self.cfg.expt
        out = {k: [] for k in ("Ig", "Qg", "Ie", "Qe")}
        for gain in e.gains:
            self.cfg.device.readout.gain = [float(gain)]
            for s, pe in (("g", False), ("e", True)):
                cfg = AttrDict(self.cfg.copy())
                cfg.expt = AttrDict(dict(e, pulse_e=pe, pulse_f=False, active_reset=False, prepulse=False))
                prog = HistogramProgram(soccfg=self.soccfg, cfg=cfg)
                prog.acquire_iq(self.im[self.cfg.aliases.soc])
                i, q = prog.collect_shots()
                out[f"I{s}"].append(np.ravel(i))
                out[f"Q{s}"].append(np.ravel(q))
        self.data = dict(gains=np.asarray(e.gains, float), **{k: np.asarray(v) for k, v in out.items()})
        return self.data

    def analyze(self, data=None, **kw):
        from fitting import readout_efficiency as F
        d = data if data is not None else self.data
        fit = F.fit_snr(d)
        self.data.update(fit)
        self.trust_result = F.assess_snr(d["gains"], fit)              # labdev ok (fitting/readout_efficiency.py)
        return self.data


class ReadoutTraceProgram(MMProgramV2):
    """One shot per round: the decimated buffer (4096 samples) holds reps x trace samples, not their average, so the
    traces are averaged over rounds (expt.reps rounds) in software, as the ToF calibration does."""

    def __init__(self, soccfg, cfg, **kw):
        super().__init__(soccfg, cfg, reps=1, **kw)

    def _initialize(self, cfg):
        self.parse_config()
        e, soc, q = cfg.expt, cfg.hw.soc, self.qubits[0]
        self.res_ch, self.adc_ch = self._ch(self.res_chs[q]), self._ch(self.adc_chs[q])
        qch = self._ch(self.qubit_chs)
        self.declare_gen(ch=self.res_ch, nqz=soc.dacs.readout.nyquist[q])
        self.declare_gen(ch=qch, nqz=self._ch(soc.dacs.qubit.nyquist))
        self.declare_readout(ch=self.adc_ch, length=float(e.trace_us))
        self.add_readoutconfig(ch=self.adc_ch, name="readout_cfg", freq=self.f_res_reg[q], gen_ch=self.res_ch)
        self.add_pulse(ch=self.res_ch, name="readout", ro_ch=self.adc_ch, style="const", freq=self.f_res_reg[q],
                       phase=cfg.device.readout.phase[q], gain=self.g(cfg.device.readout.gain[q], self.res_ch),
                       length=self.readout_length_us[q])
        self._named_arb(qch, "pi_qubit_ge", self.pi_ge_sigma_us, 4, self.f_ge, self.pi_ge_gain)
        self.send_readoutconfig(ch=self.adc_ch, name="readout_cfg", t=0)
        self.delay_auto(0.5)

    def _body(self, cfg):
        e, qch = cfg.expt, self._ch(self.qubit_chs)
        if e.pulse_e:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
        self.delay_auto(0.05)
        self.pulse(ch=self.res_ch, name="readout", t=0)
        self.trigger(ros=[self.adc_ch], t=float(e.trace_trig_us))
        self.wait_auto()
        self.delay_auto(float(_q0(cfg.device.readout.relax_delay)))


class ReadoutTraceExperiment(_Base):
    """expt: trace_us, trace_trig_us, reps, qubits=[0]."""

    def acquire(self, progress=False, debug=False):
        self._prep()
        traces = []
        for pe in (False, True):
            cfg = AttrDict(self.cfg.copy())
            cfg.expt = AttrDict(dict(self.cfg.expt, pulse_e=pe))
            prog = ReadoutTraceProgram(soccfg=self.soccfg, cfg=cfg)
            iq = prog.acquire_decimated(self.im[self.cfg.aliases.soc], rounds=int(self.cfg.expt.reps), progress=progress)
            traces.append(np.asarray(iq[0]))
            self.prog = prog
        tr = np.asarray(traces)                     # (state, sample, 2)
        n = tr.shape[1]
        dt = float(self.cfg.expt.trace_us) / n
        self.data = dict(i=tr[..., 0], q=tr[..., 1], t_us=float(self.cfg.expt.trace_trig_us) + dt * np.arange(n))
        return self.data

    def analyze(self, data=None, **kw):
        from fitting import readout_efficiency as F
        self.data.update(F.fit_traces(data if data is not None else self.data, self.cfg))
        return self.data


class ReadoutLinearityExperiment(_Base):
    """Averaged decimated traces with the qubit in g (no pi pulse) over readout gains x readout frequencies, to tell
    a resonator nonlinearity (shape changes near resonance only) from a compressing drive or output chain (the
    off-resonance response stops growing with gain too). expt: gains (DAC units), freqs (readout IF MHz), trace_us,
    trace_trig_us, reps. Data: i/q[gain, freq, sample], t_us."""

    def acquire(self, progress=False, debug=False):
        self._prep()
        e = self.cfg.expt
        I, Q = [], []
        for gain in e.gains:
            ri, rq = [], []
            for f in e.freqs:
                cfg = AttrDict(self.cfg.copy())
                cfg.device = AttrDict(self.cfg.device.copy())
                cfg.device.readout = AttrDict(dict(self.cfg.device.readout, gain=[float(gain)], frequency=[float(f)]))
                cfg.expt = AttrDict(dict(e, pulse_e=False))
                prog = ReadoutTraceProgram(soccfg=self.soccfg, cfg=cfg)
                iq = np.asarray(prog.acquire_decimated(self.im[self.cfg.aliases.soc], rounds=int(e.reps))[0])
                ri.append(iq[:, 0])
                rq.append(iq[:, 1])
                self.prog = prog
            I.append(ri)
            Q.append(rq)
        I, Q = np.asarray(I), np.asarray(Q)
        n = I.shape[-1]
        self.data = dict(gains=np.asarray(e.gains, float), freqs=np.asarray(e.freqs, float), i=I, q=Q,
                         t_us=float(e.trace_trig_us) + float(e.trace_us) / n * np.arange(n))
        return self.data
