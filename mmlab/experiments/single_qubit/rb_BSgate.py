"""Single beam-splitter RB (the first version, Ziqian 2024-09) on tProc v2. v1: experiments/single_qubit/rb_BSgate.py
(generate_sequence is v1's; `hist` is v1's, from single_shot_old).

Ported: SingleBeamSplitterRBrun, SingleBeamSplitterRB.

Sequence as v1: phase reset, [prepulse: pre_sweep_pulse], the RB gates on the beam splitter (bs_para = [freq, gain,
length, ramp sigma]: flat_top with 4-sigma ramps on flux_low below 1000 MHz, else flux_high; X and Y two pulses, the
half gates one; phases X 0, Y 90, X/2 0, Y/2 90, -X/2 180, -Y/2 -90; a sync after every pulse), [postpulse:
post_sweep_pulse], 0.05 us, readout, relax_delay. One read per shot.
The pre/post pulse tables use this module's own v1 channel codes (row 5): 1 flux_low, 2 qubit, 3 flux_high, 4
manipulate, 5 sideband (f0g1), 6 storage_in; shapes 'gaussian' (4 sigma), 'flat_top' (4-sigma ramps), anything else
const (so 'g' / 'gauss' play as const pulses of the row's length, as v1); a sync after every row, no 10 ns gaps.
Single-shot calibration: v1 ran single_shot_old.HistogramProgram_oldold (pi_ge / pi_ef / readout, without phase reset
or prepulse) and fitted with single_shot_old.hist; here the v2 HistogramProgram (mmlab single_shot port) runs with
expt.prepulse off in its copy of the cfg, so it plays the same pulses plus the phase reset, and v1's `hist` fits.
Data as v1: Ig/Qg/Ie/Qe, fids, angle, thresholds, confusion_matrix, Idata/Qdata (one flat (reps,) array per sequence).

Not ported (raise): expt.active_reset (the calibration's old active reset made 4 reads per shot, which v1 acquired as
one); storage_in rows (no port on the v2 image); a channel code outside 1-6 (v1 played the row on the previous row's
line, or failed on the first row).
Deviations: v1 reduced every per-qubit list in the cfg to the qubit's scalar (expt.qubit); the v2 base indexes the
lists itself, so the cfg is left as it is (expt.qubits = [expt.qubit] is added). v1 declared only the qubit and
readout lines (the beam-splitter line was played undeclared); the v2 base declares every line and the standard qubit
pulses. Shots are normalised by the readout length without v1's +1 cycle.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
from tqdm import tqdm

from slab import AttrDict
from experiments.single_qubit.rb_BSgate import SingleBeamSplitterRB as _V1Experiment, generate_sequence
from experiments.single_qubit.single_shot_old import hist
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._rb import BS_GATES, histogram_ge

# v1's channel codes in this module's pulse tables -> cfg.hw.soc.dacs role
V1_CODES = {1: "flux_low", 2: "qubit", 3: "flux_high", 4: "manipulate_in", 5: "sideband", 6: "storage_in"}


class SingleBeamSplitterRBrun(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        f, gain, length, ramp = (float(x) for x in cfg.expt.bs_para)
        self.bs_ch = self._ch(self.flux_low_ch if f < 1000 else self.flux_high_ch)
        env = self._gauss_env(self.bs_ch, ramp, 4)
        self.bs_names = {}
        for ph in sorted({p for p, _ in BS_GATES.values()}):
            name = self._name("bs")
            self.add_pulse(ch=self.bs_ch, name=name, style="flat_top", envelope=env, freq=f, phase=ph % 360,
                           gain=self.g(gain, self.bs_ch), length=length)
            self.bs_names[ph] = name
        self.delay_auto(0.2)

    def v1_custom_pulse(self, cfg, pulse_data, prefix="pre"):
        """v1 SingleBeamSplitterRBrun.custom_pulse: this module's channel codes and shapes, a sync after each row."""
        if pulse_data is None:
            return
        dacs = cfg.hw.soc.dacs
        for jj in range(len(pulse_data[0])):
            code = pulse_data[4][jj]
            if code not in V1_CODES:
                raise ValueError(f"channel code {code!r}: v1 rb_BSgate knows 1-6 (it played an unknown code on the "
                                 f"previous row's line)")
            ch = self._ch(dacs[V1_CODES[code]].ch)
            if ch is None:
                self._unmapped(V1_CODES[code])
            freq, gain, length, phase, shape = (float(pulse_data[0][jj]), pulse_data[1][jj], float(pulse_data[2][jj]),
                                                float(pulse_data[3][jj]), pulse_data[5][jj])
            name = self._name(f"{prefix}{ch}")
            if shape in ("gaussian", "flat_top"):
                env = self._gauss_env(ch, float(pulse_data[6][jj]), 4)
                kw = dict(style="arb") if shape == "gaussian" else dict(style="flat_top", length=length)
                self.add_pulse(ch=ch, name=name, envelope=env, freq=freq, phase=phase, gain=self.g(gain, ch), **kw)
            else:
                self.add_pulse(ch=ch, name=name, style="const", freq=freq, phase=phase, gain=self.g(gain, ch),
                               length=length)
            self.pulse(ch=ch, name=name, t=0)
            self.delay_auto()

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        self.reset_and_sync()
        if e.prepulse:
            self.v1_custom_pulse(cfg, e.pre_sweep_pulse, prefix="pre")
        for ii in e.running_list:
            if ii not in BS_GATES:
                continue
            ph, times = BS_GATES[ii]
            for _ in range(times):
                self.pulse(ch=self.bs_ch, name=self.bs_names[ph], t=0)
                self.delay_auto()
        if e.postpulse:
            self.v1_custom_pulse(cfg, e.post_sweep_pulse, prefix="post")
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))

    def collect_shots(self, ro: int = 0):
        """v1: flat per-shot arrays (one read per shot)."""
        i, q = super().collect_shots(ro)
        return i.reshape(-1), q.reshape(-1)


class SingleBeamSplitterRB(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if "qubits" not in e:
            e.qubits = [e.qubit]
        if e.get("active_reset"):
            raise NotImplementedError("active_reset: v1's calibration (HistogramProgram_oldold) made 4 reads per "
                                      "shot and acquired them as one")
        sscfg = AttrDict(deepcopy(self.cfg))
        sscfg.expt.reps = sscfg.expt.singleshot_reps
        sscfg.expt.qubit, sscfg.expt.rounds = 0, 1
        sscfg.expt.prepulse = False                      # HistogramProgram_oldold played no prepulse
        sscfg.expt.active_reset = False
        data = histogram_ge(self, sscfg, progress)
        fids, thresholds, angle, confusion_matrix = hist(data=data, plot=False, verbose=False, span=e.span)
        data.update(fids=fids, angle=angle, thresholds=thresholds, confusion_matrix=confusion_matrix)
        print(f"ge fidelity (%): {100 * fids[0]}")
        data["Idata"], data["Qdata"] = [], []
        for _ in tqdm(range(int(e.variations)), disable=not progress):
            e.running_list = generate_sequence(e.rb_depth, iRB_gate_no=e.IRB_gate_no)
            prog = SingleBeamSplitterRBrun(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            prog.acquire_iq(self.im[self.cfg.aliases.soc])
            ii, qq = prog.collect_shots()
            data["Idata"].append(ii)
            data["Qdata"].append(np.asarray(qq))
        self.data = data
        return data
