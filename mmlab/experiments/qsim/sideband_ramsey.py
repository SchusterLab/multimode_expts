"""Sideband (M1-Sx) Ramsey on tProc v2. v1: experiments/qsim/sideband_ramsey.py (analyze and display inherited).

SidebandRamseyProgram (v1 MMRAveragerProgram; here MMProgramV2 with the hardware loop "expts", cfg.expt.expts
points): reset_and_sync, [active reset], 0.1 us, the ge -> ef -> f0g1 (M1) prepulse (custom_pulse 'pre_'), 0.1 us,
the M1-S<stor_no> half pi (flat_top on flux_low below 1000 MHz else flux_high, frequency the dataset's + detune MHz,
plateau the dataset's h_pi, its gain, the pi_m1si ramp: device.manipulate.ramp_sigma, 6 sigma), 10 ns, sync, the swept
wait start + step * k us, 10 ns, the second half pi at the swept phase, 0.1 us, the M1 pi postpulse ('post_'),
0.1 us, measure_wrapper. Second pulse phase at point k: k * deg2reg(360 * |ramsey_freq - ac_stark| * step), added
when ramsey_freq - ac_stark > 0 and subtracted otherwise (v1's phase register r_phase2).
SidebandRamseyExperiment.acquire: one program; xpts start + step * k, avgi/avgq the last read (expts,), idata/qdata
v1's flat shots (expts, reps, reads order). SidebandChevronExperiment.acquire: as v1, a Python loop over 51 detunings
linspace(-1, 1), one program each.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* The swap dataset is the cfg's (cfg.device.storage._ds_storage, attached by mmlab.config): v1 built
  StorageManSwapDataset() from configs/man1_storage_swap_dataset.csv relative to the working directory.
* Wait sweep: v1 rounded start and step to v1 tProc cycles (430.08 MHz); v2 snaps the step to the v2 tick (2.504 ns,
  mmlab/experiments/single_qubit/_sweeps.py wait_sweep; a step under half a tick raises). The phase step uses the
  labelled step in both (v1 too: wait rounded, phase not).
* Phase sweep: v1 added the integer deg2reg(step) per point (wrapping mod 2**32); qick 0.2.450 sweeps the phase from 0
  to (expts - 1) * step degrees in its own raw units: they agree to a phase LSB per point times the point index.
* v1's update() ended each point with two 10 ns syncs after the readout; v2 has no update step (20 ns less idle).
* v1 normalize=True ran the v1 normalize_calib programs: not ported (raises).
* Kept from v1: `advance_phase` is ignored (v1 wrote it into the phase register and then overwrote it with r_phase2);
  echoes[0] prints 'echo not implemented yet' and plays nothing; stor_no, ac_stark, ramsey_freq, echoes are
  required. The flux line is chosen with a 1000 MHz threshold (the qsim template uses 1800 MHz).
* Kept from v1 (SidebandChevronExperiment): the 51 detunings are fixed; avgi/avgq are the FIRST read of each shot
  (with active reset that is a reset lane, not the measurement); ypts are the detunings plus the last program's
  frequency, which already contains the last detuning (+1 MHz), so ypts are 1 MHz high.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D
from tqdm import tqdm

from experiments.MM_base import MM_base
from experiments.qsim import sideband_ramsey as _v1
from experiments.qsim.utils import ensure_list_in_cfg
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._sweeps import v1_shot_order, wait_sweep
from slab import AttrDict

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 sync_all(200), v1 tProc cycles
LOW_FREQ_MHZ = 1000                     # v1: below -> flux_low


class SidebandRamseyProgram(MMProgramV2):
    """Initialize a photon in M1 (ge, ef, f0g1), then Ramsey on the M1-Sx swap (v1)."""

    LOOP = "expts"

    def retrieve_swap_parameters(self):
        q = self.qubits[0]
        stor_name = f"M1-S{self.cfg.stor_no}"
        self.m1s_freq_MHz = self.swap_ds.get_freq(stor_name) + self.cfg.expt.detune
        self.m1s_is_low_freq = self.m1s_freq_MHz < LOW_FREQ_MHZ
        self.m1s_ch = self._ch(self.flux_low_ch[q] if self.m1s_is_low_freq else self.flux_high_ch[q])
        self.m1s_freq = self.m1s_freq_MHz                                   # v1: register; v2: MHz
        self.m1s_length = float(self.swap_ds.get_h_pi(stor_name))          # v1: generator cycles; v2: us
        self.m1s_gain = self.swap_ds.get_gain(stor_name)
        self.m1s_wf_name = "pi_m1si_low" if self.m1s_is_low_freq else "pi_m1si_high"

    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = self.cfg.expt
        self.swap_ds = self.cfg.device.storage._ds_storage
        self.retrieve_swap_parameters()
        n = int(e.expts)
        self.add_loop(self.LOOP, n)
        ch = self.m1s_ch
        env = self._gauss_env(ch, float(self.ramp_sigma_us), 6)
        common = dict(ch=ch, style="flat_top", envelope=env, freq=self.m1s_freq, gain=self.g(self.m1s_gain, ch),
                      length=self.m1s_length)
        self.add_pulse(name="m1s_hpi_1", phase=0, **common)
        virtual_freq = self.cfg.ramsey_freq - self.cfg.ac_stark
        step_deg = 360 * abs(virtual_freq) * float(e.step) * (1 if virtual_freq > 0 else -1)
        phase = QickSweep1D(self.LOOP, 0.0, step_deg * (n - 1)) if n > 1 else 0.0
        self.add_pulse(name="m1s_hpi_2", phase=phase, **common)
        self.ramsey_wait = wait_sweep(self, self.LOOP, float(e.start), float(e.step), n) if n > 1 else float(e.start)
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        cfg = AttrDict(self.cfg)
        self.reset_and_sync()
        if cfg.expt.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(self.cfg))
        pre = self.get_prepulse_creator([["qubit", "ge", "pi", 0], ["qubit", "ef", "pi", 0], ["man", "M1", "pi", 0]])
        self.delay_auto(0.1)
        self.custom_pulse(cfg, pre.pulse, prefix="pre_")
        self.delay_auto(0.1)
        self.pulse(ch=self.m1s_ch, name="m1s_hpi_1", t=0)
        self.delay_auto(0.01)
        self.delay_auto()
        self.delay(self.ramsey_wait)
        if cfg.expt.echoes[0]:
            print("echo not implemented yet")
        self.delay_auto(0.01)
        self.pulse(ch=self.m1s_ch, name="m1s_hpi_2", t=0)
        post = self.get_prepulse_creator([["man", "M1", "pi", 0]])
        self.delay_auto(0.1)
        self.custom_pulse(cfg, post.pulse, prefix="post_")
        self.delay_auto(0.1)
        self.measure_wrapper()

    def xpts(self):
        e = self.cfg.expt
        return e.start + e.step * np.arange(int(e.expts))


def _run(self, cfg):
    prog = SidebandRamseyProgram(soccfg=self.soccfg, cfg=cfg)
    self.qick_program = self.prog = prog
    avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
    i_shots, q_shots = prog.collect_shots()                       # (reps, expts, reads)
    return prog, avgi[0], avgq[0], v1_shot_order(i_shots), v1_shot_order(q_shots)


class SidebandRamseyExperiment(_v1.SidebandRamseyExperiment):
    """v1's Ramsey (analyze, display) with the v2 acquire."""

    def acquire(self, progress=False, debug=False):
        ensure_list_in_cfg(self.cfg)
        if self.cfg.expt.get("normalize", False):
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        prog, avgi, avgq, idata, qdata = _run(self, self.cfg)
        avgi, avgq = avgi[-1], avgq[-1]
        data = {"xpts": prog.xpts(), "avgi": avgi, "avgq": avgq, "amps": np.abs(avgi + 1j * avgq),
                "phases": np.angle(avgi + 1j * avgq), "idata": idata, "qdata": qdata}
        self.data = data
        return data


class SidebandChevronExperiment(SidebandRamseyExperiment):
    """v1's chevron: the Ramsey at 51 detunings."""

    def acquire(self, progress=False, debug=False):
        ensure_list_in_cfg(self.cfg)
        if self.cfg.expt.get("normalize", False):
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        y_pts = np.linspace(-1, 1, 51)
        data = {"avgi": [], "avgq": [], "amps": [], "phases": [], "idata": [], "qdata": []}
        prog = None
        for detune in tqdm(y_pts, disable=not progress):
            self.cfg.expt.detune = detune
            prog, avgi, avgq, idata, qdata = _run(self, self.cfg)
            avgi, avgq = avgi[0], avgq[0]                        # v1: avgi[0][0], the first read
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
            data["idata"].append(idata)
            data["qdata"].append(qdata)
        data["xpts"] = prog.xpts()
        data["ypts"] = y_pts + prog.m1s_freq_MHz
        for key in ["avgi", "avgq", "amps", "phases", "idata", "qdata"]:
            data[key] = np.array(data[key])
        self.data = data
        return data
