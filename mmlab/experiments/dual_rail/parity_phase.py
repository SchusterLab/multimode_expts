"""Joint-parity phase sweep on tProc v2. v1: experiments/dual_rail/parity_phase.py (analyze, display, save_data
inherited).

Per shot, as v1: phase reset, [active reset], 0.2 us, [prepulse], [state prep: for '?1' a photon into S_parity, then for
'1?' a photon into S_swap, each by prep_man_photon(1) + the M-S pi swap], swap S_swap -> M, ge pi/2 (phase 0; the gn-en
pi/2 when parity_fast), sync, joint-parity flux pulse (dataset row M<man>-S<storage_parity>, flat_top through
custom_pulse), wait (dataset), 10 ns, the same pi/2 at phase start + step * k (one hardware loop "phase", expts points),
sync, swap back, measure_wrapper. Per state_start one program, as v1; data keys as v1 (avgi_<state> per point: the last
read, or the pre-selected mean; idata_<state> flat in v1 RAverager order (expts, reps, reads), last round).

Deviations from v1, and v1 behaviour kept although it looks wrong
* The second pi/2's phase is a declared QickSweep1D (v1 added the step to a phase register in update()). v1 rounded
  the step to its phase register; v2 rounds each point. No AC-Stark correction for parity_fast, as v1 (its offset was
  0 and its code commented out).
* The 10 ns before the second pi/2 (v1 sync_all(us2cycles(0.01)), there for its mathi) is kept, so the gap between the
  pi/2 pulses is the same as v1's.
* Kept from v1: with pre_selection_reset the v1 reshape (rounds, expts, reps, reads) of a buffer that holds only the
  last round works for rounds = 1 only; here too (ValueError otherwise).
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D
from tqdm import tqdm

from experiments.dual_rail.parity_phase import ParityPhaseExperiment as _V1Experiment
from experiments.MM_base import MM_base
from fitting.fit_display_classes import GeneralFitting
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments._lanes import check_reads, flat_shots

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ


class ParityPhaseProgram(MMProgramV2):
    _pre_selection_filtering = True

    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        stor_swap = f"M{e.manipulate}-S{e.storage_swap}"
        stor_parity = f"M{e.manipulate}-S{e.storage_parity}"
        self.stor_swap_name = stor_swap
        ds = e.get("ds_storage") or cfg.device.storage.get("_ds_storage")
        if ds is None:
            raise ValueError("ds_storage not found in cfg.expt or cfg.device.storage._ds_storage")
        jp = ds.get_joint_parity(stor_parity)
        if jp is None:
            raise ValueError(f"Joint parity parameters not found for {stor_parity}")
        freq_bs, gain, length, wait_time = jp
        flux_ch = cfg.hw.soc.dacs.flux_low.ch if freq_bs < 1800 else cfg.hw.soc.dacs.flux_high.ch
        self.joint_parity_pulse = [[freq_bs], [int(gain)], [length], [0], [flux_ch], ["flat_top"],
                                   [cfg.device.storage.ramp_sigma]]
        self.wait_time = float(wait_time)
        self.swap_pulse = self.get_prepulse_creator([["storage", stor_swap, "pi", 0]]).pulse.tolist()

        self.state_start = state = e.get("state_start", "00")
        seq = []
        if state != "00":
            if state[1] == "1":
                seq += self.prep_man_photon(1) + [["storage", stor_parity, "pi", 0]]
            if state[0] == "1":
                seq += self.prep_man_photon(1) + [["storage", stor_swap, "pi", 0]]
        self.state_prep_pulse = self.get_prepulse_creator(seq).pulse.tolist() if seq else None

        qch = self._ch(self.qubit_chs)
        self.hpi_name = "hpi_qubit_ge_fast" if e.parity_fast else "hpi_qubit_ge"
        if e.parity_fast:
            sigma, f, g = self.hpi_ge_sigma_fast_us, self.f_ge_hpi_fast, self.hpi_ge_gain_fast
        else:
            sigma, f, g = self.hpi_ge_sigma_us, self.f_ge, self.hpi_ge_gain
        n = int(e.expts)
        self.add_loop("phase", n)
        start, step = float(e.start), float(e.step)
        self.add_pulse(ch=qch, name="parity_phase_hpi2", style="arb", envelope=self._gauss_env(qch, sigma, 4), freq=f,
                       phase=QickSweep1D("phase", start, start + step * (n - 1)), gain=self.g(g, qch))
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e, qch = cfg.expt, self._ch(self.qubit_chs)
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.delay_auto(0.2)
        if e.prepulse:
            pre = self.get_prepulse_creator(e.pre_sweep_pulse).pulse.tolist() if e.gate_based else e.pre_sweep_pulse
            self.custom_pulse(cfg, pre, prefix="pre_")
        if self.state_prep_pulse is not None:
            self.custom_pulse(cfg, self.state_prep_pulse, prefix="state_prep_")
        self.custom_pulse(cfg, self.swap_pulse, prefix="swap_in_")
        self.pulse(ch=qch, name=self.hpi_name, t="auto")          # v1 setup_and_pulse
        self.delay_auto()
        self.custom_pulse(cfg, self.joint_parity_pulse, prefix="parity_")
        self.delay_auto(self.wait_time)                            # v1 sync_all(us2cycles(wait)) (tProc clock)
        self.delay_auto(0.01)                                      # v1 sync_all(us2cycles(0.01)) after mathi
        self.pulse(ch=qch, name="parity_phase_hpi2", t=0)
        self.delay_auto()
        self.custom_pulse(cfg, self.swap_pulse, prefix="swap_out_")
        self.measure_wrapper()


class ParityPhaseExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        for k, v in (("parity_fast", False), ("gate_based", False), ("prepulse", False), ("state_start", "00")):
            if k not in e:
                e[k] = v
        states = [e.state_start] if isinstance(e.state_start, str) else e.state_start
        read_num = 1 + MM_base.lane_layout(self.cfg)["n_active_reset"]
        self.Ig = self.cfg.device.readout.Ig[0] if hasattr(self.cfg.device.readout, "Ig") else None
        self.Ie = self.cfg.device.readout.Ie[0] if hasattr(self.cfg.device.readout, "Ie") else None
        data = {"states": states, "xpts": None, "Ig": self.Ig, "Ie": self.Ie}
        pre_selection = e.active_reset and e.get("pre_selection_reset", False)
        threshold = self.cfg.device.readout.threshold[e.qubits[0]]
        for state in tqdm(states, desc="States", disable=not progress):
            e.state_start = state
            prog = ParityPhaseProgram(soccfg=self.soccfg, cfg=self.cfg)
            check_reads(prog, read_num)
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
            idata, qdata = flat_shots(prog, v1_order=True)
            data[f"idata_{state}"], data[f"qdata_{state}"] = idata, qdata
            if pre_selection:
                rounds, reps, expts = e.rounds, e.reps, e.expts
                I = np.reshape(np.transpose(np.reshape(idata, (rounds, expts, reps, read_num)), (1, 0, 2, 3)),
                               (expts, rounds * reps * read_num))
                Q = np.reshape(np.transpose(np.reshape(qdata, (rounds, expts, reps, read_num)), (1, 0, 2, 3)),
                               (expts, rounds * reps * read_num))
                pts = [GeneralFitting.filter_shots_per_point(I[i], Q[i], read_num, threshold=threshold,
                                                             pre_selection=True, cfg=self.cfg) for i in range(expts)]
                avgi = np.array([p[0] for p in pts])
                avgq = np.array([p[1] for p in pts])
            else:
                avgi, avgq = avgi[0][-1], avgq[0][-1]
            if data["xpts"] is None:
                data["xpts"] = e.start + e.step * np.arange(e.expts)
            data[f"avgi_{state}"], data[f"avgq_{state}"] = avgi, avgq
            data[f"amps_{state}"] = np.abs(avgi + 1j * avgq)
            data[f"phases_{state}"] = np.angle(avgi + 1j * avgq)
            self.prog = prog
        self.data = data
        return data
