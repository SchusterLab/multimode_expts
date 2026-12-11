"""Cavity mode T1 (manipulate or storage Fock state) on tProc v2. v1: experiments/single_qubit/t1_cavity_mode.py
(analysis and display inherited; see its docstring for the physics of the 'map' and 'parity' readouts).

Sequence as v1: reset_and_sync, [active reset], the preparation table (MM_base.prep_man_fock_state or
prep_storage_cardinal, as v1), sync, wait, sync, [mid_pulse], the readout table ('map': the preparation reversed;
'parity': [the swap back to M1 for storage] + the parity string), measure_wrapper.

Sweep: the wait, `start` + `step` * k us (one hardware loop). v1 counted it in tProc cycles (us2cycles without
gen_ch on a sync), so there is no clock error; the step is snapped to the 399.36 MHz v2 tProc (mmlab _sweeps
.wait_sweep). xpts stay the nominal start + step * k as in v1.

Deviations from v1: v1's update() added sync_all(10 ns) between shots (after the readout and relax_delay): dropped.
v1 printed the preparation and readout strings; not printed. Reps run outermost (v2); idata/qdata are returned in
v1's flat (expts, reps, reads) order.
"""
from __future__ import annotations

import numpy as np

from experiments.MM_base import MM_base
from experiments.single_qubit.t1_cavity_mode import CavityModeT1Experiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._sweeps import v1_shot_order, wait_sweep


class CavityModeT1Program(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        mode, fock, readout = e.mode, int(e.get("fock", 1)), e.get("readout", "map")
        if mode == "manipulate":
            if fock not in (1, 2):
                raise ValueError(f"fock must be 1 or 2 for mode 'manipulate'; got {fock}")
            prep_str = self.prep_man_fock_state(man_no=e.get("man_mode_idx", 1), state=str(fock))
            to_man_str = []
        elif mode == "storage":
            if fock != 1:
                raise ValueError(f"fock must be 1 for mode 'storage'; got {fock}")
            prep_str = self.prep_storage_cardinal("1", e.storage_mode_idx)
            to_man_str = prep_str[-1:]
        else:
            raise ValueError(f"Unknown mode '{mode}'. Use 'manipulate' or 'storage'.")
        if readout == "map":
            if fock != 1:
                raise ValueError("readout 'map' measures P1 + P2 for fock=2; use readout='parity'")
            post_str = prep_str[::-1]
        elif readout == "parity":
            post_str = to_man_str + self.get_parity_str(e.get("man_mode_no", 1), second_phase=180)
        else:
            raise ValueError(f"Unknown readout '{readout}'. Use 'map' or 'parity'.")
        self.prep_str, self.post_str = prep_str, post_str
        self.prep_pulse = self.get_prepulse_creator(prep_str).pulse.tolist()
        self.post_pulse = self.get_prepulse_creator(post_str).pulse.tolist()
        mid = e.get("mid_pulse")
        self.mid_pulse = (None if not mid else
                          self.get_prepulse_creator(mid).pulse.tolist() if e.get("mid_gate_based", True) else mid)
        self.add_loop("wait", int(e.expts))
        self.wait = wait_sweep(self, "wait", float(e.start), float(e.step), int(e.expts))
        self.delay_auto(200 / HW.V1_TPROC_MHZ)                            # v1 sync_all(200)

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.custom_pulse(cfg, self.prep_pulse, prefix="prep_")
        self.delay_auto()
        self.delay(self.wait, tag="wait")
        self.delay_auto()
        if self.mid_pulse is not None:
            self.custom_pulse(cfg, self.mid_pulse, prefix="mid_")
            self.delay_auto()
        self.custom_pulse(cfg, self.post_pulse, prefix="post_")
        self.measure_wrapper()


class CavityModeT1Experiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        prog = CavityModeT1Program(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][-1], avgq[0][-1]          # readout 0, last read (after any reset lanes)
        I, Q = prog.collect_shots()
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq,
                         amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq),
                         idata=v1_shot_order(I), qdata=v1_shot_order(Q))
        return self.data
