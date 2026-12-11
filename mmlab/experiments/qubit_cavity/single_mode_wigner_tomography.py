"""1-mode Wigner tomography and process tomography on tProc v2. v1: experiments/qubit_cavity/single_mode_wigner_tomography.py
(analyze, reconstruct, display, save_data and the sigma_z helpers are v1's, inherited or imported).

WignerTomography1ModeProgram, per shot (as v1): phase reset, [active reset], [prepulse: gate-based table or raw table],
[sigma_z probe: 'reset' -> readout + conditional ge pi (parity_active_reset without parity); 'postselect' -> bare
readout (with a manipulate parity pulse first when measure_parity)], [unless sigma_z_mode == 'measure': displacement
on the manipulate line (4-sigma Gaussian, device.manipulate displace_sigma / f_ge of man_mode_no, gain expt.amp_placeholder
DAC units, phase expt.phase_placeholder deg), sync, parity (play_parity_pulse(man_mode_idx, phase_second_pulse,
parity_fast))], measure_wrapper.
ProcessTomographyProgram, per shot (as v1): phase reset, [active reset], [state_prep], [sigma_z probe], repeat_count x
([prepulse], [wait_time], [postpulse], [parity_shot: parity, readout, conditional pi]), displacement, sync, parity,
measure_wrapper.
The Experiments run one program per displacement (and per pulse_correction phase), as v1, and keep v1's data keys and
shapes: i0/q0 per program (1, reps * read_num) in v1 order (shot by shot, reads within a shot), the last round only.

Optimal control in WignerTomography1Mode, as v1: (1) an 'opt_cont' row in pre_sweep_pulse without IQ_table plays the
canonical npz (base custom_pulse); (2) opt_pulse ([['optimal_control', enc, state, [idx]]], what the closed loop sends)
with IQ_table: the inline envelope is loaded in _initialize by load_opt_ctrl_pulse and played after the prepulse by
custom_pulse(waveform_preload=...); (3) IQ_table without opt_pulse but with an opt_cont row in a raw pre_sweep_pulse:
the prepulse plays the inline envelope (v1 failed here with an AttributeError, prepulse_creator2 has no 'opt_cont'; the
base reads the row as ['optimal_control', enc, state, [0]]). v1's ValueError for an IQ_table without opt_pulse and
without an opt_cont row is kept. Scaling as v1 (base load_opt_ctrl_pulse: no normalisation, Q negated).

Deviations from v1, and v1 behaviour kept although it looks wrong
* ProcessTomography: v1 loaded opt_pulse / IQ_table waveforms in initialize() and never played them. v2 does not load
  them (the played sequence is the same) and warns. v1's ValueError for an IQ_table without opt_pulse is kept.
* Kept from v1: ProcessTomography stores avgi/avgq of the FIRST read of each program (v1 avgi[0][0]), which is an
  active-reset lane when active_reset is on; the Wigner experiment stores the last read (or the pre-selected mean).
* Kept from v1: ProcessTomography's displacement gain is int(|alpha| / gain_to_alpha * displace_sigma /
  displace_length) (the Wigner one has no displace_sigma / displace_length factor); its 'postselect' sigma_z probe never
  plays a parity pulse (measure_parity is not read there), and parity_shot uses manipulate 1 (v1 default man_idx).
* Kept from v1: play_parity_pulse is called with man_mode_idx (0-based) and indexes the manipulate lists with it; its
  first pi/2 plays at t='auto' on the qubit line (base, docs/labdev/port.md).
* The number of triggers of each compiled program must equal v1's lane_layout read_num, else acquire raises (v1
  trusted the count). An amp_placeholder above 32766 DAC units raises (v1 wrote it to the register).
* Timing literals as docs/labdev/port.md: the 200-cycle sync at the end of initialize() is 200 / 430.08 MHz; waits are
  in us (v1 tProc cycles, 2.325 ns grid; v2 2.504 ns).
No v1 length-clock bug here: v1 converted the displacement sigma with the manipulate generator's clock.
"""
from __future__ import annotations

import warnings
from copy import deepcopy

import numpy as np
from tqdm import tqdm

from slab import AttrDict
from experiments.MM_base import MM_base
from experiments.qubit_cavity import single_mode_wigner_tomography as _v1
from experiments.qubit_cavity.single_mode_wigner_tomography import (  # noqa: F401  (v1's helpers, re-exported)
    _compute_sigma_z,
    _sigma_z_filter_map,
    _sigma_z_lane_shots,
)
from fitting.fit_display_classes import GeneralFitting
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments._lanes import check_reads, flat_shots

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ          # v1 sync_all(200), v1 tProc cycles


class _WignerProgramBase(MMProgramV2):
    """Displacement + parity readout shared by the two programs (v1 had the same code in both)."""
    _pre_selection_filtering = True

    def _setup_displacement(self):
        e = self.cfg.expt
        self.man_mode_idx = e.get("man_mode_no", 1) - 1
        man = self.cfg.device.manipulate
        self.f_cavity = float(man.f_ge[self.man_mode_idx])                    # MHz (v1: register)
        self.displace_ch = self._ch(self.man_ch[self.man_mode_idx])
        if self.displace_ch is None:
            self._unmapped("manipulate")
        self.displace_sigma = float(man.displace_sigma[self.man_mode_idx])    # us (v1: generator cycles)
        self.displace_env = self._gauss_env(self.displace_ch, self.displace_sigma, 4)

    def _displace_and_parity(self):
        e = self.cfg.expt
        name = self._name("displace")
        self.add_pulse(ch=self.displace_ch, name=name, style="arb", envelope=self.displace_env, freq=self.f_cavity,
                       phase=float(e.phase_placeholder) % 360, gain=self.g(int(e.amp_placeholder), self.displace_ch))
        self.pulse(ch=self.displace_ch, name=name, t="auto")                # v1 setup_and_pulse (t='auto')
        self.delay_auto()                                                   # v1 sync_all()
        self.play_parity_pulse(self.man_mode_idx, second_phase=e.phase_second_pulse, fast=e.parity_fast)

    def _table(self, cfg, table, gate_based):
        return self.get_prepulse_creator(table).pulse.tolist() if gate_based else table

    def collect_shots(self):
        """v1 layout: (1, reps * read_num), shot by shot, reads within a shot (last round)."""
        i, q = flat_shots(self)
        return i.reshape(1, -1), q.reshape(1, -1)


class WignerTomography1ModeProgram(_WignerProgramBase):
    def _initialize(self, cfg):
        e = cfg.expt
        opt_cont_rows = []
        if not e.get("opt_pulse") and e.get("IQ_table") is not None:
            shapes = e.pre_sweep_pulse[5] if (e.get("prepulse") and e.get("pre_sweep_pulse")) else []
            opt_cont_rows = [s for s in shapes if isinstance(s, list) and s and s[0] == "opt_cont"]
            if not opt_cont_rows:
                raise ValueError(
                    "cfg.expt.IQ_table is set but cfg.expt.opt_pulse is not, and no ['opt_cont', enc, state] row was "
                    "found in cfg.expt.pre_sweep_pulse (v1 check)")
        self.MM_base_initialize()
        self._setup_displacement()
        self.delay_auto(INIT_SYNC_US)
        self.waveforms_opt_ctrl = self.waveforms_opt_ctrl_prepulse = None
        if e.get("opt_pulse"):
            self.waveforms_opt_ctrl = self.load_opt_ctrl_pulse(pulse_conf=e.opt_pulse, IQ_table=e.get("IQ_table"))
        elif opt_cont_rows:
            self.waveforms_opt_ctrl_prepulse = self.load_opt_ctrl_pulse(pulse_conf=[opt_cont_rows[0]],
                                                                        IQ_table=e.IQ_table)

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if e.prepulse:
            if e.gate_based:
                self.custom_pulse(cfg, self._table(cfg, e.pre_sweep_pulse, True), prefix="pre_")
            else:
                self.custom_pulse(cfg, e.pre_sweep_pulse, prefix="pre_", sync_zero_const=True,
                                  waveform_preload=self.waveforms_opt_ctrl_prepulse)
        if e.get("opt_pulse"):
            self.custom_pulse(cfg, self.get_prepulse_creator(e.opt_pulse).pulse.tolist(),
                              waveform_preload=self.waveforms_opt_ctrl)
        mode = MM_base.lane_layout(cfg)["sigma_z_mode"]
        if mode == "reset":
            self.parity_active_reset(register_label="sigmaz_reset", play_parity=False,
                                     man_idx=self.man_mode_idx + 1, final_sync=False)
        elif mode == "postselect":
            self.post_selection_measure(parity=e.get("measure_parity", False), man_idx=self.man_mode_idx + 1,
                                        parity_fast=e.get("parity_fast", False), prefix="sigmaz_")
        if mode != "measure":
            self._displace_and_parity()
        self.measure_wrapper()


class WignerTomography1ModeExperiment(_v1.WignerTomography1ModeExperiment):
    def _run(self, cfg, read_num):
        prog = WignerTomography1ModeProgram(soccfg=self.soccfg, cfg=cfg)
        check_reads(prog, read_num)
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
        return prog, avgi, avgq, prog.collect_shots()

    def _measure_sigma_z_once(self):
        """v1: one sigma_z run (prep -> readout, no displacement/parity), herald-masked, confusion-corrected."""
        cfg_sz = AttrDict(deepcopy(self.cfg))
        cfg_sz.expt.sigma_z_mode = "measure"
        cfg_sz.expt.phase_second_pulse = 180
        cfg_sz.expt.amp_placeholder = 0
        cfg_sz.expt.phase_placeholder = 0.0
        layout = MM_base.lane_layout(cfg_sz)
        _, _, _, (i0, _) = self._run(cfg_sz, layout["read_num"])
        threshold = self.cfg.device.readout.threshold[0]
        lane = _sigma_z_lane_shots(i0, layout["read_num"], layout["idx_sigma_z"],
                                   idx_pre_selection=layout["idx_pre_selection_list"], threshold=threshold)
        return _compute_sigma_z(lane, threshold, self.cfg)

    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        self.pulse_correction = e.get("pulse_correction", False)
        e.parity_fast = e.get("parity_fast", False)
        if e.get("measure_parity", False) and str(e.get("sigma_z_mode", "off")).lower() in ("off", "none"):
            e.sigma_z_mode = "postselect"
        read_num = MM_base.lane_layout(self.cfg)["read_num"]

        if "alpha_list" in e:
            a2 = np.array(e.alpha_list)
            alpha_list = a2[:, 0] + 1j * a2[:, 1]
        else:
            alpha_list = np.load(e["displacement_path"])
        self.man_mode_idx = e.get("man_mode_no", 1) - 1
        gain2alpha = self.cfg.device.manipulate.gain_to_alpha[self.man_mode_idx]

        data = {"alpha": [], "avgi": [], "avgq": [], "amps": [], "phases": [], "i0": [], "q0": []}
        self.sigma_z_mode = MM_base.lane_layout(self.cfg)["sigma_z_mode"]
        if self.sigma_z_mode == "measure":
            sz, sz_raw = self._measure_sigma_z_once()
            data["sigma_z"] = np.nan if sz is None else sz
            data["sigma_z_raw"] = np.nan if sz_raw is None else sz_raw
            e.sigma_z_mode = "off"
            read_num = MM_base.lane_layout(self.cfg)["read_num"]

        pre_selection = e.get("active_reset", False) and e.get("pre_selection_reset", False)
        threshold = self.cfg.device.readout.threshold[e.qubits[0]]

        def point():
            prog, avgi, avgq, (i0, q0) = self._run(self.cfg, read_num)
            self.prog = prog
            if pre_selection:
                ai, aq = GeneralFitting.filter_shots_per_point(i0.flatten(), q0.flatten(), read_num,
                                                               threshold=threshold, pre_selection=True, cfg=self.cfg)
            else:
                ai, aq = avgi[0][-1], avgq[0][-1]
            data["avgi"].append(ai)
            data["avgq"].append(aq)
            data["i0"].append(i0)
            data["q0"].append(q0)

        for alpha in tqdm(alpha_list, disable=not progress):
            e.phase_second_pulse = 180
            _alpha = np.conj(alpha)                                         # qick convention (v1)
            e.amp_placeholder = int(np.abs(_alpha) / gain2alpha)
            e.phase_placeholder = np.angle(_alpha) / np.pi * 180 - 90      # da/dt = -i drive (v1)
            point()
            data["alpha"].append(alpha)
            data["amps"].append(np.abs(alpha))
            data["phases"].append(np.angle(alpha))
            if self.pulse_correction:
                e.phase_second_pulse = 0
                point()

        e["expts"] = len(data["alpha"])
        for k, a in data.items():
            data[k] = np.array(a)
        self.data = data
        return data


class ProcessTomographyProgram(_WignerProgramBase):
    def _initialize(self, cfg):
        e = cfg.expt
        if e.get("opt_pulse"):
            warnings.warn("ProcessTomography: opt_pulse / IQ_table are not loaded on tProc v2; v1 loaded them and never "
                          "played them, so the sequence is the same", stacklevel=2)
        elif e.get("IQ_table") is not None:
            raise ValueError("cfg.expt.IQ_table is set but cfg.expt.opt_pulse is not (v1 check)")
        self.MM_base_initialize()
        self._setup_displacement()
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if e.get("state_prep"):
            self.custom_pulse(cfg, self._table(cfg, e.state_prep, e.gate_based), prefix="state_")
        mode = MM_base.lane_layout(cfg)["sigma_z_mode"]
        if mode == "reset":
            self.parity_active_reset(register_label="sigmaz_reset_pt", play_parity=False,
                                     man_idx=self.man_mode_idx + 1, final_sync=False)
        elif mode == "postselect":
            self.post_selection_measure(parity=False, prefix="sigmaz_")
        wait_us = e.get("wait_time", 0.0) or 0.0
        for k in range(int(e.get("repeat_count", 1))):
            if e.get("prepulse"):
                self.custom_pulse(cfg, self._table(cfg, e.prepulse, e.gate_based), prefix="pre_")
            if wait_us > 0:
                self.delay_auto(float(wait_us))                 # v1 sync_all(us2cycles(wait)) (tProc clock)
            if e.get("postpulse"):
                self.custom_pulse(cfg, self._table(cfg, e.postpulse, e.gate_based), prefix="post_")
            if e.get("parity_shot"):
                self.parity_active_reset(register_label=f"label_{k}", play_parity=True)
        self._displace_and_parity()
        self.measure_wrapper()


class ProcessTomographyExperiment(_v1.ProcessTomographyExperiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        if MM_base.lane_layout(self.cfg)["sigma_z_mode"] == "measure":
            raise NotImplementedError("sigma_z_mode='measure' (Tier 3) is only supported by "
                                      "WignerTomography1ModeExperiment (v1)")
        self.pulse_correction = bool(e.get("pulse_correction", False))
        self.parity_fast = bool(e.get("parity_fast", False))
        if "alpha_list" in e:
            a2 = np.array(e.alpha_list)
            alpha_list = a2[:, 0] + 1j * a2[:, 1]
        else:
            alpha_list = np.load(e["displacement_path"])
        self.man_mode_idx = e.get("man_mode_no", 1) - 1
        gain2alpha = self.cfg.device.manipulate.gain_to_alpha[self.man_mode_idx]
        displace_sigma = self.cfg.device.manipulate.displace_sigma[self.man_mode_idx]

        wait_list, repeat_list, states = self._build_wait_list(), self._build_repeat_list(), e.cardinal_states
        nS, nW, nR, nA = len(states), len(wait_list), len(repeat_list), len(alpha_list)
        pc = 2 if self.pulse_correction else 1
        shape = (nS, nW, nR, nA * pc)
        data = {"alpha": np.array(alpha_list), "wait_list": np.array(wait_list, dtype=float),
                "repeat_list": np.array(repeat_list, dtype=int),
                "avgi": np.empty(shape, dtype=float), "avgq": np.empty(shape, dtype=float),
                "amps": np.empty(shape, dtype=float), "phases": np.empty(shape, dtype=float),
                "i0": np.empty(shape, dtype=object), "q0": np.empty(shape, dtype=object)}
        soc = self.im[self.cfg.aliases.soc]

        def point(idx, amp, phase, read_num):
            prog = ProcessTomographyProgram(soccfg=self.soccfg, cfg=self.cfg)
            check_reads(prog, read_num)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(soc)
            i0, q0 = prog.collect_shots()
            data["avgi"][idx], data["avgq"][idx] = avgi[0][0], avgq[0][0]     # v1: the first read
            data["amps"][idx], data["phases"][idx] = amp, phase
            data["i0"][idx], data["q0"][idx] = i0, q0

        for si, state_prep in enumerate(states):
            for wi, wait_us in enumerate(wait_list):
                e.phase_second_pulse = 180
                e.state_prep = state_prep
                e.wait_time = float(wait_us)
                for ri, repeat_count in enumerate(repeat_list):
                    e.repeat_count = int(repeat_count)
                    read_num = MM_base.lane_layout(self.cfg)["read_num"]
                    for ai, alpha in enumerate(tqdm(alpha_list, disable=not progress)):
                        e.phase_second_pulse = 180
                        _alpha = np.conj(alpha)
                        e.amp_placeholder = int(np.abs(_alpha) / gain2alpha * displace_sigma / e.displace_length)
                        e.phase_placeholder = np.angle(_alpha) / np.pi * 180 - 90
                        point((si, wi, ri, ai * pc), np.abs(alpha), np.angle(alpha), read_num)
                        if self.pulse_correction:
                            e.phase_second_pulse = 0
                            point((si, wi, ri, ai * pc + 1), np.abs(alpha), np.angle(alpha), read_num)
        self.data = data
        return data
