"""The qsim template on tProc v2. v1: experiments/qsim/qsim_base.py (QsimProgram, QsimRProgram, QsimExperiment).

The module-level helpers (readout modes, lane counts, the two-parity classifier) are v1's, imported, not copied:
READOUT_MODES, RETIRED_READOUT_FLAGS, readout_mode, saved_readout_mode, readout_lane_count,
classify_two_parity_readouts.

Hook contract (what a port of a v1 QsimProgram subclass overrides, and when the base calls it)
-----------------------------------------------------------------------------------------------
v2 calls `_initialize(cfg)` once and `_body(cfg)` per shot. Here they only call the v1 hook names, so a subclass
overrides the same methods as in v1, in v2 idioms (add_pulse / pulse / delay_auto, MHz, us, degrees, DAC gains):

  initialize()      MM_base_initialize(); swap_ds = cfg.device.storage._ds_floquet; retrieve_swap_parameters();
                    man_mode_idx = man_mode_no - 1; _initialize_floquet_pulses(); displace_man(setup=True) if the
                    readout is 'wigner' or init_alpha is set; delay 200 v1 cycles. A subclass calls super().initialize()
                    first and then declares its own pulses (and, in QsimRProgram, its QickSweep1D("expts", ...)).
  body()            the template, in v1's order:
                      reset_and_sync(); [active_reset(**get_active_reset_params), pre_relax_delay];
                      [parity_check: play_parity_pulse, readout, (ge pi if |phase_second_pulse| < 90), reset_and_sync];
                      [prepulse: init_fock (ge, ef, M f0-g1 [, storage]) | multiphoton_prep | prep_man_fock_state
                       (+ do_crude_comp) | displace_man(init_alpha) [+ storage]];
                      core_pulses();
                      [postpulse: storage ro_stor -> M, for readout 'qubit' M -> qubit (f0-g1) [+ ef pi]];
                      readout: play_parity_pulse | multi_parity_readout | displace_man + play_parity_pulse | slow pi;
                      measure_wrapper().
  core_pulses()     the experiment itself (default: 0.1 us wait).
  prep_man_fock_state(man_no, state, broadband)   v1's QsimProgram version (pure table code, borrowed as is).
  multi_parity_readout(...), displace_man(...), retrieve_swap_parameters(), _initialize_floquet_pulses()
                    rewritten here; same names and arguments as v1.
  readouts_per_shot(cfg)   classmethod, as v1: heralds + final readouts. QsimExperiment checks it against the
                    triggers the compiled program really has.

Floquet pulse arguments in v2 units: `m1s_kwargs[i]` = dict(ch, style 'flat_top' | 'arb', freq MHz, phase deg,
gain DAC units, envelope (v2 envelope name), waveform (the v1 name, for reference), length us for flat_top only).
`m1s_freq` and `m1s_freq_MHz` are both MHz, `m1s_length` us (v1: registers and generator cycles). Play them with
`play_m1s(kw, t='auto')` (v1 setup_and_pulse(**kw), t='auto') or declare once with `add_m1s_pulse(kw)` and play the
returned name (v1 set_pulse_registers(**kw) + pulse(ch)). Change a copy (`dict(self.m1s_kwargs[i])`), as v2 pulses
are declared, not written to registers.

QsimRProgram: QsimProgram plus a hardware loop "expts" (cfg.expt.expts points), added in initialize(). v1
RAverager subclasses swept registers in update(); a v2 port declares the swept parameter as QickSweep1D("expts",
start, stop) instead (gains through self.gsweep). `xpts()` gives v1's start + step * k; `collect_shots_v1()` the shots
in v1's RAverager order (expts, reps, reads).

Deviations from v1 (and v1 behaviour kept although it looks wrong)
------------------------------------------------------------------
* Timing: v1 timing literals convert as in docs/labdev/port.md (sync_all(t) -> delay_auto(t); the 200-cycle sync at
  the end of initialize() is 200 / 430.08 MHz = 0.465 us). The parity revival waits are rounded to the v2 tProc cycle
  (2.504 ns; v1 2.325 ns).
* multi_parity_readout: v1 kept the first parity read in a register and wrote the second pi/2's phase register
  (skip or corrected phase) by a conditional jump. v2 does the same with the tProc v2 means: the I value is copied to
  a data register (`qsim_read`), and the waveform memory of the played pulse is overwritten with the corrected-phase
  copy when the condition holds (read_wmem / write_wmem), before the pulse is played. The conditional reset pi uses
  the base's feedback timing (settle 0.10 us, margin 0.10 us, docs/labdev/port.md) instead of v1's
  "as soon as the read returns". v1 cond_op '>' (phase_second_pulse <= 90) becomes the v2 test I - thr >= 0: it
  differs from v1 only when I equals the threshold exactly.
* Kept from v1: multi_parity_readout always uses manipulate 1 (man_idx=1 default, not man_mode_no); the second
  parity waits half the revival time; for fast parity its Stark phase uses half of revival_time_fast while
  get_parity_str's first parity uses revival_time (as v1). `final_sync` is accepted and ignored (v1 computed it, unused).
* Kept from v1: play_parity_pulse is called with man_mode_idx (0-based) and indexes the manipulate lists with it.
  Its first pi/2 plays at t='auto' on the qubit line. In the Wigner readout the displacement (manipulate line, t='auto')
  and that first pi/2 (qubit line, t='auto') therefore start together, as in v1: no sync between them.
* Kept from v1: displace_man uses hw.soc.dacs.manipulate_in.ch[man_mode_idx]; with man_mode_no=2 and one manipulate
  line in the config it fails (IndexError), as v1. The displacement gain is int(|alpha| / gain_to_alpha) DAC units.
* Kept from v1: flat_top Floquet rows use device.manipulate.ramp_sigma (6 sigma) for their ramps, not the dataset's
  ramp_sigma column (which only preload_flattop rows use). Gauss rows use floquet_gauss_sigma or the dataset sigma.
* Kept from v1: bare swaps use M1 unless storage_man_modes is set (old configs); multiparity readout ignores
  man_mode_no; the parity_check path requires phase_second_pulse and parity_fast in cfg.expt.
* QsimRProgram: v1 had no displace_man there, so 'wigner' readout and init_alpha failed (AttributeError); v2 refuses
  them when the program is built.
* QsimExperiment: shots are returned in v1's flat order (shot by shot, reads within a shot), so the v1 analysis
  (filter_shots_per_point, classify_two_parity_readouts, analyze_multiparity) reads them unchanged. The number of
  triggers of the compiled program must equal readouts_per_shot(cfg), else acquire raises (v1 trusted the count).
  normalize=True is not ported (normalize_calib runs v1 programs). expt_params=None is accepted as {} (station path).
* Gauss envelopes are declared in us (sigma and length rounded by qick 0.2.450), as everywhere in mmlab.
"""
from __future__ import annotations

import importlib
from itertools import product

import numpy as np
from qick.asm_v2 import QickParam
from tqdm import tqdm

from slab import AttrDict
from experiments.floquet_timing import floquet_row_names
from experiments.MM_base import MM_base, multiphoton_prep
from experiments.qsim import qsim_base as _v1
from experiments.qsim.qsim_base import (  # noqa: F401  (re-exported: the v1 helpers are the helpers of this module)
    READOUT_MODES,
    RETIRED_READOUT_FLAGS,
    _herald_readouts,
    classify_two_parity_readouts,
    readout_lane_count,
    readout_mode,
    saved_readout_mode,
)
from experiments.qsim.utils import ensure_list_in_cfg
from fitting.fit_display_classes import GeneralFitting
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._sweeps import v1_shot_order

FLUX_HIGH_THRESHOLD_MHZ = 1800          # v1 retrieve_swap_parameters: below -> flux_low line, else flux_high
INIT_SYNC_V1_CYCLES = 200               # v1 initialize(): sync_all(200)
WAIT_AFTER_RESET_US = 2.0               # v1 multi_parity_readout / parity_check


class QsimProgram(MMProgramV2):
    """v1 QsimProgram on tProc v2. See the module docstring for the hook contract."""

    _pre_selection_filtering = True

    def __init__(self, soccfg, cfg, **kw):
        readout_mode(AttrDict(cfg).expt)       # refuse a config it cannot play, before compiling (v1)
        super().__init__(soccfg, cfg, **kw)

    @classmethod
    def readouts_per_shot(cls, cfg):
        """-> how many readouts one shot of a new ``cfg`` plays: heralds, then the final readout (v1)."""
        return _herald_readouts(cfg) + READOUT_MODES[readout_mode(cfg.expt)]

    # ---- v2 entry points -> the v1 hooks ---------------------------------------------------------------------------
    def _initialize(self, cfg):
        self.initialize()

    def _body(self, cfg):
        self.body()

    # ---- initialisation ------------------------------------------------------------------------------------------
    def initialize(self):
        self.MM_base_initialize()
        self.swap_ds = self.cfg.device.storage._ds_floquet
        self.retrieve_swap_parameters()
        self.man_mode_idx = self.cfg.expt.get("man_mode_no", 1) - 1
        self._initialize_floquet_pulses()
        if readout_mode(self.cfg.expt) == "wigner" or "init_alpha" in self.cfg.expt:
            self.displace_man(setup=True, play=False)
        self.delay_auto(INIT_SYNC_V1_CYCLES / HW.V1_TPROC_MHZ)

    def retrieve_swap_parameters(self):
        """The selected M-S swap of each storage (Floquet dataset rows), M1 unless storage_man_modes says otherwise."""
        q = self.qubits[0]
        self.floquet_row_names = floquet_row_names(self.cfg.expt.get("storage_man_modes", {}))
        names = self.floquet_row_names
        self.m1s_pi_fracs = [self.swap_ds.get_pi_frac(n) for n in names]
        self.m1s_freq_MHz = [self.swap_ds.get_freq(n) for n in names]
        self.m1s_freq = list(self.m1s_freq_MHz)                       # v1: registers; v2: MHz
        self.m1s_is_low_freq = [self.m1s_freq_MHz[i] < FLUX_HIGH_THRESHOLD_MHZ for i in range(7)]
        self.m1s_ch = [self._ch(self.flux_low_ch[q]) if low else self._ch(self.flux_high_ch[q])
                       for low in self.m1s_is_low_freq]
        self.m1s_length = [self.swap_ds.get_len(n) for n in names]   # v1: generator cycles; v2: us
        self.m1s_gain = [self.swap_ds.get_gain(n) for n in names]    # DAC units, as v1
        self.m1s_waveform_mode = []
        for n in names:
            w = self.swap_ds.get_waveform(n)
            if w in ("gauss", "gaussian", "arb"):
                w = "gauss"
            elif w != "preload_flattop":
                w = "flat_top"
            self.m1s_waveform_mode.append(w)
        self.m1s_style = ["flat_top" if m == "flat_top" else "arb" for m in self.m1s_waveform_mode]
        self.m1s_wf_name = []
        for i, mode in enumerate(self.m1s_waveform_mode):
            suffix = "low" if self.m1s_is_low_freq[i] else "high"
            if mode == "gauss":
                self.m1s_wf_name.append(f"pi_m1s{i + 1}_gauss_{suffix}")
            elif mode == "preload_flattop":
                self.m1s_wf_name.append(f"pi_m1s{i + 1}_preload_flattop_{suffix}")
            else:
                self.m1s_wf_name.append(f"pi_m1si_{suffix}")

    def _initialize_floquet_pulses(self):
        """Declare the envelope of every Floquet row and build m1s_kwargs (v2 units, module docstring)."""
        self.m1s_envelope = []
        for i, name in enumerate(self.floquet_row_names):
            ch, mode = self.m1s_ch[i], self.m1s_waveform_mode[i]
            if ch is None:
                self._unmapped(f"flux line of {name}")
            if mode == "gauss":
                sig = self.cfg.expt.get("floquet_gauss_sigma", None)
                if sig is None:
                    sig = self.swap_ds.get_gauss_sigma(name)
                env = self._gauss_env(ch, float(sig), float(self.swap_ds.get_gauss_n_sigma(name)))
            elif mode == "preload_flattop":
                env = self._preload_flattop_env(ch, float(self.swap_ds.get_len(name)),
                                                float(self.swap_ds.get_ramp_sigma(name)))
            else:   # v1 pi_m1si_low / pi_m1si_high: device.manipulate.ramp_sigma, 6 sigma
                env = self._gauss_env(ch, float(self.ramp_sigma_us), 6)
            self.m1s_envelope.append(env)
        self.m1s_kwargs = []
        for i in range(7):
            kw = dict(ch=self.m1s_ch[i], style=self.m1s_style[i], freq=self.m1s_freq[i], phase=0,
                      gain=self.m1s_gain[i], envelope=self.m1s_envelope[i], waveform=self.m1s_wf_name[i])
            if self.m1s_style[i] != "arb":
                kw["length"] = self.m1s_length[i]
            self.m1s_kwargs.append(kw)

    def add_m1s_pulse(self, kw: dict, name: str | None = None) -> str:
        """Declare a pulse from m1s_kwargs-style arguments (gain in DAC units, or a QickParam from gsweep) -> name.
        As v1 qick: `length` on an arb row is refused (only flat_top takes a plateau length)."""
        ch, style = kw["ch"], kw["style"]
        if style != "flat_top" and "length" in kw:
            raise ValueError(f"m1s pulse on gen {ch} is style {style!r} ({kw.get('waveform')}): a length applies only "
                             "to flat_top rows (v1 qick refused it too)")
        gain = kw["gain"] if isinstance(kw["gain"], QickParam) else self.g(kw["gain"], ch)
        name = name or self._name(f"m1s{ch}")
        args = dict(ch=ch, name=name, style=style, envelope=kw["envelope"], freq=kw["freq"],
                    phase=kw.get("phase", 0), gain=gain)
        if style == "flat_top":
            args["length"] = kw["length"]
        self.add_pulse(**args)
        return name

    def play_m1s(self, kw: dict, t="auto") -> str:
        """v1 setup_and_pulse(**m1s_kwarg): declare and play (t='auto': after the last pulse on that line)."""
        name = self.add_m1s_pulse(kw)
        self.pulse(ch=kw["ch"], name=name, t=t)
        return name

    def displace_man(self, alpha=None, setup=False, play=False):
        """v1 displace_man: a 4-sigma Gaussian on the manipulate line. Call with setup=True (initialize) first."""
        if setup:
            man, i = self.cfg.device.manipulate, self.man_mode_idx
            self.gain2alpha = man.gain_to_alpha[i]
            self.f_man = man.f_ge[i]                                   # MHz (v1: register)
            self.displace_ch = self._ch(self.man_ch[i])                # v1 man_ch[man_mode_idx]
            if self.displace_ch is None:
                self._unmapped("manipulate")
            self.displace_sigma = float(man.displace_sigma[i])         # us (v1: generator cycles)
            self.displace_env = self._gauss_env(self.displace_ch, self.displace_sigma, 4)
        if play:
            assert alpha is not None
            _alpha = np.conj(alpha)                                    # qick convention (v1)
            gain = int(np.abs(_alpha) / self.gain2alpha)
            phase = np.angle(_alpha) / np.pi * 180 - 90                # da/dt = -i drive (v1)
            name = self._name("displace")
            self.add_pulse(ch=self.displace_ch, name=name, style="arb", envelope=self.displace_env, freq=self.f_man,
                           phase=phase % 360, gain=self.g(gain, self.displace_ch))
            self.pulse(ch=self.displace_ch, name=name, t="auto")

    # ---- the template ------------------------------------------------------------------------------------------
    def core_pulses(self):
        """Override: what happens between the pre- and postpulse."""
        self.delay_auto(0.1)

    def _crude_comp(self, pulse_data, prepulse_cfg):
        """v1 do_crude_comp: divide gain (or length) of the n-th f-g sideband by sqrt(n + 1). Table code, as v1."""
        e = self.cfg.expt
        fg_count = 0
        by_occurrence = e.get("fg_scale_by_occurrence", True)
        area = e.get("fg_area_comp", "gain")
        for k, p in enumerate(prepulse_cfg):
            if len(p) < 2:
                continue
            tr = p[1]
            if not (p[0] == "multiphoton" and isinstance(tr, str) and tr.startswith("f") and "-g" in tr):
                continue
            n = fg_count if by_occurrence else int(tr.split("-")[0][1:])
            factor = np.sqrt(n + 1)
            old_gain, old_length = pulse_data[1, k], pulse_data[2, k]
            if area == "gain":
                pulse_data[1, k] = int(round(old_gain / factor))
            elif area == "length":
                pulse_data[2, k] = old_length / factor
            else:
                raise ValueError("fg_area_comp must be either 'gain' or 'length'.")
            if e.get("debug", False):
                print(f"f-g compensation pulse {k}: {tr}, n={n}, factor=sqrt({n + 1})={factor:.3f}, "
                      f"gain={old_gain}->{pulse_data[1, k]}, length={old_length}->{pulse_data[2, k]}")
            fg_count += 1
        return pulse_data

    def _play_table(self, table, prefix):
        self.delay_auto()
        self.custom_pulse(self.cfg, table, prefix=prefix)
        self.delay_auto()

    def body(self):
        cfg = AttrDict(self.cfg)
        e = self.cfg.expt
        readout = readout_mode(cfg.expt)
        # Older configs used M1 for the bare swaps even when another manipulate was selected (v1).
        bare_man_mode = cfg.expt.get("man_mode_no", 1) if "storage_man_modes" in cfg.expt else 1

        self.reset_and_sync()

        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(self.cfg))
            if e.get("pre_relax_delay", 0) > 0:
                self.delay_auto(float(e.pre_relax_delay))

        init_stor, ro_stor = e.init_stor, e.ro_stor
        if e.get("parity_check", False):
            self.play_parity_pulse(self.man_mode_idx, second_phase=e.phase_second_pulse, fast=e.parity_fast)
            q = e.qubits[0]
            self.delay_auto()
            self._readout(q)
            self.wait_auto()                                   # v1 measure(wait=True)
            if np.abs(e.get("phase_second_pulse", 180)) < 90:
                self.delay_auto(WAIT_AFTER_RESET_US)
                creator = self.get_prepulse_creator([["qubit", "ge", "pi", 0]])
                self.custom_pulse(cfg, creator.pulse, prefix="pre_parity_check_reset_")
            self.delay_auto(WAIT_AFTER_RESET_US)
            self.reset_and_sync()

        if cfg.expt.prepulse:
            if type(init_stor) is int:
                init_stor = [init_stor]
            if type(init_stor) is not list:
                raise ValueError("init_stor must be int or list of int")

            if cfg.expt.init_fock:
                if "initial_m1_photon_number" in cfg.expt:
                    prepulse_cfg = multiphoton_prep(cfg, cfg.expt.initial_m1_photon_number,
                                                    cfg.expt.initial_m2_photon_number)
                else:
                    prepulse_cfg = []
                    for s in init_stor:
                        man = f"M{bare_man_mode}"
                        if s > 0:
                            storage = self.floquet_row_names[s - 1]
                            man = storage.split("-")[0]
                        prepulse_cfg += [["qubit", "ge", "pi", 0], ["qubit", "ef", "pi", 0], ["man", man, "pi", 0]]
                        if s > 0:
                            prepulse_cfg.append(["storage", storage, "pi", 0])
                self._play_table(self.get_prepulse_creator(prepulse_cfg).pulse, "pre_")

            elif cfg.expt.get("init_man_fock_state", None) is not None:
                state = cfg.expt.init_man_fock_state
                man_no = getattr(cfg.expt, "man_mode_no", 1)
                prepulse_cfg = []
                for s in init_stor:
                    prepulse_cfg += self.prep_man_fock_state(man_no, state, broadband=False)
                    if s > 0:
                        prepulse_cfg.append(["storage", f"M1-S{s}", "pi", 0])
                creator = self.get_prepulse_creator(prepulse_cfg)
                if not e.get("do_crude_comp", False):
                    self._play_table(creator.pulse, "pre_")
                else:
                    table = self._crude_comp(np.array(creator.pulse, dtype=object).copy(), prepulse_cfg)
                    if e.get("debug", False):
                        print("final compensated prep pulse table:")
                        for k, row in enumerate(table.T):
                            print(f"{k:02d}", prepulse_cfg[k] if k < len(prepulse_cfg) else None, "->", row)
                    self._play_table(table, "pre_")
            else:   # coherent state
                assert "init_alpha" in cfg.expt and cfg.expt.init_alpha
                for s in init_stor:
                    self.displace_man(alpha=cfg.expt.init_alpha, setup=False, play=True)
                    if s > 0:
                        creator = self.get_prepulse_creator([["storage", f"M1-S{s}", "pi", 0]])
                        self._play_table(creator.pulse, f"pre_{s}_")

        self.core_pulses()

        if cfg.expt.postpulse:
            readout_man = f"M{cfg.expt.get('readout_man_mode', bare_man_mode)}"
            postpulse_cfg = []
            if ro_stor > 0:
                storage = self.floquet_row_names[ro_stor - 1]
                readout_man = storage.split("-")[0]
                postpulse_cfg.append(["storage", storage, "pi", 0])
            if readout == "qubit":
                postpulse_cfg.append(["man", readout_man, "pi", 0])
                if e.get("map_to_qubit_ge", False):
                    postpulse_cfg.append(["qubit", "ef", "pi", 0])
            self._play_table(self.get_prepulse_creator(postpulse_cfg).pulse, "post_")

        if readout in ("parity", "multiparity"):
            if readout == "parity":
                self.play_parity_pulse(self.man_mode_idx, second_phase=e.get("phase_second_pulse", 180),
                                       fast=e.parity_fast)
            else:
                self.multi_parity_readout(fast=e.get("parity_fast", False))
            self.delay_auto()

        if readout == "wigner":
            self.displace_man(alpha=cfg.expt.wigner_alpha, setup=False, play=True)
            self.play_parity_pulse(self.man_mode_idx, second_phase=e.phase_second_pulse, fast=e.parity_fast)

        if readout == "slow_pi_ge":
            q = e.qubits[0]
            slow = cfg.device.qubit.pulses.slow_pi_ge
            table = [[cfg.device.qubit.f_ge[q]], [slow.gain[q]], [slow.length[q]], [0.0], [self.qubit_chs[q]],
                     [slow.type[q]], [slow.sigma[q]]]
            self.custom_pulse(cfg, table, prefix="slow_pi_ge_readout_")

        self.measure_wrapper()

    # ---- manipulate-mode pulses ----------------------------------------------------------------------------------
    prep_man_fock_state = _v1.QsimProgram.prep_man_fock_state     # pure table code (v1's override of MM_base's)

    def _copy_waves(self, src: str, dst: str):
        for ws, wd in zip(self.list_pulse_waveforms(src), self.list_pulse_waveforms(dst)):
            self.read_wmem(ws)
            self.write_wmem(wd)

    def multi_parity_readout(self, name="multiparity_readout", register_label="mpreadout", man_idx=1,
                             final_sync=False, fast=False):
        """v1 multi_parity_readout: parity, readout, conditional ge pi; then a second parity (pi/2, half the revival
        time, pi/2) whose second phase is corrected by cond_sec_phase depending on the first read. One readout here;
        the second is the caller's measure_wrapper()."""
        cfg, q = self.cfg, self.cfg.expt.qubits[0]
        qch = self._ch(self.qubit_chs)
        second_phase = self.cfg.expt.get("phase_second_pulse", 180)    # 180: even -> g
        cond_sec_phase = self.cfg.expt.get("cond_sec_phase", 90)
        skip_test = "S" if second_phase > 90 else "NS"                  # v1 cond_op '<' / '>'
        thr = self._threshold_int(q)
        reg = self.add_reg(name="qsim_read", allow_reuse=True)

        self.custom_pulse(cfg, self.get_parity_str(man_idx, return_pulse=True, second_phase=second_phase, fast=fast),
                          prefix=name)
        self._readout(q)
        settle, margin = self._settle()
        self.wait_auto(settle)
        self.delay_auto(settle + margin)
        self.read_input(self.adc_ch)
        self.write_reg(reg, "s_port_l")                                 # v1 read(0, 0, 'lower', r_read_q)
        skip_pi = self._name(register_label + "LABEL1")
        self.cond_jump(skip_pi, reg, "S", "-", thr)
        self.pulse(ch=qch, name="pi_qubit_ge", t=0)
        self.label(skip_pi)
        self.delay_auto(WAIT_AFTER_RESET_US)

        man = cfg.device.manipulate
        revival = float((man.revival_time_fast if fast else man.revival_time)[man_idx - 1]) / 2
        if fast:
            hpi = "hpi_qubit_ge_fast"
            theta_2 = (second_phase + 2 * np.pi * man.revival_stark_shift[man_idx - 1] * revival * 180 / np.pi) % 360
        else:
            hpi, theta_2 = "hpi_qubit_ge", second_phase
        theta_skip, theta_corr = theta_2 % 360, (theta_2 + cond_sec_phase) % 360
        hpi_skip = self._qubit_pulse_copy(hpi, theta_skip)
        hpi_corr = self._qubit_pulse_copy(hpi, theta_corr)
        played = self._name(f"{name}_hpi2")
        src = {"hpi_qubit_ge": (self.hpi_ge_sigma_us, self.f_ge, self.hpi_ge_gain),
               "hpi_qubit_ge_fast": (self.hpi_ge_sigma_fast_us, self.f_ge_hpi_fast, self.hpi_ge_gain_fast)}[hpi]
        self._named_arb(qch, played, src[0], 4, src[1], src[2], phase=theta_skip)
        # the second pi/2's phase: the skip copy, overwritten by the corrected copy unless the skip test holds
        self._copy_waves(hpi_skip, played)
        keep = self._name(register_label + "LABEL2")
        self.cond_jump(keep, reg, skip_test, "-", thr)
        self._copy_waves(hpi_corr, played)
        self.label(keep)

        self.pulse(ch=qch, name=hpi, t=0)
        self.delay_auto(revival)
        self.pulse(ch=qch, name=played, t=0)


class QsimRProgram(QsimProgram):
    """v1 QsimRProgram: the template with a hardware sweep, here the loop "expts" (cfg.expt.expts points).
    A subclass declares its swept parameter as QickSweep1D("expts", start, stop) after super().initialize()."""

    LOOP = "expts"

    def initialize(self):
        if readout_mode(self.cfg.expt) == "wigner" or "init_alpha" in self.cfg.expt:
            raise ValueError("QsimRProgram has no displacement (v1 had no displace_man there): 'wigner' readout and "
                             "init_alpha need QsimProgram")
        self.MM_base_initialize()
        self.swap_ds = self.cfg.device.storage._ds_floquet
        self.retrieve_swap_parameters()
        self.man_mode_idx = self.cfg.expt.get("man_mode_no", 1) - 1
        self._initialize_floquet_pulses()
        self.add_loop(self.LOOP, int(self.cfg.expt.expts))
        self.delay_auto(INIT_SYNC_V1_CYCLES / HW.V1_TPROC_MHZ)

    def xpts(self):
        e = self.cfg.expt
        return e.start + e.step * np.arange(int(e.expts))

    def collect_shots_v1(self):
        """-> (I, Q) flat, in v1 RAverager order (expts, reps, reads)."""
        i, q = self.collect_shots()
        return v1_shot_order(i), v1_shot_order(q)


class QsimExperiment(_v1.QsimExperiment):
    """v1 QsimExperiment with v2 programs: sweep_axes, shape_data, analyze*, display, save_data are v1's."""

    default_program = None

    def __init__(self, soccfg=None, path="", prefix=None, config_file=None, expt_params=None, program=None,
                 progress=None, **kwargs):
        super().__init__(soccfg=soccfg, path=path, prefix=prefix, config_file=config_file,
                         expt_params=expt_params if expt_params is not None else {},
                         program=program or self.default_program or QsimProgram, progress=progress, **kwargs)

    @property
    def ProgramClass(self):
        if getattr(self, "_ProgramClass", None) is None:
            if getattr(self, "program_module", None) is None:       # built without __init__ (tests, tools)
                self._ProgramClass = self.default_program or QsimProgram
            else:
                self._ProgramClass = getattr(importlib.import_module(self.program_module), self.program_class)
        if not issubclass(self._ProgramClass, MMProgramV2):
            raise TypeError(f"{self._ProgramClass.__module__}.{self._ProgramClass.__name__} is a tProc v1 program; "
                            "the v2 QsimExperiment runs mmlab ports (mmlab.experiments.qsim...)")
        return self._ProgramClass

    def acquire(self, progress=False, debug=False):
        """v1 acquire: one program per sweep point, raw shots kept; the science lane is the last one; with active
        reset and pre_selection_reset a point keeps only the shots whose herald found the qubit in g."""
        if self.cfg.expt.get("normalize", False):
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        ensure_list_in_cfg(self.cfg)
        read_num = self.ProgramClass.readouts_per_shot(self.cfg)
        self.cfg.read_num = read_num

        axes = self.sweep_axes()
        self.outer_param = axes[0][0]
        self.inner_param = axes[1][0] if len(axes) > 1 else "dummy"
        pre_select = self.cfg.expt.get("active_reset", False) and self.cfg.expt.get("pre_selection_reset", False)
        threshold = self.cfg.device.readout.threshold[self.cfg.expt.qubits[0]]
        soc = self.im[self.cfg.aliases.soc]

        points = dict(avgi=[], avgq=[], idata=[], qdata=[])
        for outer in tqdm(axes[0][1], disable=not progress):
            for inner in product(*(values for _, values in axes[1:])):
                for (key, _), value in zip(axes, (outer,) + inner):
                    self.cfg.expt[key] = value
                self.prog = self.ProgramClass(soccfg=self.soccfg, cfg=self.cfg)
                trigs = [ro["trigs"] for ro in self.prog.ro_chs.values()]
                if trigs != [read_num]:
                    raise RuntimeError(f"{type(self.prog).__name__} triggers {trigs} readouts per shot, "
                                       f"readouts_per_shot says {read_num}: the lanes would be misread")
                avgi, avgq = self.prog.acquire_iq(soc)
                i_shots, q_shots = self.prog.collect_shots()
                idata, qdata = i_shots.ravel(), q_shots.ravel()     # v1 order: shot by shot, reads within a shot
                if pre_select:
                    avgi, avgq = GeneralFitting.filter_shots_per_point(
                        idata, qdata, read_num, threshold=threshold, pre_selection=True)
                else:
                    avgi, avgq = avgi[0][-1], avgq[0][-1]
                points["avgi"].append(avgi)
                points["avgq"].append(avgq)
                points["idata"].append(idata)
                points["qdata"].append(qdata)

        data = self.shape_data(axes, points)
        if self.cfg.expt.get("parity_check", False):
            start = 0
            if self.cfg.expt.get("active_reset", False):
                start += MM_base.active_reset_read_num(**MM_base.get_active_reset_params(self.cfg))
            data["parity_idata"] = np.asarray(data["idata"])[..., start::read_num]
            data["parity_qdata"] = np.asarray(data["qdata"])[..., start::read_num]
        self.data = data
        return data
