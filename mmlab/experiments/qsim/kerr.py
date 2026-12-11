"""Kerr engineering programs on tProc v2. v1: experiments/qsim/kerr.py (KerrCavityRamseyExperiment: analyze and
display inherited).

* KerrEngBaseProgram.core_pulses: one flat_top row through custom_pulse (prefix 'kerr_'): f_ge + kerr_detune MHz,
  kerr_gain DAC, kerr_length us, phase 0, the qubit line, ramp sigma device.qubit.ramp_sigma.
* KerrStarkProgram: body() plays nothing (v1: `pass`).
* KerrWaitProgram.core_pulses: a wait of wait_us_time us.
* KerrCavityRamseyProgram: v1's own initialize and body (not the template's), in v1's order: reset_and_sync;
  [active_reset]; [prepulse: pre_sweep_pulse, gate-based or a raw table]; [user_defined_pulse: (qubit ge pi if
  prep_e_first) the user pulse on the line selected by user_defined_pulse[5] (0 sideband, 1 flux_low, 2 qubit,
  3 flux_high, 4 manipulate), Gaussian (4 sigma) when its length is 0 else flat_top, gain displace_gain if set];
  [storage_ramsey: the M<man_mode_no>-S<n> pi | coupler_ramsey: custom_coupler_pulse | man_ramsey: the M<n> pi];
  the Kerr drive per kerr_drive_type ('man-coupler' flux_low at M1-C + detune, 'qubit', 'man-qubit' sideband at
  fn-gn+1 + detune, None: a wait of kerr_length); [echoes]; the second Ramsey pulse; [user pulse again at phase
  ramsey_freq * kerr_length * 360]; [postpulse]; parity pulse (parity_meas) or, with user_defined_pulse, the slow
  ge pi; measure_wrapper.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py and custom_pulse (mmlab/base.py). v1's __init__ copied reps and
  rounds into cfg; the v2 base reads cfg.expt.
* Second Ramsey pulse (storage_ramsey, coupler_ramsey, man_ramsey), kept from v1: v1 called `pulse(ch)` with no
  register writes, which replays whatever was last written to that line's registers: the swap, or a later pulse on the
  same line (the Kerr drive when it shares the line, an echo pulse). The port replays the last pulse played on that
  line in program order, so the same pulse; without a phase advance (v1's phase-register update is commented out).
  If nothing has played on that line, v2 raises (v1 would replay power-up registers).
* Kept from v1 (failures): qubit_drive_pulse[0] True in KerrEngBaseProgram read self.qTest before setting it
  (AttributeError); echoes without storage_ramsey or man_ramsey failed in initialize (no echo table: NameError);
  a user_defined_pulse[5] other than 0-4 printed and then failed. v2 raises ValueError in all three. echoes with
  man_ramsey call MM_dual_rail_base.prep_man_photon(man_no=, hpi=True), which takes no `hpi` (TypeError), on v1 and
  here alike.
* v1 printed 'pre pulse', 'gate based prepulse', 'prep e first' at every compile; v2 does not.
* The slow ge pi readout plays flat_top only (the type of slow_pi_ge in the configs, 4-sigma ramp as v1's add_gauss);
  another type raises instead of guessing what v1 qick would have done with `length` on it.
* KerrStarkProgram plays no readout: QsimExperiment refuses it (0 triggers for the expected lanes); v1 could not
  acquire it either.
* phase_update_channel (v1: computed, used only by commented-out code) is not computed.
"""
from __future__ import annotations

from experiments.MM_base import MM_base
from experiments.MM_dual_rail_base import MM_dual_rail_base
from experiments.qsim.kerr import KerrCavityRamseyExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.experiments.qsim.qsim_base import INIT_SYNC_V1_CYCLES, QsimExperiment, QsimProgram


class KerrEngBaseProgram(QsimProgram):
    def initialize(self):
        super().initialize()
        qd = self.cfg.expt.get("qubit_drive_pulse")
        if qd is not None and qd[0]:
            raise ValueError("qubit_drive_pulse[0] True: v1 KerrEngBaseProgram failed here (it read self.qTest "
                             "before setting it); not ported")

    def core_pulses(self):
        q = 0
        e = self.cfg.expt
        table = [[self.cfg.device.qubit.f_ge[q] + e.kerr_detune], [e.kerr_gain], [e.kerr_length], [0],
                 [self.qubit_chs[q]], ['flat_top'], [self.cfg.device.qubit.ramp_sigma[q]]]
        self.custom_pulse(self.cfg, table, prefix='kerr_')


class KerrStarkProgram(KerrEngBaseProgram):
    def body(self):
        pass


class KerrWaitProgram(QsimProgram):
    def core_pulses(self):
        self.delay_auto(float(self.cfg.expt.wait_us_time))


class KerrCavityRamseyProgram(KerrEngBaseProgram):
    CAVITY_LINES = {1: "flux_low_ch", 2: "qubit_chs", 3: "flux_high_ch", 0: "f0g1_ch", 4: "man_ch"}

    def initialize(self):
        cfg = self.cfg
        e = cfg.expt
        self.MM_base_initialize()
        q = 0
        self.swap_ds = cfg.device.storage._ds_storage
        sel = e.user_defined_pulse[5]
        if sel not in self.CAVITY_LINES:
            raise ValueError(f"cant handle channel {sel} (v1 printed this and failed later)")
        self.cavity_ch = getattr(self, self.CAVITY_LINES[sel])

        if e.storage_ramsey[0]:
            self.creator = self.get_prepulse_creator([['storage', f"M{e.man_mode_no}-S{e.storage_ramsey[1]}", 'pi', 0]])
            self.flux_ch = self.creator.pulse.tolist()[4]
        if e.man_ramsey[0]:
            self.creator = self.get_prepulse_creator([['man', f"M{e.man_ramsey[1]}", 'pi', 0]])
        if e.coupler_ramsey:
            self.flux_ch = self.flux_low_ch if e.custom_coupler_pulse[0][0] < 1000 else self.flux_high_ch
        if e.echoes[0]:
            dummy = MM_dual_rail_base(cfg, self.soccfg)
            if e.storage_ramsey[0]:
                prep = dummy.prep_random_state_mode(3, e.storage_ramsey[1])
            elif e.man_ramsey[0]:
                prep = dummy.prep_man_photon(man_no=e.man_ramsey[1], hpi=True)
            else:
                raise ValueError("echoes without storage_ramsey or man_ramsey: v1 failed here (no echo table); "
                                 "not ported")
            self.echo_pulse = self.get_prepulse_creator(prep[::-1] + prep).pulse.tolist()

        if e.user_defined_pulse[0]:
            ch = self._ch(self.cavity_ch[q])
            self.user_ch = ch
            self.user_freq = e.user_defined_pulse[1]
            self.user_gain = e.displace_gain if 'displace_gain' in e else e.user_defined_pulse[2]
            self.user_length = float(e.user_defined_pulse[4])
            self.user_env = self._gauss_env(ch, float(e.user_defined_pulse[3]), 4)
            if self.user_length == 0 or self.us2cycles(self.user_length, gen_ch=ch) == 0:   # v1: length in cycles == 0
                self.user_length = 0

        slow = cfg.device.qubit.pulses.slow_pi_ge
        self.slow_env = self._gauss_env(self._ch(self.qubit_chs[q]), float(slow.sigma[q]), 4)
        self.delay_auto(INIT_SYNC_V1_CYCLES / HW.V1_TPROC_MHZ)
        self.parity_meas_pulse = self.get_parity_str(e.man_mode_no, return_pulse=True, second_phase=180, fast=False)

    def _user_pulse(self, phase_deg):
        name = self._name("user_test")
        kw = dict(ch=self.user_ch, name=name, envelope=self.user_env, freq=self.user_freq,
                  phase=float(phase_deg) % 360, gain=self.g(self.user_gain, self.user_ch))
        if self.user_length == 0:
            self.add_pulse(style="arb", **kw)
        else:
            self.add_pulse(style="flat_top", length=self.user_length, **kw)
        self.pulse(ch=self.user_ch, name=name, t="auto")

    def _replay_last(self, ch):
        """v1 pulse(ch) without register writes: replay the last pulse played on that line."""
        ch = self._ch(ch)
        for m in reversed(self.macro_list):
            if type(m).__name__ == "Pulse" and m.ch == ch:
                self.pulse(ch=ch, name=m.name, t="auto")
                return m.name
        raise ValueError(f"second Ramsey pulse: nothing has played on gen {ch} yet (v1 replayed its registers)")

    def body(self):
        cfg = self.cfg
        e = cfg.expt
        q = self.qubits[0]
        self.reset_and_sync()
        if e.get('active_reset', False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if e.prepulse:
            if e.gate_based:
                self.custom_pulse(cfg, self.get_prepulse_creator(e.pre_sweep_pulse).pulse.tolist(), prefix='pre_')
            else:
                self.custom_pulse(cfg, e.pre_sweep_pulse, prefix='pre_')

        if cfg.user_defined_pulse[0]:
            if e.get("prep_e_first", False):
                self.custom_pulse(cfg, self.get_prepulse_creator([['qubit', 'ge', 'pi', 0]]).pulse.tolist(),
                                  prefix='pre')
            self._user_pulse(0)
            self.delay_auto()

        if e.storage_ramsey[0]:
            self.custom_pulse(cfg, self.creator.pulse, prefix='Storage' + str(e.storage_ramsey[1]))
            self.delay_auto()
        elif e.coupler_ramsey:
            self.custom_pulse(cfg, e.custom_coupler_pulse, prefix='CustomCoupler')
            self.delay_auto()
        elif e.man_ramsey[0]:
            self.custom_pulse(cfg, self.creator.pulse, prefix='Manipulate' + str(e.man_ramsey[1]))
            self.delay_auto()
        self.delay_auto()

        kind = e.get('kerr_drive_type', None)
        if kind == 'man-coupler':
            kerr = [[self.swap_ds.get_freq('M1-C') + e.kerr_detune], [e.kerr_gain], [e.kerr_length], [0],
                    [cfg.hw.soc.dacs.flux_low.ch[0]], ['flat_top'], [0.005]]
        elif kind == 'qubit':
            kerr = [[cfg.device.qubit.f_ge[q] + e.kerr_detune], [e.kerr_gain], [e.kerr_length], [0],
                    [self.qubit_chs[q]], ['flat_top'], [cfg.device.qubit.ramp_sigma[q]]]
        elif kind == 'man-qubit':
            kerr = [[cfg.device.multiphoton['pi']['fn-gn+1']['frequency'][0] + e.kerr_detune], [e.kerr_gain],
                    [e.kerr_length], [0], [self.f0g1_ch], ['flat_top'], [cfg.device.qubit.ramp_sigma[q]]]
        elif kind is None:
            kerr = [[0], [0], [e.kerr_length], [0], [self.f0g1_ch], ['const'], [0]]
        else:
            raise AssertionError(f"invalid kerr drive type {kind}")
        self.custom_pulse(cfg, kerr, prefix='KerrEng_')
        self.delay_auto()

        if e.echoes[0]:
            for _ in range(e.echoes[1]):
                self.custom_pulse(cfg, self.echo_pulse, prefix='Echo')

        if e.storage_ramsey[0] or e.coupler_ramsey:
            self._replay_last(self.flux_ch[q])
            self.delay_auto()
        elif e.man_ramsey[0]:
            self._replay_last(self.cavity_ch[q])
            self.delay_auto()

        if cfg.user_defined_pulse[0]:
            self._user_pulse(e.ramsey_freq * e.kerr_length * 360)
            self.delay_auto()

        self.delay_auto()
        if e.postpulse:
            if e.gate_based:
                self.custom_pulse(cfg, self.get_prepulse_creator(e.post_sweep_pulse).pulse.tolist(), prefix='post_')
            else:
                self.custom_pulse(cfg, e.post_sweep_pulse, prefix='post_')

        if not cfg.user_defined_pulse[0]:
            if e.parity_meas:
                self.custom_pulse(cfg, self.parity_meas_pulse, prefix='ParityMeas')
        else:
            slow = cfg.device.qubit.pulses.slow_pi_ge
            if slow.type[q] != 'flat_top':
                raise ValueError(f"slow_pi_ge type {slow.type[q]!r}: the v2 port plays the slow ge pi readout as "
                                 "flat_top only")
            ch = self._ch(self.qubit_chs[q])
            self.add_pulse(ch=ch, name="slow_pi_ge", style="flat_top", envelope=self.slow_env,
                           freq=cfg.device.qubit.f_ge[q], phase=0, gain=self.g(slow.gain[q], ch),
                           length=float(slow.length[q]))
            self.pulse(ch=ch, name="slow_pi_ge", t="auto")
        self.measure_wrapper()


class KerrCavityRamseyExperiment(QsimExperiment, _V1Experiment):
    default_program = KerrCavityRamseyProgram
