"""Flux-excursion diagnostics on tProc v2. v1: experiments/qsim/flux_excursion_transition_debugging.py (a program
only; run it with QsimExperiment, `program=FluxExcursionTransitionDebuggingProgram`).

FluxExcursionTransitionDebuggingProgram: the template; initialize() declares the flux_low line again with
expt.kerr_nqz (default: the config's Nyquist zone). core_pulses, in v1's order and with v1's flags:
* default: [M1 photon (prep_man_photon(1), prefix 'prep_man_1'), unless prepulse or skip_prep_man], sync;
  [the Kerr pulse, unless skip_kerr_pulse], sync; [M1 -> f0g1 pi, ef pi (skip_ef: only the first), unless the
  readout is 'wigner' or skip_man_conv], sync; [skip_man_conv and not skip_gef: ef pi, ge pi], sync;
* only_flux_excursion: sync, [excite_qubit: ge pi], [the Kerr pulse], sync;
* skip_all: a sync only.
The Kerr pulse is on flux_low at kerr_freq MHz, kerr_gain DAC, phase 0: with use_flat_top (default) a custom_pulse
flat_top row (plateau kerr_length us, ramps flat_top_sigma us, default 0.005; 6 sigma on the flux line), else a
const pulse with phase reset (phrst) of kerr_length, at t='auto'.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py and custom_pulse (mmlab/base.py).
* v1 clock bug, kept by default: the const Kerr pulse's length was us2cycles(kerr_length) without gen_ch, tProc
  cycles (430.08 MHz) written to the flux generator's length register (generator cycles, 399.36 MHz): it played 7.7%
  long. The port plays v1's length unless expt.kerr_v1_length_clock=False (then kerr_length as asked). The flat_top
  path has no such bug (custom_pulse converts on the generator's clock).
* Kept from v1: it prints "kerr pulse length = ..." at every build unless debug=False (v1's default for that one
  print is True; the others print only with debug=True).
"""
from __future__ import annotations

from slab import AttrDict

from mmlab.experiments.qsim._v1_clock import v1_length_on_gen_us
from mmlab.experiments.qsim.qsim_base import QsimProgram, readout_mode


class FluxExcursionTransitionDebuggingProgram(QsimProgram):
    """Probe the flux-excursion response with configurable preparation and mapping (v1)."""

    def initialize(self):
        super().initialize()
        q = self.qubits[0]
        ch = self._ch(self.cfg.hw.soc.dacs.flux_low.ch[q])
        default_nqz = self.cfg.hw.soc.dacs.flux_low.nyquist[q]
        self.declare_gen(ch=ch, nqz=self.cfg.expt.get("kerr_nqz", default_nqz))

    def _table(self, gates, prefix):
        self.custom_pulse(AttrDict(self.cfg), self.get_prepulse_creator(gates).pulse.tolist(), prefix=prefix)

    def _kerr_pulse(self, cfg, kerr_pulse):
        e = self.cfg.expt
        if e.get("use_flat_top", True):
            self.custom_pulse(cfg, kerr_pulse, prefix="KerrEng_")
            return
        if e.get("debug", False):
            print("pulsing const")
        ch = self._ch(kerr_pulse[4][0])
        length = v1_length_on_gen_us(self, kerr_pulse[2][0], ch, e.get("kerr_v1_length_clock", True))
        name = self._name("KerrEng_const")
        self.add_pulse(ch=ch, name=name, style="const", freq=kerr_pulse[0][0], phase=kerr_pulse[3][0],
                       gain=self.g(kerr_pulse[1][0], ch), length=length, phrst=1)
        self.pulse(ch=ch, name=name, t="auto")

    def core_pulses(self):
        cfg = AttrDict(self.cfg)
        e = self.cfg.expt
        if e.get("debug", True):
            print(f"kerr pulse length = {e.kerr_length}")
        kerr_pulse = [[e.kerr_freq], [e.kerr_gain], [e.kerr_length], [0], [self.cfg.hw.soc.dacs.flux_low.ch[0]],
                      ["flat_top"], [e.get("flat_top_sigma", 0.005)]]
        prep_man = self.prep_man_photon(1)

        if not e.get("skip_all", False) and not e.get("only_flux_excursion", False):
            if not e.get("prepulse", False) and not e.get("skip_prep_man", False):
                if e.get("debug", False):
                    print("performing prep manipulate photon pulse")
                self.delay_auto()
                self._table(prep_man, "prep_man_1")
            self.delay_auto()
            if not e.get("skip_kerr_pulse", False):
                if e.get("debug", False):
                    print("performing kerr pulse")
                self._kerr_pulse(cfg, kerr_pulse)
                self.delay_auto()
            if readout_mode(e) != "wigner" and not e.get("skip_man_conv", False):
                if e.get("debug", False):
                    print("performing man pi and qubit ef")
                gates = [["man", "M1", "pi", 0], ["qubit", "ef", "pi", 0]]
                if e.get("skip_ef", False):
                    gates = gates[:1]
                self._table(gates, "man_to_f0g1")
                self.delay_auto()
            if e.get("skip_man_conv", False) and not e.get("skip_gef", False):
                if e.get("debug", False):
                    print("performing qubit gef while skipping f0g1")
                self._table([["qubit", "ef", "pi", 0], ["qubit", "ge", "pi", 0]], "debugging_pulse")
                self.delay_auto()
        elif e.get("only_flux_excursion", False):
            self.delay_auto()
            if e.get("debug", False):
                print("performing ONLY kerr pulse for the debugging purpose")
            if e.get("excite_qubit", False):
                if e.get("debug", False):
                    print("exciting qubit to e")
                self._table([["qubit", "ge", "pi", 0]], "qubit_exciting_pulse_ge")
                self.delay_auto()
            self._kerr_pulse(cfg, kerr_pulse)
            self.delay_auto()
        else:
            if e.get("debug", False):
                print("skipping all pulses, only measuring")
            self.delay_auto()
