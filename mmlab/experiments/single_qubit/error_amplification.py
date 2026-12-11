"""Error amplification on tProc v2. v1: experiments/single_qubit/error_amplification.py (analysis, display and
expected_final_state inherited / re-exported).

Program as v1: reset_and_sync, [active reset], 0.2 us, pre pulses, the tested pulse repeated (unrolled in Python, as
v1), post pulses, measure_wrapper. The tested parameter (gain in DAC units or frequency in MHz) is one hardware loop.
  gain: 2 * n_pulses * pi_frac pulses at phase 0, gain int(start) + int(step) * k;
  frequency: n_pulses * 2 groups of pi_frac pulses; group phases 0, p + 180, p, p + 180, ... (p = pulse_type[3]),
    as v1 (its first group played at the register phase 0, then it toggled from p).
Pulses play back to back (t='auto', as v1), with scramble_sync_cycles / floquet_sync_delay (default 10) v1 tProc
cycles between pulses when non-zero. The Experiment loops over the pulse number in Python, one program per row, as v1.

Deviations: the inter-pulse gap is converted from v1 cycles (430.08 MHz) to us and lands on the 399.36 MHz v2 clock
(10 cycles: 23.25 ns in v1 -> 9 cycles = 22.5 ns). flat_top gain sweep: v1 stepped the plateau register by
int(step / 2) separately; v2 derives the plateau from the swept gain (equal to within one DAC unit per step).
preload_flattop uses the base envelope (qick 0.2.450 gauss, see port.md). Reps run outermost (v2).
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
from qick.asm_v2 import QickSweep1D
from tqdm import tqdm

from experiments.MM_base import MM_base
from experiments.single_qubit.error_amplification import (ErrorAmplificationExperiment as _V1Experiment,
                                                          expected_final_state)  # noqa: F401 (re-export)
from mmlab.base import MMProgramV2
from mmlab.hw import V1_TPROC_MHZ


class ErrorAmplificationProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        pt = [x for row in self.get_prepulse_creator([e.pulse_type], cfg=cfg).pulse.tolist() for x in row]
        freq, gain_dac, length, phase0, ch, shape, sigma = pt[0], pt[1], pt[2], pt[3], int(pt[4]), pt[5], float(pt[6])
        self.test_ch = ch
        if shape == "gauss" and sigma > 0:
            env, style = self._gauss_env(ch, sigma, 4), "arb"
        elif shape == "flat_top" and sigma > 0:
            env, style = self._gauss_env(ch, sigma, 6 if ch in (0, 1, 3) else 4), "flat_top"   # v1: literal gens
        elif shape == "preload_flattop":
            env, style = self._preload_flattop_env(ch, float(length), sigma), "arb"
        else:
            raise ValueError("Invalid pulse style. Must be 'gauss', 'flat_top', or 'preload_flattop'.")

        n = int(e.expts)
        self.add_loop("x", n)
        if e.parameter_to_test == "gain":
            g0, dg = int(e.start), int(e.step)
            gain, f = self.gsweep("x", g0, g0 + dg * (n - 1), ch), float(freq)
        elif e.parameter_to_test == "frequency":
            gain, f = self.g(int(gain_dac), ch), QickSweep1D("x", float(e.start), float(e.start) + float(e.step) * (n - 1))
        else:
            raise ValueError("Invalid parameter to test. Must be 'gain' or 'frequency'.")
        extra = dict(length=float(length)) if style == "flat_top" else {}
        p = float(phase0)
        self.phase0 = p
        self.test_names = {ph: f"test_{i}" for i, ph in enumerate(sorted({0.0, (p + 180) % 360, p % 360}))}
        for ph, name in self.test_names.items():
            self.add_pulse(ch=ch, name=name, style=style, envelope=env, freq=f, phase=ph, gain=gain, **extra)

        self.n_pulses = int(e.get("n_pulses", 1))
        d = e.get("scramble_sync_cycles", e.get("floquet_sync_delay", 10))
        self.sync_us = 0.0 if d is None else int(d) / V1_TPROC_MHZ

        kind = e.pulse_type[2]
        if kind == "pi":
            self.pi_frac = 1
        elif kind == "hpi":
            self.pi_frac = 2
        elif kind[2] == "/":
            self.pi_frac = int(kind[3:])
        else:
            raise AssertionError("Invalid pulse type. Must be 'pi', 'hpi' or 'pi/pi_frac'.")
        self._pre_post(cfg)

    def _pre_post(self, cfg):
        """v1 initialize(), unchanged: the preparation and un-preparation pulse tables."""
        e = cfg.expt
        if e.pulse_type[0] == "qubit":
            if e.pulse_type[1] == "ef":
                self.pre_creator = self.get_prepulse_creator([["qubit", "ge", "pi", 0]])
                self.pre_pulse_list = self.pre_creator.pulse.tolist()
            else:
                self.pre_pulse_list = None
        elif e.pulse_type[0] == "man":
            self.pre_creator = self.get_prepulse_creator([["qubit", "ge", "pi", 0], ["qubit", "ef", "pi", 0]])
            self.pre_pulse_list = self.pre_creator.pulse.tolist()
        elif e.pulse_type[0] in ["storage", "floquet"]:
            man_idx = e.pulse_type[1][1]
            pulse_list = [["qubit", "ge", "pi", 0], ["qubit", "ef", "pi", 0], ["man", f"M{man_idx}", "pi", 0]]
            if e.get("qubit_state_start", "g") == "e":
                pulse_list = pulse_list + [["multiphoton", "g1-e1", "pi", 0]]
            self.pre_creator = self.get_prepulse_creator(pulse_list)
            self.pre_pulse_list = self.pre_creator.pulse.tolist()
        elif e.pulse_type[0] == "multiphoton":
            photon_no = int(e.pulse_type[1][1])
            start = e.pulse_type[1][0]
            prep = self.prep_man_photon(photon_no)
            if start == "e":
                prep += [["multiphoton", f"g{photon_no}-e{photon_no}", "pi", 0]]
            elif start == "f":
                prep += [["multiphoton", f"g{photon_no}-e{photon_no}", "pi", 0]]
                prep += [["multiphoton", f"e{photon_no}-f{photon_no}", "pi", 0]]
            elif start != "g":
                raise ValueError("Invalid qubit state start. Must be 'g', 'e' or 'f'.")
            self.pre_creator = self.get_prepulse_creator(prep)
            self.pre_pulse_list = self.pre_creator.pulse.tolist()
        else:
            raise ValueError("Invalid pulse type. Must be 'qubit', 'man', 'storage', or 'multiphoton'.")

        pre_sweep_pulse = e.get("pre_sweep_pulse", None)
        if pre_sweep_pulse is not None:
            extra = self.get_prepulse_creator(pre_sweep_pulse).pulse.tolist()
            if self.pre_pulse_list is None:
                self.pre_pulse_list = extra
            else:
                for i in range(len(self.pre_pulse_list)):
                    self.pre_pulse_list[i].extend(extra[i])

        if e.pulse_type[0] == "qubit":
            self.post_pulse_list = self.pre_creator.pulse.tolist() if e.pulse_type[1] == "ef" else None
        elif e.pulse_type[0] in ("man", "storage", "floquet"):
            self.post_pulse_list = [row[:0:-1] for row in self.pre_pulse_list]
        elif e.pulse_type[0] == "multiphoton":
            if e.pulse_type[1][0] == "g":
                self.post_pulse_list = None
            else:
                self.post_pulse_list = [[row[-1]] for row in self.pre_creator.pulse.tolist()]
        post_sweep_pulse = e.get("post_sweep_pulse", None)
        if post_sweep_pulse is not None:
            self.post_pulse_list = self.get_prepulse_creator(post_sweep_pulse).pulse.tolist()

    def _play(self, name):
        self.pulse(ch=self.test_ch, name=name, t="auto")
        if self.sync_us:
            self.delay_auto(self.sync_us)

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.delay_auto(0.2)
        if self.pre_pulse_list is not None:
            self.custom_pulse(cfg, self.pre_pulse_list, prefix="pre_")
        if e.parameter_to_test == "gain":
            for _ in range(2 * self.n_pulses * self.pi_frac):
                self._play(self.test_names[0.0])
        else:
            reg, phase = 0.0, self.phase0                 # v1: register phase 0 first, then the toggled phase
            for _ in range(2 * self.n_pulses):
                for _ in range(self.pi_frac):
                    self._play(self.test_names[reg])
                phase = (phase + 180) % 360
                reg = phase
        self.delay_auto()
        if self.post_pulse_list is not None:
            self.custom_pulse(cfg, self.post_pulse_list, prefix="post_")
        self.delay_auto()
        self.measure_wrapper()


class ErrorAmplificationExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=None):
        num_qubits_sample = len(self.cfg.device.qubit.f_ge)
        for subcfg in (self.cfg.device.readout, self.cfg.device.qubit, self.cfg.hw.soc):   # v1: scalars -> lists
            for key, value in subcfg.items():
                if isinstance(value, dict):
                    for key2, value2 in value.items():
                        for key3, value3 in value2.items():
                            if not isinstance(value3, list):
                                value2.update({key3: [value3] * num_qubits_sample})
                elif not isinstance(value, list):
                    subcfg.update({key: [value] * num_qubits_sample})
        cfg = deepcopy(self.cfg)
        n_start, n_step = cfg.expt.get("n_start", 1), cfg.expt.get("n_step", 1)
        n_pts = np.arange(n_start, cfg.expt.n_pulses + n_step, n_step)
        data = {"npts": [], "x_pts": [], "avgi": [], "avgq": [], "amp": [], "phase": []}
        soc = self.im[self.cfg.aliases.soc]
        for pt in tqdm(n_pts, disable=not progress):
            cfg.expt.n_pulses = pt
            self.prog = ErrorAmplificationProgram(soccfg=self.soccfg, cfg=cfg)
            avgi, avgq = self.prog.acquire_iq(soc, progress=False)
            avgi, avgq = avgi[0][-1], avgq[0][-1]          # readout 0, last read (after any reset lanes)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amp"].append(np.abs(avgi + 1j * avgq))
            data["phase"].append(np.angle(avgi + 1j * avgq))
        data["N_pts"] = n_pts
        data["x_pts"] = cfg.expt.start + cfg.expt.step * np.arange(cfg.expt.expts)
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data
