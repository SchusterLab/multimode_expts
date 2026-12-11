"""2D error amplification on tProc v2. v1: experiments/single_qubit/error_amplification_2d.py (analyze, display and
phase_sequence inherited / re-exported). See the v1 module docstring for the protocol.

Program: the v2 ErrorAmplificationProgram in frequency mode (pulse table, pre and post pulses as there), with the v1
2D changes: n_pulses * pi_frac single pulses of the pulse under test (not pairs), pulse k at phase
pulse_type[3] + k * phase_step_deg, optional gain (`override_gain`, DAC units) or flat-top plateau length
(`override_length`, us; flat_top pulses only) of the pulse under test. The frequency `start` + `step` * k MHz is one
hardware loop; each y value and each N is one program (Python loops, as v1).
Sequence as v1: reset_and_sync, [active reset], 0.2 us (v1 tProc cycles), pre pulses, the pulses back to back
(t='auto') with scramble_sync_cycles / floquet_sync_delay (default 10) v1 tProc cycles after each when non-zero, sync,
post pulses, sync, measure_wrapper.

Deviations: as the v2 ErrorAmplificationProgram (inter-pulse gap converted from v1 cycles, preload_flattop envelope
from qick 0.2.450's gauss, reps outermost). One waveform entry is declared per distinct phase in the sequence (v1 wrote
the phase register before each pulse). v1 acquire() expanded scalar cfg entries into per-qubit lists; done here too.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
from qick.asm_v2 import QickSweep1D
from tqdm import tqdm

from experiments.MM_base import MM_base
from experiments.single_qubit.error_amplification_2d import (ErrorAmplification2DExperiment as _V1Experiment,
                                                             phase_sequence)
from mmlab.experiments.single_qubit._sweeps import v1_sync_us
from mmlab.experiments.single_qubit.error_amplification import ErrorAmplificationProgram
from mmlab.hw import V1_TPROC_MHZ


class ErrorAmplification2DProgram(ErrorAmplificationProgram):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        pt = [x for row in self.get_prepulse_creator([e.pulse_type], cfg=cfg).pulse.tolist() for x in row]
        if e.get("override_gain") is not None:
            pt[1] = int(e.override_gain)
        if e.get("override_length") is not None:
            if pt[5] != "flat_top":
                raise ValueError("y_param='length' needs a flat_top pulse under test")
            pt[2] = float(e.override_length)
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
        f = QickSweep1D("x", float(e.start), float(e.start) + float(e.step) * (n - 1))
        gain = self.g(int(gain_dac), ch)
        extra = dict(length=float(length)) if style == "flat_top" else {}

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
        self.phases = phase_sequence(self.n_pulses * self.pi_frac, e.get("phase_step_deg", 0.0), float(phase0))
        self.test_names = {}
        for ph in self.phases:
            key = round(ph % 360, 9)
            if key not in self.test_names:
                name = f"test_{len(self.test_names)}"
                self.add_pulse(ch=ch, name=name, style=style, envelope=env, freq=f, phase=key, gain=gain, **extra)
                self.test_names[key] = name
        self._pre_post(cfg)

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.delay_auto(v1_sync_us(0.2))
        if self.pre_pulse_list is not None:
            self.custom_pulse(cfg, self.pre_pulse_list, prefix="pre_")
        for ph in self.phases:
            self._play(self.test_names[round(ph % 360, 9)])
        self.delay_auto()
        if self.post_pulse_list is not None:
            self.custom_pulse(cfg, self.post_pulse_list, prefix="post_")
        self.delay_auto()
        self.measure_wrapper()


class ErrorAmplification2DExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=None):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        cfg = deepcopy(self.cfg)
        cfg.expt.parameter_to_test = "frequency"
        n_list = np.atleast_1d(cfg.expt.n_pulses).astype(int)
        y_param = cfg.expt.get("y_param", "gain")
        if y_param not in ("gain", "length"):
            raise ValueError("y_param must be 'gain' or 'length'")
        y_values = np.atleast_1d(cfg.expt.y_values).astype(float)
        n_x = int(cfg.expt.expts)
        avgi = np.zeros((len(n_list), len(y_values), n_x))
        avgq = np.zeros_like(avgi)
        soc = self.im[self.cfg.aliases.soc]
        for i, n in enumerate(tqdm(n_list, disable=not progress)):
            for j, y in enumerate(y_values):
                c = deepcopy(cfg)
                c.expt.n_pulses = int(n)
                c.expt.override_gain = int(round(y)) if y_param == "gain" else None
                c.expt.override_length = float(y) if y_param == "length" else None
                self.prog = ErrorAmplification2DProgram(soccfg=self.soccfg, cfg=c)
                ai, aq = self.prog.acquire_iq(soc)
                avgi[i, j], avgq[i, j] = ai[0][-1], aq[0][-1]
        xpts = cfg.expt.start + cfg.expt.step * np.arange(n_x)
        self.data = dict(x_pts=np.asarray(xpts), y_pts=y_values, N_pts=n_list, avgi=avgi, avgq=avgq,
                         amp=np.abs(avgi + 1j * avgq), phase=np.angle(avgi + 1j * avgq))
        return self.data
