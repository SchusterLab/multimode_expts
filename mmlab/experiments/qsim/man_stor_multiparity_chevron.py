"""Manipulate-storage multiparity chevron on tProc v2. v1: experiments/qsim/man_stor_multiparity_chevron.py
(ManStorMultiparityChevronRExperiment: analyze / display from MultiparityQsimExperiment inherited).

ManStorMultiparityChevronRProgram (QsimRProgram, the template on the hardware loop "expts"): the storage pulse of
storage_pulse_name (default M1-S<swap_stor>, its channel from get_prepulse_creator) as a flat_top on that flux line
with the pi_m1si ramp (device.manipulate.ramp_sigma, 6 sigma), gain custom_scramble_gain (DAC, default the swap's
gain), phase custom_scramble_phase (deg, default 0), plateau custom_scramble_length (us); its frequency is the sweep
QickSweep1D("expts", start, start + step * (expts - 1)) MHz (v1: a register stepped by freq2reg(step) in update()).
core_pulses: that pulse at t='auto', then 0.2 us.

ManStorMultiparityChevronRExperiment.acquire: a software loop over custom_scramble_lengths, one program each; data as
v1: xpts the lengths, ypts the frequencies (start + step * k), avgi/avgq (frequencies, lengths) from the last read,
idata/qdata one array per (frequency, length), frequency-major, each the point's shots in v1 order (shot by shot,
reads within a shot). rounds must be 1, as v1.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py (multiparity readout, feedback timing; QsimRProgram refuses 'wigner'
  and init_alpha).
* Frequency sweep: v1 added an integer register step freq2reg(step) per point; qick 0.2.450 steps the swept value by
  (stop - start) / (expts - 1) in its own frequency units. The two agree within a frequency LSB per point times the
  point index (ypts are start + step * k, as v1's xpts).
* The number of triggers of the compiled program must equal readouts_per_shot(cfg), else acquire raises (v1 trusted
  the count), as in QsimExperiment.
* Kept from v1: two 200-cycle syncs at the end of initialize (the base's and this program's); the swept pulse is
  refused on a line other than flux_low or flux_high (ValueError, as v1); no pre-selection on heralds (v1 averaged
  the last read of every shot).
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D
from tqdm import tqdm

from experiments.qsim.man_stor_multiparity_chevron import ManStorMultiparityChevronRExperiment as _V1Experiment
from experiments.qsim.utils import ensure_list_in_cfg
from mmlab import hw as HW
from mmlab.experiments.qsim.qsim_base import INIT_SYNC_V1_CYCLES, QsimExperiment, QsimRProgram


class ManStorMultiparityChevronRProgram(QsimRProgram):
    def initialize(self):
        super().initialize()
        e = self.cfg.expt
        name = str(e.get("storage_pulse_name", f"M1-S{int(e.swap_stor)}"))
        pulse = self.get_prepulse_creator([["storage", name, "pi", 0.0]]).pulse
        ch = self._ch(pulse[4][0])
        self.chevron_ch = int(ch)
        if self.chevron_ch == self._ch(self.flux_low_ch[0]):
            self.chevron_waveform = "pi_m1si_low"
        elif self.chevron_ch == self._ch(self.flux_high_ch[0]):
            self.chevron_waveform = "pi_m1si_high"
        else:
            raise ValueError(f"unexpected M1-storage channel: {self.chevron_ch}")
        self.chevron_gain = int(e.get("custom_scramble_gain", pulse[1][0]))
        self.chevron_phase = float(e.get("custom_scramble_phase", 0.0)) % 360
        self.chevron_length = float(e.custom_scramble_length)
        stop = e.start + e.step * (int(e.expts) - 1)
        self.add_pulse(ch=self.chevron_ch, name="chevron_swap", style="flat_top",
                       envelope=self._gauss_env(self.chevron_ch, float(self.ramp_sigma_us), 6),
                       freq=QickSweep1D(self.LOOP, e.start, stop), phase=self.chevron_phase,
                       gain=self.g(self.chevron_gain, self.chevron_ch), length=self.chevron_length)
        self.delay_auto(INIT_SYNC_V1_CYCLES / HW.V1_TPROC_MHZ)

    def core_pulses(self):
        self.pulse(ch=self.chevron_ch, name="chevron_swap", t="auto")
        self.delay_auto(0.2)


class ManStorMultiparityChevronRExperiment(QsimExperiment, _V1Experiment):
    default_program = ManStorMultiparityChevronRProgram

    def acquire(self, progress=False, debug=False):
        ensure_list_in_cfg(self.cfg)
        lengths = np.asarray(self.cfg.expt.custom_scramble_lengths, dtype=float)
        n_freq = int(self.cfg.expt.expts)
        reps = int(self.cfg.expt.reps)
        if int(self.cfg.expt.get("rounds", 1)) != 1:
            raise ValueError("ManStorMultiparityChevronRExperiment requires rounds=1 so every multiparity shot "
                             "remains associated with its length point")
        read_num = self.ProgramClass.readouts_per_shot(self.cfg)
        self.cfg.read_num = read_num
        soc = self.im[self.cfg.aliases.soc]

        avgi_lines, avgq_lines, i_lines, q_lines = [], [], [], []
        freqs = None
        for length in tqdm(lengths, disable=not progress):
            self.cfg.expt.custom_scramble_length = float(length)
            self.prog = self.ProgramClass(soccfg=self.soccfg, cfg=self.cfg)
            trigs = [ro["trigs"] for ro in self.prog.ro_chs.values()]
            if trigs != [read_num]:
                raise RuntimeError(f"{type(self.prog).__name__} triggers {trigs} readouts per shot, "
                                   f"readouts_per_shot says {read_num}: the lanes would be misread")
            avgi, avgq = self.prog.acquire_iq(soc, rounds=1)
            freqs = np.asarray(self.prog.xpts(), dtype=float)
            avgi_lines.append(np.asarray(avgi[0][-1], dtype=float))
            avgq_lines.append(np.asarray(avgq[0][-1], dtype=float))
            i_shots, q_shots = self.prog.collect_shots()           # (reps, expts, reads)
            if i_shots.shape != (reps, n_freq, read_num):
                raise RuntimeError(f"unexpected shot shape {i_shots.shape}, expected {(reps, n_freq, read_num)}")
            i_lines.append(np.swapaxes(i_shots, 0, 1).reshape(n_freq, -1))
            q_lines.append(np.swapaxes(q_shots, 0, 1).reshape(n_freq, -1))

        avgi, avgq = np.asarray(avgi_lines).T, np.asarray(avgq_lines).T
        i_lines, q_lines = np.asarray(i_lines), np.asarray(q_lines)
        data = {
            "xpts": lengths, "ypts": freqs, "avgi": avgi, "avgq": avgq,
            "amps": np.abs(avgi + 1j * avgq), "phases": np.angle(avgi + 1j * avgq),
            "idata": [], "qdata": [],
        }
        for f in range(n_freq):                                     # frequency-major, as v1
            for k in range(len(lengths)):
                data["idata"].append(i_lines[k, f])
                data["qdata"].append(q_lines[k, f])
        self.data = data
        return data
