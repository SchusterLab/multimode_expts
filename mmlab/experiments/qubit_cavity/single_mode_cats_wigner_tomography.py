"""1-mode Wigner tomography of a measurement-prepared cat, on tProc v2. v1:
experiments/qubit_cavity/single_mode_cats_wigner_tomography.py (analyze, display, save_data inherited).

Ported: WignerTomography1ModeCatProgram, WignerTomography1ModeCatExperiment. One program per displacement (a Python
loop over np.load(expt.displacement_path)), as v1.

Sequence per shot (as v1): phase reset; [prepulse: the rows of pre_sweep_pulse, below]; cat preparation:
displacement `displace_pre` (manipulate line, 4-sigma Gaussian of sigma displace_pre_sigma us, phase phase_pre deg,
gain amp_pre DAC) and, at the same time, a ge pi/2 (hpi_ge sigma and gain, phase 0); sync + revival time; ge pi/2;
10 ns; readout 1; photon_releasing us after the end of the readout; sync; Wigner point: displacement (sigma
displace_length us, phase phase_placeholder, gain amp_placeholder); 50 ns; ge pi/2; sync + revival time; ge pi/2;
50 ns; readout 2; relax_delay. The cavity is device.manipulate.f_ge[0] with revival_time[0] for cavity_name 0, else
f_ge[1] with revival_time[1] (v1; the BF5 config has one revival time, so cavity_name != 0 fails as in v1).
Per alpha, as v1: amp_placeholder = int(|alpha| / expt.gain2alpha / 1.764162781524843 / displace_length),
phase_placeholder = arg(alpha) deg (no conjugate and no -90 deg, unlike the 1-mode Wigner experiment; v1, kept).

The prepulse table pre_sweep_pulse = [[freq MHz], [gain DAC], [length us], [phase deg], [line id], [shape],
[sigma us]] uses v1's line ids, not generator numbers: 1 flux_low, 2 qubit, 3 flux_high, 4 storage, 5 sideband (f0g1),
6 manipulate. Shapes: 'gaussian' (arb, 4 sigma), 'flat_top' (Gaussian ramps 4 sigma, plateau length), anything else
const (a zero-gain const row is played, i.e. a wait). Each row at the current time, followed by a sync, as v1 (no 10 ns
gaps, unlike the base custom_pulse).

Data as v1: alpha, amps (|alpha|), phases (arg alpha), avgi/avgq = the FIRST read of each program (the cat-preparation
read; v1 avgi[0][0], kept), i0/q0 (2, reps) per program (read, shot; the last round).

Deviations from v1, and v1 behaviour kept although it looks wrong:
  * Kept from v1: analyze() and display() read data['xpts'], which acquire() never writes, so they raise KeyError (v1
    too). The data are complete for an offline analysis.
  * Not ported (raise): optpulse. v1 loads the optimal-control files with add_opt_pulse, which neither this repository
    nor qick defines, so v1 failed whenever optpulse was set.
  * A line id outside 1-6 raises (v1 reused the previous row's line, or failed on the first row); id 4 (storage_in)
    raises: no port on the v2 image (mmlab/hw.py). The phase reset does not reach storage_in either.
  * The number of triggers of the compiled program must be 2, else acquire raises.
  * v1 acquire() expanded scalar cfg entries into per-qubit lists; done here too. v1's 200-cycle sync after
    initialize is 200 / 430.08 MHz; waits in us.
No v1 length-clock bug here: v1 converted every sigma and length with the generator's clock.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.qubit_cavity.single_mode_cats_wigner_tomography import (
    WignerTomography1ModeCatExperiment as _V1Experiment,
)
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments._lanes import check_reads
from mmlab.experiments.qubit_cavity.non_demolution_readout import two_read_shots

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 sync_all(200)
GAUSS_SQUARE_RATIO = 1.764162781524843   # v1: sqrt(pi) * erf(2)
LINE_IDS = {1: "flux_low_ch", 2: "qubit_chs", 3: "flux_high_ch", 4: "storage_ch", 5: "f0g1_ch", 6: "man_ch"}
LINE_ROLES = {1: "flux_low", 2: "qubit", 3: "flux_high", 4: "storage_in", 5: "sideband", 6: "manipulate_in"}


class WignerTomography1ModeCatProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if e.get("optpulse"):
            raise NotImplementedError("optpulse: v1 loads the files with add_opt_pulse, which nothing defines (v1 "
                                      "failed here too)")
        self.MM_base_initialize()
        q = self.qubits[0]
        qch, mch = self._ch(self.qubit_chs), self._ch(self.man_ch)
        if mch is None:
            self._unmapped("manipulate_in")
        man = cfg.device.manipulate
        k = 0 if e.cavity_name == 0 else 1
        f_cav = float(man.f_ge[k])
        self.revival_time = float(man.revival_time[k])
        hpi = cfg.device.qubit.pulses.hpi_ge
        self.add_pulse(ch=qch, name="hpi_qubit", style="arb", envelope=self._gauss_env(qch, float(hpi.sigma[q]), 4),
                       freq=float(cfg.device.qubit.f_ge[q]), phase=0, gain=self.g(hpi.gain[q], qch))
        self.add_pulse(ch=mch, name="displace_pre", style="arb",
                       envelope=self._gauss_env(mch, float(e.displace_pre_sigma), 4), freq=f_cav,
                       phase=float(e.phase_pre) % 360, gain=self.g(int(e.amp_pre), mch))
        self.add_pulse(ch=mch, name="displace", style="arb",
                       envelope=self._gauss_env(mch, float(e.displace_length), 4), freq=f_cav,
                       phase=float(e.phase_placeholder) % 360, gain=self.g(int(e.amp_placeholder), mch))
        self.pre_names = self._add_id_table(e.pre_sweep_pulse) if e.prepulse else []
        self.delay_auto(INIT_SYNC_US)

    def _add_id_table(self, table):
        out = []
        for j in range(len(table[0])):
            lid = int(table[4][j])
            if lid not in LINE_IDS:
                raise ValueError(f"pre_sweep_pulse row {j}: line id {lid} is not one of v1's ids 1-6")
            ch = self._ch(getattr(self, LINE_IDS[lid]))
            if ch is None:
                self._unmapped(LINE_ROLES[lid])
            ch = int(ch)
            freq, gain, length, phase = float(table[0][j]), table[1][j], float(table[2][j]), float(table[3][j]) % 360
            shape, sigma = table[5][j], float(table[6][j])
            name = self._name(f"pre{ch}")
            common = dict(ch=ch, name=name, freq=freq, phase=phase, gain=self.g(gain, ch))
            if shape == "gaussian":
                self.add_pulse(style="arb", envelope=self._gauss_env(ch, sigma, 4), **common)
            elif shape == "flat_top":
                self.add_pulse(style="flat_top", envelope=self._gauss_env(ch, sigma, 4), length=length, **common)
            else:
                self.add_pulse(style="const", length=length, **common)
            out.append((ch, name))
        return out

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        qch, mch = self._ch(self.qubit_chs), self._ch(self.man_ch)
        self.reset_and_sync()
        for ch, name in self.pre_names:
            self.pulse(ch=ch, name=name, t=0)
            self.delay_auto()
        # cat preparation
        self.pulse(ch=mch, name="displace_pre", t=0)
        self.pulse(ch=qch, name="hpi_qubit", t=0)
        self.delay_auto(self.revival_time)
        self.pulse(ch=qch, name="hpi_qubit", t=0)
        self.delay_auto(0.01)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(e.photon_releasing))
        self.delay_auto()
        # Wigner point
        self.pulse(ch=mch, name="displace", t=0)
        self.delay_auto(0.05)
        self.pulse(ch=qch, name="hpi_qubit", t=0)
        self.delay_auto(self.revival_time)
        self.pulse(ch=qch, name="hpi_qubit", t=0)
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class WignerTomography1ModeCatExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        alpha_list = np.load(e["displacement_path"])
        gain2alpha = e.gain2alpha
        data = {"alpha": [], "avgi": [], "avgq": [], "amps": [], "phases": [], "i0": [], "q0": []}
        for alpha in tqdm(alpha_list, disable=not progress):
            e.amp_placeholder = int(np.abs(alpha) / gain2alpha / GAUSS_SQUARE_RATIO / e.displace_length)
            e.phase_placeholder = np.angle(alpha) / np.pi * 180
            prog = WignerTomography1ModeCatProgram(soccfg=self.soccfg, cfg=self.cfg)
            check_reads(prog, 2)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            data["alpha"].append(alpha)
            data["avgi"].append(avgi[0][0])
            data["avgq"].append(avgq[0][0])
            data["amps"].append(np.abs(alpha))
            data["phases"].append(np.angle(alpha))
            i0, q0 = two_read_shots(prog, e.reps)
            data["i0"].append(i0)
            data["q0"].append(q0)
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data
