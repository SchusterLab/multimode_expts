"""Storage swap phase matrix on tProc v2. v1: experiments/qsim/storage_swap_phase_cal.py
(StorageSwapPhaseAccumulationProgram).

v1 has a program only (no Experiment in the module); it runs with a QsimExperiment-based Experiment, as the v2 port
runs with mmlab's QsimExperiment (program=StorageSwapPhaseAccumulationProgram) or a v2 subclass of it.

The sequence (v1 docstring): load one photon into M1 (ge pi, ef pi, M1 f0-g1 pi); a ds_storage swap on stor_A with
half the calibrated full-swap plateau at phase 0; n_pulse pairs of full swaps on stor_B at phases 0 and 180; the second
half swap on A at 180 + 2 * n_pulse * advance_phase; unload (M1, ef, ge pi at 180); readout.

How the storage pulses are played
---------------------------------
v1 called setup_and_pulse(style='flat_top', waveform='pi_m1si_low' | 'pi_m1si_high', freq, phase, gain, length)
per pulse: the line by the frequency (< 1800 MHz flux_low, else flux_high), the ds_storage (not the Floquet) row
M1-S{stor} for frequency, gain (DAC units) and pi length, the v1 ramp (device.manipulate.ramp_sigma, 6 sigma). v2
declares one flat_top pulse per (storage, plateau length) at phase 0 with that envelope and plays it with
`pulse_with_phase` at the raw phase register deg2reg(mod360(phase)), v1's value (mmlab/base.py: the phase is
written into the waveform registers of each of the three flat_top segments). After each pulse v1 synced
us2cycles(0.01) = 4 v1 tProc cycles; v2 waits 4 / 430.08 MHz, rounded to 4 v2 ticks.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
----------------------------------------------------------------
* The 4-cycle sync after each storage pulse is 9.30 ns on v1 and 10.02 ns (4 ticks) on v2.
* Gain: qick 0.2.450 quantizes a flat_top's ramp gain to an even number (its plateau plays exactly half), so an odd
  ds_storage gain (pinned config: M1-S2 8175) plays its ramps one DAC unit lower than v1 (8174); the plateau is
  v1's gain // 2 either way. This holds for every flat_top pulse of mmlab, not only here.
* The plateau length is rounded to generator cycles by qick 0.2.450 (v1: us2cycles of qick 0.2.291); both round
  pi / 2 to the nearest 399.36 MHz cycle, a difference would be one cycle.
* Kept from v1: the Ramsey half swaps use pi_A / 2 (not the ds_storage h_pi entry), as v1 says it intends; the
  lines are flux_low_ch[0] / flux_high_ch[0] (qubit 0), the M1-S rows (manipulate 1) whatever storage_man_modes
  says; the body is v1's own (no template prepulse / postpulse / parity readout), but readouts_per_shot is the
  template's, so a readout other than 'qubit' in cfg.expt would miscount the lanes (v2's acquire then raises).
"""
from __future__ import annotations

from experiments.MM_base import MM_base
from mmlab import hw as HW
from mmlab.experiments.qsim.floquet_train import FloquetProgram
from slab import AttrDict

STORAGE_SYNC_V1_CYCLES = 4          # v1 sync_all(us2cycles(0.01)): 0.01 us x 430.08 MHz -> 4 cycles
FLUX_HIGH_THRESHOLD_MHZ = 1800      # v1: below -> flux_low (pi_m1si_low), else flux_high (pi_m1si_high)


def play_storage_swap(prog, stor: int, length_us: float, phase_deg: float):
    """v1 _play_storage_pulse / _play_storage_half_swap: the ds_storage M1-S{stor} flat_top swap with plateau
    `length_us` at `phase_deg` (mod 360), then the v1 4-cycle sync. -> (pulse name, gen, raw phase)."""
    storage_ds = prog.cfg.device.storage._ds_storage
    stor_name = f"M1-S{stor}"
    freq = float(storage_ds.get_freq(stor_name))
    low = freq < FLUX_HIGH_THRESHOLD_MHZ
    ch = prog._ch(prog.flux_low_ch[0] if low else prog.flux_high_ch[0])
    if ch is None:
        prog._unmapped("flux_low" if low else "flux_high")
    key = ("storage_swap", stor_name, round(float(length_us), 9))
    if key not in prog._envs:
        name = prog._name(f"stor_swap{stor}")
        prog.add_pulse(ch=ch, name=name, style="flat_top", envelope=prog._gauss_env(ch, float(prog.ramp_sigma_us), 6),
                       freq=freq, phase=0, gain=prog.g(storage_ds.get_gain(stor_name), ch), length=float(length_us))
        prog._envs[key] = name
    name = prog._envs[key]
    raw = int(prog.deg2reg(prog._mod360(phase_deg), gen_ch=ch))
    prog.pulse_with_phase(ch, name, raw, t=0)
    prog.delay_auto(STORAGE_SYNC_V1_CYCLES / HW.V1_TPROC_MHZ)
    return name, ch, raw


class StorageSwapPhaseAccumulationProgram(FloquetProgram):
    """Measure the phase matrix of the ds_storage swap pulses (v1 docstring): stor_A is the Ramsey mode, stor_B the
    pulsed mode, advance_phase the compensation in degrees per physical B full swap."""

    def _play_storage_pulse(self, stor, length_us, phase_deg):
        return play_storage_swap(self, stor, length_us, phase_deg)

    def core_pulses(self):
        stor_A = int(self.cfg.expt.stor_A)
        stor_B = int(self.cfg.expt.stor_B)
        n_pulse_B = int(self.cfg.expt.n_pulse)
        advance_phase = float(self.cfg.expt.advance_phase)
        storage_ds = self.cfg.device.storage._ds_storage
        pi_A = float(storage_ds.get_pi(f"M1-S{stor_A}"))
        pi_B = float(storage_ds.get_pi(f"M1-S{stor_B}"))

        # Ramsey preparation on A: pi_A / 2, not the ds_storage h_pi entry (v1, intended).
        self._play_storage_pulse(stor=stor_A, length_us=pi_A / 2.0, phase_deg=0.0)
        # A 0/180 pair is a full swap followed by its physical inverse.
        for _ in range(n_pulse_B):
            self._play_storage_pulse(stor=stor_B, length_us=pi_B, phase_deg=0.0)
            self._play_storage_pulse(stor=stor_B, length_us=pi_B, phase_deg=180.0)
        self._play_storage_pulse(stor=stor_A, length_us=pi_A / 2.0, phase_deg=180.0 + 2.0 * n_pulse_B * advance_phase)
        self.delay_auto()

    def body(self):
        cfg = AttrDict(self.cfg)
        self.reset_and_sync()
        if cfg.expt.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(self.cfg))
            pre_relax_delay = cfg.expt.get("pre_relax_delay", 0)
            if pre_relax_delay > 0:
                self.delay_auto(float(pre_relax_delay))

        # Load one photon into M1, close the storage Ramsey sequence, unload: g at n_pulse = 0.
        prepulse = self.get_prepulse_creator([["qubit", "ge", "pi", 0.0], ["qubit", "ef", "pi", 0.0],
                                              ["man", "M1", "pi", 0.0]])
        self.custom_pulse(cfg, prepulse.pulse, prefix="storage_phase_pre_")
        self.delay_auto()
        self.core_pulses()
        postpulse = self.get_prepulse_creator([["man", "M1", "pi", 180.0], ["qubit", "ef", "pi", 180.0],
                                               ["qubit", "ge", "pi", 180.0]])
        self.custom_pulse(cfg, postpulse.pulse, prefix="storage_phase_post_")
        self.delay_auto()
        self.measure_wrapper()
