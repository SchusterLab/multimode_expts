"""MBRRamseyProgram on tProc v2. v1: experiments/qsim/mbr_ramsey.py (MBRRamseyProgram, MBRJobExperiment).

The many-body Ramsey sequence every MBR job program shares, on the v2 FloquetProgram: qubit half-pi (preparation
phase) -> [encoder_pad_us] -> encode an occupation string -> Floquet train -> decode -> qubit half-pi (analyzer phase,
corrected by -floquet_cycle * final_analyzer_phase_per_cycle_deg) -> readout. The v1 class docstring holds the physics.

What is v1's, unchanged: initialize() (every check of the job settings, the encoder and decoder pulse lists, the
swap parameters; borrowed as is), the encoder / inverse / storage-row helpers, _add_wait_after_storage_pulses.
body() is v1's in v2 calls (custom_pulse, delay_auto, the v2 Floquet train). MBRJobExperiment is v1's on the v2
QsimExperiment (acquire, shot order and lane checks of mmlab/experiments/qsim/qsim_base.py; from_h5file and the
analysis are v1's).

encoder_clocks and decoder_start_clocks (v1: from the program's synci sums while body() ran) are read from the
compiled program: labels mark the shot start, the encoder and the decoder, and the timeline simulation
(mmlab/floquet_timing.py) gives the reference time at each. They are v2 tProc ticks (399.36 MHz, 2.504 ns), not v1
cycles (430.08 MHz); `encoder_us` and `decoder_start_us` give the same in us. Pads planned on v1 (mbr_campaign.
encoder_pads_us) are v1 times: plan v2 pads from v2 programs (`encoder_pads_us` below).

Deviations from v1
------------------
* initialize() ends with v1's sync_all(200): 200 v1 cycles = 200 / 430.08 MHz (0.465 us), as QsimProgram.
* The pad (encoder_pad_us) and pre_relax_delay are rounded to v2 ticks (v1 rounded to v1 cycles).
* encoder_clocks / decoder_start_clocks units, above.
* Everything listed in mmlab/experiments/qsim/floquet_train.py (clocks of the sync, cycle time).
"""
from __future__ import annotations

from copy import deepcopy

from experiments.MM_base import MM_base
from experiments.qsim import mbr_ramsey as _v1
from mmlab import hw as HW
from mmlab.experiments.qsim.floquet_train import FloquetProgram
from mmlab.experiments.qsim.qsim_base import QsimExperiment
from mmlab.floquet_timing import simulate
from slab import AttrDict

_V1 = _v1.MBRRamseyProgram


class MBRRamseyProgram(FloquetProgram):
    """Many-body Ramsey sequence: encode, evolve, decode, analyze (v1 class docstring)."""

    _storage_swap_pulse_name = staticmethod(_V1._storage_swap_pulse_name)
    _storage_mode_from_pulse_name = staticmethod(_V1._storage_mode_from_pulse_name)
    _validate_storage_swap_rows = staticmethod(_V1._validate_storage_swap_rows)
    _get_encoder_pulses = staticmethod(_V1._get_encoder_pulses)
    _get_inverse_pulses = staticmethod(_V1._get_inverse_pulses)
    _add_wait_after_storage_pulses = _V1._add_wait_after_storage_pulses

    def __init__(self, soccfg, cfg, **kw):
        super().__init__(soccfg, cfg, **kw)
        ref_at = self.timeline.ref_at if self.timeline is not None else simulate(self, outer_iterations=1,
                                                                                  fast_forward_after=4).ref_at
        m = self._mbr_marks
        self.encoder_clocks = int(ref_at[m["encoder_end"]] - ref_at[m["encoder"]])
        self.decoder_start_clocks = int(ref_at[m["decoder"]] - ref_at[m["shot"]])
        self.encoder_us = float(self.cycles2us(self.encoder_clocks))
        self.decoder_start_us = float(self.cycles2us(self.decoder_start_clocks))

    def initialize(self):
        """v1's initialize (checks, encoder and decoder lists, swap parameters); its final sync_all(200) is in v1
        cycles."""
        self._sync_all_in_v1_cycles = True
        try:
            _V1.initialize(self)
        finally:
            self._sync_all_in_v1_cycles = False

    def sync_all(self, t: int = 0):
        if getattr(self, "_sync_all_in_v1_cycles", False) and t:
            self.delay_auto(t / HW.V1_TPROC_MHZ)
        else:
            super().sync_all(t)

    def _mark(self, key: str):
        name = self._name(f"MBR_{key.upper()}")
        self.label(name)
        self._mbr_marks[key] = name

    def body(self):
        ecfg = self.cfg.expt
        cfg = AttrDict(self.cfg)
        swap_stors = [int(stor) for stor in ecfg.swap_stors]
        phase_offsets = [0.0] * len(swap_stors)
        disorder_phase_offsets = [0.0] * len(swap_stors)
        self._mbr_marks = {}

        self.reset_and_sync()
        if ecfg.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(self.cfg))
            pre_relax_delay = ecfg.get("pre_relax_delay", 0)
            if pre_relax_delay > 0:
                self.delay_auto(float(pre_relax_delay))

        # Equal start times of the Floquet train and decoder for every encoder (v1 class docstring): wait in g.
        self._mark("shot")
        pad_us = float(ecfg.get("encoder_pad_us", 0.0))
        if pad_us < 0.0:
            raise ValueError(f"encoder_pad_us must be >= 0; got {pad_us}")
        self.delay_auto()
        if pad_us > 0.0:
            self.delay_auto(pad_us)

        # (|g,0> + exp(i theta)|e,0>) / sqrt(2) -> (|g,0> + exp(i theta)|g,n>) / sqrt(2)
        prepulse_cfg = [["qubit", "ge", "hpi", ecfg.spectroscopy_prep_phase]] + deepcopy(self.encoder_pulses)
        prepulse_cfg = self._add_wait_after_storage_pulses(prepulse_cfg)
        prepulse = self.get_prepulse_creator(prepulse_cfg)
        self._mark("encoder")
        self.custom_pulse(cfg, prepulse.pulse, prefix="floquet_spec_pre_")
        self.delay_auto()
        self._mark("encoder_end")

        # U(t)|n>: the train tracks its pulse phases in phase_offsets, the detunings in disorder_phase_offsets.
        self._play_scramble_with_phase_offsets(phase_offsets=phase_offsets, swap_stors=swap_stors,
                                               disorder_phase_offsets=disorder_phase_offsets)

        # Decode |n> to |e,0>, then interfere with |g,0>. Each inverse storage swap carries its detuning's phase.
        postpulse_cfg = self._get_inverse_pulses(self.decoder_encoder_pulses)
        for pulse in postpulse_cfg:
            if pulse[0] == "storage":
                stor_index = swap_stors.index(self._storage_mode_from_pulse_name(pulse[1]))
                pulse[3] = self._mod360(pulse[3] + disorder_phase_offsets[stor_index])
        # Q_phi = Re[A exp(+i phi)], so a measured +Gamma phase is removed by shifting the final analyzer by -Gamma.
        analyzer_phase = (float(ecfg.spectroscopy_analyzer_phase)
                          - int(ecfg.floquet_cycle) * float(ecfg.final_analyzer_phase_per_cycle_deg))
        postpulse_cfg.append(["qubit", "ge", "hpi", self._mod360(analyzer_phase)])
        postpulse_cfg = self._add_wait_after_storage_pulses(postpulse_cfg)
        postpulse = self.get_prepulse_creator(postpulse_cfg)
        self.delay_auto()
        self._mark("decoder")
        self.custom_pulse(cfg, postpulse.pulse, prefix="floquet_spec_post_")
        self.delay_auto()
        self.measure_wrapper()


class MBRJobExperiment(QsimExperiment, _v1.MBRJobExperiment):
    """v1 MBRJobExperiment (from_h5file, data layout) with the v2 QsimExperiment acquire."""


def encoder_pads_us(cfg, soccfg, occupations, expt: dict, program=MBRRamseyProgram) -> dict:
    """v2 counterpart of experiments.qsim.mbr_campaign.encoder_pads_us: compile one zero-cycle diagonal program per
    occupation (no hardware) and return {occupation: pad us} that gives every encoder the length of the longest."""
    clocks = {}
    for occ in occupations:
        occ = tuple(int(n) for n in occ)
        c = AttrDict(deepcopy({k: v for k, v in cfg.items() if not k.startswith("_")}))
        c.device.storage._ds_storage = cfg.device.storage._ds_storage
        c.device.storage._ds_floquet = cfg.device.storage._ds_floquet
        if "_multiphoton" in cfg:
            c._multiphoton = cfg._multiphoton
        e = dict(qubits=[0], reps=1, rounds=1)
        e.update(expt)
        e.update(spectroscopy_occupations=list(occ), spectroscopy_final_occupations=list(occ), floquet_cycle=0,
                 encoder_pad_us=0.0, check_tproc_timing=False)
        c.expt = AttrDict(e)
        p = program(soccfg, c)
        clocks[occ] = p.encoder_clocks
    longest = max(clocks.values())
    return {occ: float(p.cycles2us(longest - n)) for occ, n in clocks.items()}
