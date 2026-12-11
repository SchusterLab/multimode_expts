"""Fock-state decoder channel, parity-syndrome mode, on tProc v2. v1: experiments/transduction/fock_decoder.py
(analyze, display, save_data, _shot_indices inherited).

Ported: FockDecoderProgram, FockDecoderExperiment. One program per eta (a Python loop over expt.eta_list), as v1.

Sequence per shot (as v1): phase reset; [active reset (base, v1 flags)]; env_prep_seq, encode_seq (gate lists,
compiled with get_prepulse_creator and played by the base custom_pulse, prefixes env_ / enc_); the channel swap
(channel_swap_seq compiled, its flat length scaled by decoder.eta_to_swap_ratio(eta) with decoder.scale_swap_length,
prefix chan_); parity syndrome: get_parity_str(man_no, second_phase=180, fast=parity_fast) played by custom_pulse, or
with parity_direct the base play_parity_pulse(man_no - 1, second_phase=180, fast=parity_fast); measure_wrapper.
readout_mode other than 'parity' raises NotImplementedError, as v1.

Readout: one readout line, at the calibrated readout frequency, every read (active-reset lanes, then the syndrome).
v1 also read only `readout` (measure_wrapper and the base active reset); it never read the second PFB channel
(`cavity_out`). Nothing here needs a second readout.

Data as v1: per eta, i0_{eta:.4f} (reps, read_num) (shot, read; the last round), threshold, eta_list, reps, rounds,
read_num.

Deviations from v1:
  * The number of triggers of each compiled program must equal v1's read count (lane_layout's n_active_reset + 1),
    else acquire raises (v1 trusted it).
  * Kept from v1: the shots are the last round only; v1 reshaped them to (reps * rounds, read_num), which works for
    rounds = 1 only, and so does this one (ValueError otherwise).
  * expt.dedupe_waveforms is not read: the v2 base shares envelopes per line and shape anyway (mmlab/base.py).
  * v1's 200-cycle sync after initialize is 200 / 430.08 MHz.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.MM_base import MM_base
from experiments.transduction.decoder import eta_to_swap_ratio, scale_swap_length
from experiments.transduction.fock_decoder import FockDecoderExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments._lanes import check_reads, flat_shots

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 sync_all(200)


class FockDecoderProgram(MMProgramV2):
    """One eta-setting of the Fock-decoder channel (parity-syndrome mode)."""
    _pre_selection_filtering = True

    def _compile(self, seq):
        if not seq:
            return None
        return self.get_prepulse_creator(seq).pulse.tolist()

    def _initialize(self, cfg):
        e = cfg.expt
        self.MM_base_initialize()
        self.man_no = e.get("man_no", 1)
        self.env_pulse = self._compile(e.get("env_prep_seq"))
        self.encode_pulse = self._compile(e.get("encode_seq"))
        self.channel_pulse = None
        swap_seq = e.get("channel_swap_seq")
        if swap_seq:
            full = self.get_prepulse_creator(swap_seq).pulse.tolist()
            self.channel_pulse = scale_swap_length(full, eta_to_swap_ratio(e.get("eta", 1.0)))
        self.parity_pulse = self.get_parity_str(self.man_no, return_pulse=True, second_phase=180,
                                                fast=e.get("parity_fast", False))
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if self.env_pulse is not None:
            self.custom_pulse(cfg, self.env_pulse, prefix="env_")
        if self.encode_pulse is not None:
            self.custom_pulse(cfg, self.encode_pulse, prefix="enc_")
        if self.channel_pulse is not None:
            self.custom_pulse(cfg, self.channel_pulse, prefix="chan_")
        mode = e.get("readout_mode", "parity")
        if mode != "parity":
            raise NotImplementedError(f"readout_mode '{mode}' not implemented yet "
                                      "(decode + tomography is Phase 2c / Section 4)")
        if e.get("parity_direct", False):
            self.play_parity_pulse(self.man_no - 1, second_phase=180, fast=e.get("parity_fast", False))
        else:
            self.custom_pulse(cfg, self.parity_pulse, prefix="parity_")
        self.measure_wrapper()

    def _calculate_read_num(self):
        return MM_base.lane_layout(self.cfg)["n_active_reset"] + 1

    def collect_shots(self):
        """v1: (reps * rounds, read_num) per I and Q, and read_num (a buffer of the last round)."""
        read_num = self._calculate_read_num()
        total = int(self.cfg.expt.reps) * int(self.cfg.expt.get("rounds", 1))
        i, q = flat_shots(self)
        return i.reshape((total, read_num)), q.reshape((total, read_num)), read_num


class FockDecoderExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        eta_list = list(e.eta_list)
        data = {"threshold": self.cfg.device.readout.threshold[0], "eta_list": eta_list, "reps": e.reps,
                "rounds": e.get("rounds", 1)}
        for eta in tqdm(eta_list, desc="eta", disable=not progress):
            e.eta = float(eta)
            prog = FockDecoderProgram(soccfg=self.soccfg, cfg=self.cfg)
            read_num = prog._calculate_read_num()
            check_reads(prog, read_num)
            self.prog = prog
            prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
            i0, _, _ = prog.collect_shots()
            data[f"i0_{eta:.4f}"] = i0
            data["read_num"] = read_num
        self.data = data
        return data
