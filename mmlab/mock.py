"""A v2 mock QICK soc for qick 0.2.450: the real program is built, compiled and run through qick's acquire loop,
only the leaf soc calls are stubbed (as experiments/mock_hardware.py does for v1).

Extends MockQickSoc, so its resource checks (program memory, readout buffers, mux tones) stay in one place, and adds
what 0.2.450 calls instead or in addition: load_envelope (was load_pulse_data), load_weights, prepare_round,
cleanup_round, clear_tproc_counter, the waveform memory of tProc v2.

Data: zeros by default. `respond(n_shots, reads_per_shot) -> list of int64 arrays (n*reads, 2)` replaces that, e.g. a
toy model for tests of analysis; it is given the program last loaded (`self.program`) so it can look at loops.
"""
from __future__ import annotations

import numpy as np

from experiments.board_resources import BoardResourceError
from experiments.mock_hardware import MockQickSoc


class MockQickSocV2(MockQickSoc):
    def __init__(self, soccfg=None, respond=None):
        super().__init__(soccfg=soccfg)
        self.respond = respond
        self.calls: list[str] = []
        self.envelopes: dict = {}

    # --- what qick 0.2.450 calls that the v1 mock does not have ---
    def load_envelope(self, ch, data, addr):
        self.calls.append("load_envelope")
        data = np.asarray(data)
        self.envelopes[(ch, addr)] = len(data)
        if self.soccfg is None:
            return
        gen = self.soccfg["gens"][ch]
        if len(data) + addr > gen["maxlen"]:
            raise BoardResourceError(f"gen ch {ch} ({gen['type']}): envelope of {len(data)} samples at address {addr} "
                                     f"ends past maxlen {gen['maxlen']}")

    def load_weights(self, *args, **kwargs):
        self.calls.append("load_weights")

    def load_bin_program(self, binprog, load_mem=True):
        self.calls.append("load_bin_program")
        if self.soccfg is None:
            return
        tproc = self.soccfg["tprocs"][0]
        if isinstance(binprog, dict):
            for key, size in (("pmem", "pmem_size"), ("wmem", "wmem_size")):
                mem = binprog.get(key)
                if mem is not None and size in tproc and len(mem) > tproc[size]:
                    raise BoardResourceError(f"tProc: {key} is {len(mem)} words, {size} is {tproc[size]}")
        else:
            super().load_bin_program(binprog, load_mem)

    def prepare_round(self, *args, **kwargs):
        pass

    def cleanup_round(self, *args, **kwargs):
        pass

    def clear_tproc_counter(self, *args, **kwargs):
        pass

    def start_src(self, *args, **kwargs):
        pass

    def enable_buf(self, *args, **kwargs):
        pass

    def start_readout(self, total_shots, counter_addr=1, ch_list=None, reads_per_shot=1, stride=None):
        if isinstance(reads_per_shot, int):
            reads_per_shot = [reads_per_shot] * len(ch_list or [0])
        super().start_readout(total_shots, counter_addr, ch_list, reads_per_shot)

    def poll_data(self, totaltime=0.1, timeout=None):
        n = self._total_count
        if self.respond is not None:
            data = [np.asarray(a, dtype=np.int64) for a in self.respond(n, list(self._reads_per_shot))]
        else:
            data = [np.zeros((n * nr, 2), dtype=np.int64) for nr in self._reads_per_shot]
        return [(n, (data, {}))]

    def __repr__(self):
        return f"<MockQickSocV2: stub, {'toy' if self.respond else 'zero'} data>"
