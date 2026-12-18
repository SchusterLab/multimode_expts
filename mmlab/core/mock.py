"""A mock QICK soc for qick 0.2.450 programs: the real program is built, compiled and run through qick's acquire loop;
only the leaf soc calls are stubbed, with the board's resource checks (envelope memory, program and waveform memory,
readout buffers) done on the same conditions as the drivers.

`respond(n_shots, reads_per_shot) -> [int64 array (n_shots * reads, 2) per readout channel]` gives the data, in qick's
order (shots in loop order, repetitions outermost; reads innermost), accumulated over the window (not normalised).
`mmlab.core.sim.Responder` answers a timeline with a physics model; without `respond` the data is zeros.

`snapshot_soccfg()`: the BF5 v2 image description (configs/soccfg_snapshot_v2.json), which the tests and the sim
backend use.

The core's own copy (rebuild.md decision 6): it imports nothing from `experiments`. The ports keep using
mmlab/mock.py until they are deleted.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SNAPSHOT_V2 = Path(__file__).resolve().parents[2] / "configs" / "soccfg_snapshot_v2.json"


class BoardResourceError(RuntimeError):
    """A program needs more of a board resource than the firmware has (the driver would refuse it)."""


def snapshot_soccfg():
    from qick import QickConfig
    return QickConfig(json.loads(SNAPSHOT_V2.read_text()))


class MockQickSocV2:
    def __init__(self, soccfg=None, respond=None):
        self.soccfg = soccfg
        self.respond = respond
        self.calls: list = []
        self.envelopes: dict = {}
        self._total_count = 0
        self._reads_per_shot: list = [1]

    # ---- program upload: the driver checks ------------------------------------------------------------------------
    def load_envelope(self, ch, data, addr):
        self.calls.append("load_envelope")
        n = len(np.asarray(data))
        self.envelopes[(ch, addr)] = n
        if self.soccfg is not None:
            gen = self.soccfg["gens"][ch]
            if n + addr > gen["maxlen"]:
                raise BoardResourceError(f"gen {ch} ({gen['type']}): envelope of {n} samples at address {addr} ends "
                                         f"past maxlen {gen['maxlen']}")

    def load_bin_program(self, binprog, load_mem=True):
        self.calls.append("load_bin_program")
        if self.soccfg is None:
            return
        tproc = self.soccfg["tprocs"][0]
        for key, size in (("pmem", "pmem_size"), ("wmem", "wmem_size")):
            mem = binprog.get(key) if isinstance(binprog, dict) else (binprog if key == "pmem" else None)
            if mem is not None and size in tproc and len(mem) > tproc[size]:
                raise BoardResourceError(f"tProc: {key} is {len(mem)} words, {size} is {tproc[size]}")

    def config_buf(self, ch, address=0, length=1, enable=True):
        if self.soccfg is not None and length >= self.soccfg["readouts"][ch]["buf_maxlen"]:
            raise BoardResourceError(f"readout {ch}: decimated length {length} >= buf_maxlen")

    # ---- averaged acquisition --------------------------------------------------------------------------------------
    def start_readout(self, total_shots, counter_addr=1, ch_list=None, reads_per_shot=1, stride=None):
        if isinstance(reads_per_shot, int):
            reads_per_shot = [reads_per_shot] * len(ch_list or [0])
        self._total_count = int(total_shots)
        self._reads_per_shot = list(reads_per_shot)

    def poll_data(self, totaltime=0.1, timeout=None):
        n = self._total_count
        if self.respond is not None:
            data = [np.asarray(a, dtype=np.int64) for a in self.respond(n, list(self._reads_per_shot))]
        else:
            data = [np.zeros((n * nr, 2), dtype=np.int64) for nr in self._reads_per_shot]
        return [(n, (data, {}))]

    def get_tproc_counter(self, addr=None):
        return self._total_count

    def load_timeline(self, tl, wiring: dict | None = None):
        """Tell a timeline-aware responder (mmlab.core.sim.Responder) what is about to run (run.acquire calls this).
        With the wiring and this board's soccfg it also gets each line's generator clock, so it plays swept pulse
        lengths at the steps the compiler plays."""
        load = getattr(self.respond, "load", None)
        if not callable(load):
            return
        if wiring is None or self.soccfg is None:
            load(tl)
            return
        from .compile import gen_of
        soccfg = self.soccfg
        load(tl, fabric=lambda line: float(soccfg["gens"][gen_of(wiring, line)[0]]["f_fabric"]))

    # ---- no-ops (the board would configure itself) ----------------------------------------------------------------
    def _noop(self, *args, **kwargs):
        return None

    start_src = stop_tproc = start_tproc = set_nyquist = set_mixer_freq = configure_readout = config_avg = _noop
    config_mux_gen = config_mux_readout = reload_mem = load_weights = prepare_round = cleanup_round = _noop
    clear_tproc_counter = set_tproc_counter = enable_buf = _noop

    def __repr__(self):
        return f"<core MockQickSocV2: {'responder' if self.respond else 'zero'} data>"
