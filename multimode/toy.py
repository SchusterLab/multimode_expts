"""A toy-physics soc for offline runs: real V2 assembly (Strumento's mock), fake but meaningful shots.

``MockQickSocV2`` compiles the real program and returns zeros. ``ToySoc`` returns per-shot IQ
drawn around g/e/f blob centres, with state probabilities from the experiment's ``toy_model``.
It exists to exercise acquisition, lanes and analysis end to end without a board. It is not a
simulator of the device: the model is a few lines per experiment, and it knows nothing about
the pulses actually compiled.
"""

from __future__ import annotations

import numpy as np
from strumento.core.mock import MockQickSocV2


class ToySoc(MockQickSocV2):
    def __init__(self, soccfg: dict, *, seed: int = 0, noise: float = 0.15) -> None:
        super().__init__(soccfg)
        self.rng = np.random.default_rng(seed)
        self.noise = noise  # blob sigma, as a fraction of the g-e separation
        self._armed = None

    def arm_shots(self, *, experiment, program, lanes: list[str]) -> None:
        self._armed = (experiment, program, lanes)

    def _centres(self, readout) -> np.ndarray:
        ig = readout.i_g if readout.i_g is not None else -100.0
        ie = readout.i_e if readout.i_e is not None else 0.0
        sep = ie - ig
        return np.array([[ig, 0.0], [ie, 0.0], [ie + 0.4 * sep, 0.6 * abs(sep)]])

    def poll_data(self):
        if self._armed is None:
            return super().poll_data()
        experiment, program, lanes = self._armed
        self._armed = None
        dims = list(program.loop_dims)  # (reps, *loops)
        ro = experiment.device.calib.readout
        centres = self._centres(ro)
        sigma = self.noise * abs(centres[1, 0] - centres[0, 0])
        window = float(next(iter(program.ro_chs.values()))["length"])
        model = getattr(experiment, "toy_model", None)
        reads = []
        for lane in lanes:
            p = model(lane, dims[1:]) if model is not None else None
            if p is None:  # lanes the model does not describe: the qubit is in g
                p = np.zeros((*dims[1:], 3))
                p[..., 0] = 1.0
            p = np.broadcast_to(np.asarray(p, float), (*dims[1:], 3))
            u = self.rng.random((dims[0], *dims[1:]))
            cum = np.cumsum(p, axis=-1)
            state = (u[..., None] > cum[None, ...]).sum(axis=-1).clip(0, 2)
            iq = centres[state] + self.rng.normal(0.0, sigma, (*state.shape, 2))
            reads.append(iq)
        acc = np.stack(reads, axis=-2) * window  # (reps, *loops, reads, 2), accumulated
        return [(int(np.prod(dims)), ([np.rint(acc).astype(np.int64).reshape(-1, 2)], None))]
