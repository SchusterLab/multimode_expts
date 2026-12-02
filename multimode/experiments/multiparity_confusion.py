"""Confusion matrix of the two-read multiparity readout of M1 (V1:
``MultiParityConfusionMatrixExperiment`` on ``qsim_base``, about 1700 lines of base classes).

Prepare Fock n = 0..3 (host axis), read ``dev.man1.multiparity()`` (two reads, on-board branch in
between). Each shot gives an outcome pair (read 1, read 2) -> one of 4 labels. The result is
C[n, outcome]; the assignment (which outcome means which n) is the argmax of each row.
Proposed update: ``calib.readout.confusion.multiparity_man1`` (16 numbers, row-major).
"""

from __future__ import annotations

import numpy as np
from pydantic import Field
from strumento.core.fitters import FitResult
from strumento.core.pulses import Seq

from multimode.device import CalUpdate
from multimode.experiment import MMExperiment, Params, ResetSpec


class MultiParityConfusionParams(Params):
    mode: str = "man1"
    photons: list[int] = Field(default_factory=lambda: [0, 1, 2, 3])
    phase: float = 180.0
    cond_phase: float = 90.0
    reset: ResetSpec = Field(default_factory=lambda: ResetSpec(man=True, herald=True))


class MultiParityConfusion(MMExperiment):
    Params = MultiParityConfusionParams

    def host_points(self):
        return list(self.p.photons)

    def body(self, point=None) -> Seq:
        mode = getattr(self.device, self.p.mode)
        return self.device.ladder.fock(int(point)) + mode.multiparity(
            phase=self.p.phase, cond_phase=self.p.cond_phase)

    def analyze(self, result) -> FitResult:
        lanes, thr = result.meta["lanes"], self.device.calib.readout.threshold
        high = self.device.readout.excited_high
        b1 = (lanes["parity1"][..., 0] >= thr) == high  # (reps, n)
        b2 = (lanes["data"][..., 0] >= thr) == high
        outcome = 2 * b1.astype(int) + b2.astype(int)
        mask = self.herald_mask(result)
        mask = np.ones_like(outcome, bool) if mask is None else mask
        c = np.stack([np.bincount(outcome[mask[:, k], k], minlength=4) / max(mask[:, k].sum(), 1)
                      for k in range(outcome.shape[1])])
        assignment = c.argmax(axis=1)
        fidelity = float(np.mean(c[np.arange(len(c)), assignment]))
        unique = len(set(assignment.tolist())) == len(assignment)
        return FitResult(params={}, stderr={}, success=bool(unique), derived={
            "confusion": c.tolist(), "assignment": assignment.tolist(), "fidelity": fidelity,
            "survival": float(mask.mean())})

    def proposed_updates(self, fit) -> list[CalUpdate]:
        path = f"calib.readout.confusion.multiparity_{self.p.mode}"
        flat = [round(float(x), 5) for x in np.ravel(fit.derived["confusion"])]
        old = self.device.calib.readout.confusion.get(f"multiparity_{self.p.mode}")
        return [CalUpdate(path, flat, old=old, source=type(self).__name__)]

    def plot(self, out):
        import matplotlib.pyplot as plt

        c = np.asarray(out.fit.derived["confusion"])
        fig, ax = plt.subplots(figsize=(4, 3.4))
        im = ax.imshow(c, vmin=0, vmax=1, cmap="Blues")
        for (i, j), v in np.ndenumerate(c):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
        ax.set(xticks=range(4), xticklabels=["gg", "ge", "eg", "ee"], yticks=range(len(c)),
               yticklabels=[f"|{n}>" for n in self.p.photons], xlabel="reads (1, 2)", ylabel="prepared")
        fig.colorbar(im)
        fig.tight_layout()
        return fig

    def toy_model(self, lane, dims):
        n = int(self._host_point)
        p = np.zeros(3)
        if lane == "parity1":
            p[1] = 0.96 if n % 2 else 0.03
        elif lane == "data":
            p[1] = 0.94 if n in (2, 3) else 0.05
        else:
            return None
        p[0] = 1 - p[1]
        return p
