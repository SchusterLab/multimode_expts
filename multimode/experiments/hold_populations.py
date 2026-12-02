"""g/e/f populations of prepared states after a hold time (V1: a list of ``HistogramExperiment``
jobs with ``pre_sweep_pulse`` overrides plus about 35 lines of shot classification in the cell,
``measurement_notebooks/guan/yoko450ua_calibration.py`` cells 5 and 8).

One experiment holds the whole study: the reference preparations g, e, f (for the blob centres and
the 3x3 assignment matrix) and the test preparations, each read after every hold time. The
populations are classified per shot (nearest centre) and corrected with the assignment matrix.

Hold times on a uniform grid are a tProc loop (one program per preparation); any other list is a
host axis (one program per preparation and hold).
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from pydantic import Field, field_validator
from strumento.core.fitters import FitResult
from strumento.core.pulses import Seq
from strumento.core.sweeps import Loop, Sweep

from multimode.analysis import fit_decay, nearest, populations
from multimode.experiment import MMExperiment, Params

REFERENCES = ("g", "e", "f")


class HoldPopulationsParams(Params):
    preps: list[str] = Field(default_factory=lambda: ["f_state(0)", "f_state(1)", "f_state(2)"],
                             description="test preparations, as ladder calls: fock(n), e_state(n), f_state(n)")
    holds_us: list[float] = Field(default_factory=lambda: [0, 2, 5, 10, 20, 40])

    @field_validator("holds_us")
    @classmethod
    def _sorted(cls, v):
        if sorted(v) != v or v[0] < 0:
            raise ValueError("holds_us must be sorted and >= 0")
        return v


class HoldPopulations(MMExperiment):
    Params = HoldPopulationsParams

    def __init__(self, device, params=None, **kw) -> None:
        super().__init__(device, params, **kw)
        for name in self.p.preps:
            self._prep_seq(name)  # fail now, not after the first program

    def _uniform(self) -> bool:
        h = np.asarray(self.p.holds_us, float)
        return len(h) > 2 and np.allclose(np.diff(h), h[1] - h[0])

    def _prep_seq(self, name: str) -> Seq:
        q, lad = self.device.qubit, self.device.ladder
        if name == "g":
            return Seq()
        if name == "e":
            return Seq().play(q.pi("ge"))
        if name == "f":
            return Seq().play(q.pi("ge")).play(q.pi("ef"))
        fn, _, arg = name.partition("(")
        if fn not in ("fock", "e_state", "f_state") or not arg.endswith(")"):
            raise ValueError(f"prep {name!r}: use g, e, f, fock(n), e_state(n) or f_state(n)")
        return getattr(lad, fn)(int(arg[:-1]))

    def all_preps(self) -> list[str]:
        return [*REFERENCES, *self.p.preps]

    def host_points(self):
        if self._uniform():
            return self.all_preps()
        return [(name, t) for name in self.all_preps() for t in self.p.holds_us]

    def loops(self):
        return (Loop("hold", len(self.p.holds_us)),) if self._uniform() else ()

    def body(self, point=None) -> Seq:
        if self._uniform():
            h = self.p.holds_us
            hold = Sweep(start=float(h[0]), stop=float(h[-1]), on="hold")
            return self._prep_seq(point).wait(hold)
        name, t = point
        seq = self._prep_seq(name)
        return seq.wait(float(t)) if t > 0 else seq

    def analyze(self, result) -> FitResult:
        shots = result.meta["lanes"]["data"]  # (reps, host, [hold], 2)
        n_prep, n_hold = len(self.all_preps()), len(self.p.holds_us)
        shots = shots.reshape(shots.shape[0], n_prep, n_hold, 2)
        mask = self.herald_mask(result)
        if mask is not None:
            mask = mask.reshape(mask.shape[0], n_prep, n_hold)
        refs = shots[:, :3]  # references, all holds
        centres = np.median(refs[:, :, 0], axis=0)  # g, e, f at zero hold
        labels = nearest(shots, centres)
        raw = populations(labels, 3, mask)  # (prep, hold, 3)
        a = raw[:3, 0]  # A[prepared, assigned]
        corrected = np.linalg.solve(a.T, raw.reshape(-1, 3).T).T.reshape(raw.shape)
        derived = {"preps": self.all_preps(), "holds_us": self.p.holds_us,
                   "assignment": a.tolist(), "populations": corrected.tolist()}
        ok = True
        for k, name in enumerate(self.p.preps):
            pf = corrected[3 + k, :, 2]
            fit = fit_decay(self.p.holds_us, pf, offset=0.0)
            derived[f"tau_f_us[{name}]"] = fit.derived["tau"]
            ok &= fit.success
        return FitResult(params={}, stderr={}, derived=derived, success=bool(ok))

    # toy: |f,0> -> e (T1_ef), |f,n>=1 -> g fast
    TOY_TAU: ClassVar[dict[int, tuple[float, int]]] = {0: (120.0, 1), 1: (6.0, 0), 2: (2.4, 0)}

    def plot(self, out):
        import matplotlib.pyplot as plt

        d = out.fit.derived
        pops = np.asarray(d["populations"])[3:]
        fig, axs = plt.subplots(1, len(self.p.preps), figsize=(3.6 * len(self.p.preps), 3.2), sharey=True,
                                squeeze=False)
        for ax, name, p in zip(axs[0], self.p.preps, pops):
            for j, s in enumerate("gef"):
                ax.plot(self.p.holds_us, p[:, j], "o-", ms=3, label=f"P({s})")
            ax.set(title=f"{name}: tau_f = {d[f'tau_f_us[{name}]']:.1f} us", xlabel="hold (us)")
        axs[0][0].set_ylabel("population (corrected)")
        axs[0][0].legend(fontsize=7)
        fig.tight_layout()
        return fig

    def toy_model(self, lane, dims):
        if lane != "data":
            return None
        pt = self._host_point
        name, holds = (pt, np.asarray(self.p.holds_us, float)) if self._uniform() else (pt[0], np.array([pt[1]]))
        p = np.zeros((len(holds), 3))
        if name in REFERENCES:
            p[:, REFERENCES.index(name)] = 1.0
        elif name.startswith("f_state"):
            tau, into = self.TOY_TAU.get(int(name[8:-1]), (1.0, 0))
            pf = np.exp(-holds / tau)
            p[:, 2], p[:, into] = pf, 1 - pf
        else:
            p[:, 0] = 1.0
        return p if self._uniform() else p[0]
