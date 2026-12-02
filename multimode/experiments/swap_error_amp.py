"""Error amplification of a storage swap (V1: ``ErrorAmplificationExperiment`` with
``pulse_type=['storage', 'M1-S4', 'pi', 0]``, run by autocal steps ``storage.<row>.ea_*``).

Load one photon into M1 (``fock(1)``), play 2N swaps M1 <-> Sk, bring the photon back to the
qubit (``fg(0)``, ``ef(0)``: |g,1> -> |e,0>) and read. At the right gain (or frequency) every
2N-swap row returns the photon, so P(e) peaks; more pairs make the peak narrower. The rows (N)
are a host axis (one program each); the gain or frequency is a tProc loop.
The product of the rows is fitted with a gaussian; its centre is the proposed update.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field
from strumento.core.fitters import FitResult
from strumento.core.pulses import Seq
from strumento.core.sweeps import Loop, Sweep

from multimode.analysis import fit_peak
from multimode.device import CalUpdate
from multimode.experiment import MMExperiment, Params


class SwapErrorAmpParams(Params):
    swap: str = Field("M1-S4", description="row of calib.swaps")
    parameter: Literal["gain", "freq"] = "gain"
    span: float = Field(0.1, gt=0, description="gain: fraction of the gain; freq: MHz")
    points: int = Field(31, ge=5)
    pairs: list[int] = Field(default_factory=lambda: [1, 2, 3, 4, 5, 6],
                             description="rows: N pairs of swaps (2N pulses) each")
    hardware_repeat: bool = Field(True, description="play the 2N swaps as a tProc loop, not unrolled")


class SwapErrorAmp(MMExperiment):
    Params = SwapErrorAmpParams

    def __init__(self, device, params=None, *, prep: Seq | None = None, **kw) -> None:
        super().__init__(device, params, prep=prep, **kw)
        if prep is None:
            self.prep = device.ladder.fock(1)
        if self.p.swap not in device.calib.swaps:
            raise KeyError(f"no swap {self.p.swap!r} in calib.swaps")

    def centre(self) -> float:
        s = self.device.calib.swaps[self.p.swap]
        return float(s.gain) if self.p.parameter == "gain" else s.freq_mhz

    def axis(self) -> np.ndarray:
        c = self.centre()
        half = c * self.p.span / 2 if self.p.parameter == "gain" else self.p.span / 2
        x = np.linspace(c - half, c + half, self.p.points)
        return np.round(x) if self.p.parameter == "gain" else x

    def loops(self):
        return (Loop("x", self.p.points),)

    def host_points(self):
        return list(self.p.pairs)

    def body(self, point=None) -> Seq:
        x = self.axis()
        sweep = Sweep(start=float(x[0]), stop=float(x[-1]), on="x")
        swap = self.device.swap(self.p.swap, **{self.p.parameter: sweep})
        pair = Seq().play(swap).play(swap)
        seq = Seq()
        if self.p.hardware_repeat:
            seq.repeat(pair, count=int(point))
        else:
            for _ in range(int(point)):
                seq += pair
        lad = self.device.ladder
        return seq.play(lad.fg(0)).play(lad.ef(0))

    def analyze(self, result) -> FitResult:
        pe = self.p_e(result)  # (rows, points)
        x = self.axis()
        product = np.prod(pe, axis=0)
        fit = fit_peak(x, product)
        fit.derived.update(p_e=pe.tolist(), product=product.tolist(), x=x.tolist())
        return fit

    def proposed_updates(self, fit) -> list[CalUpdate]:
        field = "gain" if self.p.parameter == "gain" else "freq_mhz"
        value = fit.derived["centre"]
        value = round(value) if field == "gain" else round(value, 6)
        path = f"calib.swaps.{self.p.swap}.{field}"
        return [CalUpdate(path, value, old=self.device.model.get(path), source=type(self).__name__)]

    def plot(self, out):
        import matplotlib.pyplot as plt

        d = out.fit.derived
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for n, row in zip(self.p.pairs, d["p_e"]):
            ax.plot(d["x"], row, lw=0.8, label=f"{2 * n} swaps")
        ax.plot(d["x"], d["product"], "k", lw=2, label="product")
        ax.axvline(d["centre"], ls="--", c="k", lw=0.8)
        ax.set(xlabel=self.p.parameter, ylabel="P(e)", title=f"{self.p.swap} error amplification")
        ax.legend(fontsize=7)
        fig.tight_layout()
        return fig

    def toy_model(self, lane, dims):
        if lane != "data":
            return None
        n = int(self._host_point)
        x = self.axis()
        true = 1.03 * self.centre() if self.p.parameter == "gain" else self.centre() + 0.02
        theta = np.pi * x / true if self.p.parameter == "gain" else np.pi * np.ones_like(x)
        detune = 0.0 if self.p.parameter == "gain" else (x - true) / 0.15
        back = np.cos(n * theta) ** 2 / (1 + (n * detune) ** 2)  # photon back in M1
        p = np.zeros((len(x), 3))
        p[:, 1], p[:, 0] = back, 1 - back
        return p
