"""Sideband length Rabi on a ladder rung |f,n> <-> |g,n+1> (V1: ``LengthRabiGeneralF0g1Experiment``
plus the preprocessor and postprocessor of ``multiphoton_calibration_v2_*.ipynb``).

Sequence: prepare |f,n>, play ``fg(n)`` with a swept flat length (a tProc loop, one program),
map the population left in |f,n> to |e,n> with ``ef(n)``, read. P(e) oscillates in the length;
the pi length is half the period. Proposed update: ``calib.ladder.fg.<n>.pi.length_us``.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field, field_validator
from strumento.core.fitters import FitResult, fit_rabi
from strumento.core.pulses import Seq
from strumento.core.sweeps import Loop, Sweep

from multimode.device import CalUpdate
from multimode.experiment import MMExperiment, Params
from multimode.gates import SIDEBAND


class SidebandLengthRabiParams(Params):
    photon: int = Field(0, ge=0, description="n of the rung f_n -> g_(n+1)")
    start_us: float = Field(0.01, gt=0, description="shortest flat length")
    stop_us: float = Field(1.5, gt=0)
    points: int = Field(101, ge=3)
    gain: int | None = Field(None, description="DAC code; None: the calibrated gain")
    freq_mhz: float | None = Field(None, description="None: the calibrated frequency")

    @field_validator("stop_us")
    @classmethod
    def _order(cls, v, info):
        if v <= info.data.get("start_us", 0):
            raise ValueError("stop_us must be larger than start_us")
        return v


class SidebandLengthRabi(MMExperiment):
    Params = SidebandLengthRabiParams

    def __init__(self, device, params=None, *, prep: Seq | None = None, **kw) -> None:
        super().__init__(device, params, prep=prep, **kw)
        if prep is None:  # the default preparation is part of the experiment: |f,n>
            self.prep = device.ladder.f_state(self.p.photon)

    def loops(self):
        return (Loop("length", self.p.points),)

    def lengths(self) -> np.ndarray:
        """The played axis: the requested range snapped to whole generator cycles."""
        lo, hi = self.device.ladder.time_grid(SIDEBAND, self.p.start_us, self.p.stop_us, self.p.points)
        return np.linspace(lo, hi, self.p.points)

    def body(self, point=None) -> Seq:
        n, lad = self.p.photon, self.device.ladder
        x = self.lengths()
        rabi = lad.fg(n, length=Sweep(start=x[0], stop=x[-1], on="length"),
                      gain=self.p.gain, freq=self.p.freq_mhz)
        return Seq().play(rabi).play(lad.ef(n))

    def analyze(self, result) -> FitResult:
        pe = self.p_e(result)
        x = np.asarray(result.xpts) if result.xpts is not None else self.lengths()
        fit = fit_rabi(x, pe)
        fit.derived["pi_length_us"] = fit.derived["period"] / 2
        fit.derived["p_e"] = pe.tolist()
        return fit

    def proposed_updates(self, fit) -> list[CalUpdate]:
        n = self.p.photon
        path = f"calib.ladder.fg.{n}.pi.length_us"
        return [CalUpdate(path, round(float(fit.derived["pi_length_us"]), 5),
                          old=self.device.model.get(path), source=type(self).__name__)]

    def plot(self, out):
        import matplotlib.pyplot as plt

        x, d = np.asarray(out.result.xpts), out.fit.derived
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.plot(x, d["p_e"], "o", ms=3)
        ax.axvline(d["pi_length_us"], ls="--", c="k", lw=0.8)
        ax.set(xlabel="flat length (us)", ylabel="P(e)",
               title=f"fg({self.p.photon}) length Rabi: pi = {d['pi_length_us']:.4f} us")
        fig.tight_layout()
        return fig

    def toy_model(self, lane: str, dims):
        if lane != "data":
            return None
        t = self.lengths()
        t_pi = self.device.calib.ladder.fg[self.p.photon].pi.length_us
        pe = np.cos(np.pi * t / (2 * t_pi)) ** 2  # population left in |f,n>, mapped to e
        p = np.zeros((len(t), 3))
        p[:, 1], p[:, 0] = pe, 1 - pe
        return p
