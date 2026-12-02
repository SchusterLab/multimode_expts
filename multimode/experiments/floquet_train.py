"""Floquet swap train with its phase ledger (V1: ``FloquetProgram`` / ``floquet_train.py``,
``floquet_phase_frame.py``, ``floquet_register_bank.py``; used by FockPopulation, MBR time trace).

Load one photon into M1, play N cycles of Floquet steps M1 <-> S_k (k in ``modes``, in order),
bring M1 back to the qubit and read: P(e) is the M1 return probability after N cycles.

The ledger: each step plays at the current phase of its mode, then every other mode advances by
``calib.floquet[M1-S<other>].phase_from_deg[M1-S<pulsed>]``; a detuning d_k adds 360 d_k t. Within
a cycle this repeats identically, so the phase of each step is affine in the cycle index:
phi_k(c) = phi_k(0) + c * delta_k. That is what a named Strumento repeat sweeps
(``Seq.repeat(body, N, name="cycle")`` + ``Sweep(..., on="cycle")``): the whole train is one
hardware loop, whatever N. ``hardware_loop=False`` unrolls it with host-computed phases (the V1
default), which runs into program memory for long trains.
The cycle counts are a host axis (a repeat count is not sweepable).
"""

from __future__ import annotations

import numpy as np
from pydantic import Field
from strumento.core.fitters import FitResult
from strumento.core.pulses import Seq
from strumento.core.sweeps import Sweep

from multimode.experiment import MMExperiment, Params


def ledger(device, modes: list[int], detunings_mhz: list[float] | None = None):
    """(start phases of each step in cycle 0, phase advance per cycle), both per step, in deg."""
    fl = device.calib.floquet
    det = detunings_mhz or [0.0] * len(modes)
    names = [f"M1-S{k}" for k in modes]
    t_step = [fl[n].length_us + 4 * fl[n].ramp_sigma_us for n in names]
    t_cycle = sum(t_step)
    offsets = [0.0] * len(modes)
    start = []
    for j, pulsed in enumerate(names):
        start.append(offsets[j])
        for i, other in enumerate(names):
            if i != j:
                offsets[i] += fl[other].phase_from_deg.get(pulsed, 0.0)
    # after one cycle the ledger moved by `offsets`; detuning adds 360 d t per cycle
    advance = [offsets[i] + 360.0 * det[i] * t_cycle for i in range(len(modes))]
    return start, advance, t_cycle


class FloquetTrainParams(Params):
    modes: list[int] = Field(default_factory=lambda: [4, 5, 6, 7])
    cycles: list[int] = Field(default_factory=lambda: [1, 2, 5, 10, 20, 50, 100])
    detunings_mhz: list[float] | None = None
    hardware_loop: bool = True


class FloquetTrain(MMExperiment):
    Params = FloquetTrainParams

    def __init__(self, device, params=None, *, prep: Seq | None = None, **kw) -> None:
        super().__init__(device, params, prep=prep, **kw)
        if prep is None:
            self.prep = device.ladder.fock(1)

    def host_points(self):
        return list(self.p.cycles)

    def train(self, n: int) -> Seq:
        start, advance, _ = ledger(self.device, self.p.modes, self.p.detunings_mhz)
        swap = self.device.swap
        names = [f"M1-S{k}" for k in self.p.modes]
        if self.p.hardware_loop and n > 1:
            cycle = Seq()
            for name, phi, d in zip(names, start, advance):
                cycle.play(swap.floquet(name, phase=Sweep(start=phi, stop=phi + (n - 1) * d, on="cycle")))
            return Seq().repeat(cycle, n, name="cycle")
        seq = Seq()
        for c in range(n):
            for name, phi, d in zip(names, start, advance):
                seq.play(swap.floquet(name, phase=(phi + c * d) % 360.0))
        return seq

    def body(self, point=None) -> Seq:
        lad = self.device.ladder
        return self.train(int(point)).play(lad.fg(0)).play(lad.ef(0))

    def analyze(self, result) -> FitResult:
        pe = self.p_e(result)
        return FitResult(params={}, stderr={}, success=True,
                         derived={"cycles": self.p.cycles, "p_return": np.ravel(pe).tolist()})

    def plot(self, out):
        import matplotlib.pyplot as plt

        d = out.fit.derived
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.plot(d["cycles"], d["p_return"], "o-", ms=3)
        ax.set(xlabel="Floquet cycles", ylabel="P(photon back in M1)", title="Floquet train")
        fig.tight_layout()
        return fig

    def toy_model(self, lane, dims):
        if lane != "data":
            return None
        n = int(self._host_point)
        back = 0.5 + 0.5 * np.cos(2 * np.pi * n / 37) * np.exp(-n / 80)
        return np.array([1 - back, back, 0.0])
