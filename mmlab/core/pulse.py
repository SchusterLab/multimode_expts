"""The shared vocabulary of the new core: a pulse in physical units, its envelope, and a hardware sweep.

Units (everywhere in `mmlab/core`): frequency MHz, time us, phase degrees, gain as a fraction of full scale (-1..1).
The compiler (`compile.py`) is the only place that converts to registers, cycles or DAC integers.

`line` is a role of the setup's v2 wiring (`mm_hw`: qubit, readout, sideband, manipulate_in, storage_in, flux_low,
flux_high), never a generator number.

Any numeric field of a Pulse may be a `Sweep`: the compiler makes it a hardware loop (`add_loop` + `QickSweep1D`).
Sweeps that share a `name` share one loop axis (for example a Ramsey wait and its phase advance). A list sweep or a
peripheral sweep is not a `Sweep`: it is an outer Python loop through labdev's `ctx.sweep`.

This module is pure: no qick, no labdev, no `experiments`, no `slab`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal, Union

import numpy as np


@dataclass(frozen=True)
class Sweep:
    """A linear hardware sweep: `n` points from `start` to `stop` (both included)."""
    start: float
    stop: float
    n: int
    name: str = ""

    def __post_init__(self):
        if self.n < 2:
            raise ValueError(f"a sweep needs at least 2 points, got n={self.n}")

    @property
    def step(self) -> float:
        return (self.stop - self.start) / (self.n - 1)

    def values(self) -> np.ndarray:
        return np.linspace(self.start, self.stop, self.n)


Value = Union[float, Sweep]


@dataclass(frozen=True)
class Envelope:
    """The shape of a pulse.

    kind:
      const      flat for `length`
      gauss      a Gaussian of `sigma`, `length` long (usually 4 sigma)
      flat_top   Gaussian ramps of `sigma` on each side of a flat part; `length` is the flat part
      preload_flattop  the same shape as flat_top (ramps of `sigma`, 6 sigma in all, around a plateau of `length`),
                 stored as ONE waveform (v1 add_preloaded_flat_top: the Floquet pulses); `length` cannot be swept
      arb        a stored waveform named `waveform` (I/Q samples held by the compiler's waveform table)
    """
    kind: Literal["const", "gauss", "flat_top", "preload_flattop", "arb"]
    sigma: float | None = None
    waveform: str | None = None

    def __post_init__(self):
        if self.kind in ("gauss", "flat_top", "preload_flattop") and not self.sigma:
            raise ValueError(f"a {self.kind} envelope needs sigma")
        if self.kind == "arb" and not self.waveform:
            raise ValueError("an arb envelope needs a waveform name")


CONST = Envelope("const")


@dataclass(frozen=True)
class Pulse:
    """One pulse on one line, in physical units. `reads` lists the config keys it was built from ("q:qubit.f_ge")."""
    line: str
    freq: Value
    gain: Value
    length: Value
    envelope: Envelope = CONST
    phase: Value = 0.0
    name: str = ""
    reads: tuple[str, ...] = field(default=(), compare=False)

    def with_(self, **overrides) -> "Pulse":
        """A copy with some fields changed; any numeric field may become a Sweep."""
        return replace(self, **overrides)

    def sweeps(self) -> dict[str, Sweep]:
        return {k: v for k in ("freq", "gain", "length", "phase") if isinstance(v := getattr(self, k), Sweep)}
