"""Readout: the readout as a value, the shot layout, and single-shot discrimination.

Units as in the rest of the core: MHz, us, degrees, gain as a fraction of full scale. IQ values are what the board
returns divided by the window length in readout clock cycles (as v1's readout_lengths_adc normalisation), in ADC
units; a threshold is in the same units, on I after the readout phase.

`Readout` is what `measure(...)` and `branch(...)` take. `ShotLayout` replaces v1's `lane_layout` and
`active_reset_read_num`: every read has a name in the timeline (`measure(ro, name="herald")`), the compiler lists the
reads of a shot in time order, and arrays are taken by name, never by a counted index.

This module is pure: no qick, no labdev, no `experiments`, no `slab`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .pulse import Sweep


@dataclass(frozen=True)
class Readout:
    """One readout: a const tone on `line` and an acquisition window on the ADC role `adc`.

    freq       tone and demodulation frequency (MHz); may be a Sweep (resonator spectroscopy)
    gain       tone gain (fraction of full scale)
    length     tone length (us)
    window     acquisition window (us); None: the tone length
    trig_offset  window start after the tone start (us): the time of flight
    phase      tone phase (deg): rotates the IQ plane (calibrated so g -> e lies along +I)
    threshold  on I after `phase` (ADC units per cycle): above it reads as excited; used by `branch`
    reads      config keys it was built from ("q:readout.freq")
    """
    freq: float | Sweep
    gain: float
    length: float
    trig_offset: float
    phase: float = 0.0
    window: float | None = None
    threshold: float | None = None
    line: str = "readout"
    adc: str = "readout"
    reads: tuple = field(default=(), compare=False)

    @property
    def window_us(self) -> float:
        return float(self.length if self.window is None else self.window)

    @classmethod
    def of(cls, r) -> Readout:
        """A core Readout from any readout-like object: itself, or the Device's typed readout
        (mmlab.core.device.Readout: freq, gain, length, trig_offset, phase, threshold, reads)."""
        if isinstance(r, cls):
            return r
        return cls(freq=r.freq, gain=float(r.gain), length=float(r.length), trig_offset=float(r.trig_offset),
                   phase=float(r.phase or 0.0), threshold=None if r.threshold is None else float(r.threshold),
                   line=getattr(r, "line", "readout"), reads=tuple(getattr(r, "reads", ())))

    def with_(self, **kw) -> Readout:
        from dataclasses import replace
        return replace(self, **kw)


@dataclass(frozen=True)
class ShotLayout:
    """The reads of one shot, in time order (names from the timeline), and the loop shape."""
    reads: tuple
    loops: tuple = ()        # ((axis, n), ...), outermost first, without the repetitions

    def index(self, name: str) -> int:
        try:
            return self.reads.index(name)
        except ValueError:
            raise KeyError(f"no read named {name!r}; this timeline reads {list(self.reads)}") from None

    @property
    def shape(self) -> tuple:
        return tuple(n for _, n in self.loops)

    def averages(self, avg: np.ndarray) -> dict:
        """qick's averaged data for one readout channel, (n_reads, *loops, 2) -> {read: complex array (*loops)}."""
        a = np.asarray(avg, float)
        if a.shape[0] != len(self.reads):
            raise ValueError(f"{a.shape[0]} reads in the data, the layout has {len(self.reads)}: {self.reads}")
        return {r: a[i, ..., 0] + 1j * a[i, ..., 1] for i, r in enumerate(self.reads)}

    def shots(self, raw: np.ndarray) -> dict:
        """qick's per-shot data for one readout channel, (reps, *loops, n_reads, 2) -> {read: complex (reps, *loops)}."""
        a = np.asarray(raw, float)
        if a.shape[-2] != len(self.reads):
            raise ValueError(f"{a.shape[-2]} reads per shot in the data, the layout has {len(self.reads)}")
        return {r: a[..., i, 0] + 1j * a[..., i, 1] for i, r in enumerate(self.reads)}


@dataclass(frozen=True)
class Discriminator:
    """Single-shot assignment: rotate by -angle_deg, compare I with threshold (above: excited)."""
    angle_deg: float = 0.0
    threshold: float = 0.0

    def rotate(self, z) -> np.ndarray:
        return np.asarray(z) * np.exp(-1j * np.radians(self.angle_deg))

    def excited(self, z) -> np.ndarray:
        return self.rotate(z).real > self.threshold

    @classmethod
    def from_assessment(cls, a: dict) -> Discriminator:
        """From fitting.single_shot.assess_single_shot's dict (angle_deg, threshold)."""
        return cls(float(a["angle_deg"]), float(a["threshold"]))


def herald_mask(shots: dict, herald: str, disc: Discriminator) -> np.ndarray:
    """Shots whose herald read is ground: the post-selection of a heralded measurement."""
    return ~disc.excited(shots[herald])
