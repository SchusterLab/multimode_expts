"""Seed rules of the storage swaps (M1-Sj) and their Floquet pulses: where to look before a calibration scan.

Pure functions of stored values (no device, no labdev); stream J turns them into graph nodes. The findings are those
of ``docs/status/autocal.md`` (storage findings 5, 12, 14, 15, 16); the numbers that test them are the stored bf5
tables of 12-08 to 12-14 (``tests/data/storage_fits/tables.json``, ``tests/test_storage_seeds.py``).

Frequency of a swap at a new bias (finding 5). The swap frequency is |f_S - f_M1| with f_S above f_M1 here, so a
move of M1 moves every swap the other way. The storage modes move too (they hybridise with the coupler), so the best
seed takes the common move from the modes already calibrated at the new bias:
- ``seed_from_reference(reference, known)``: seed_j = reference_j + median_k(known_k - reference_k) over the modes k
  known in both. ``reference`` is any table of the same modes: the M2-Sj rows of the swap table (their offset
  M1-Sj - M2-Sj is 165-167 MHz at 0.15 mA, 175.6-177.3 at 0.40 mA: steady across the modes within about 1 MHz, and it
  found S7 at 0.40 mA), or the calibrated M1-Sj table of another bias;
- ``seed_from_m1_shift(old, f_m1_old, f_m1_new)``: old - (f_M1 new - f_M1 old), when no mode is known yet (0.15 ->
  0.40 mA: 0.0 to -1.9 MHz off; 0.40 -> 0.45 mA: 0.2 to 0.7 MHz).
Both are within the 6 MHz change limit of the spectroscopy, which then finds the line (finding 13: the stored seed of
S7 was 22 MHz off and needed a hand write).

``swap_seed_from_spec(weak, stored, keep)``: the spectroscopy step (a long, weak drive) gives a line near the swap;
the drive shifts the swap from it (0.40 mA: S2 -0.36, S4 +0.25 MHz), so the stored swap frequency stays when the line
is within ``keep`` (1 MHz) of it and moves to the line otherwise (a cold start).

Swap at another gain (finding 15). The swap rate is linear in the gain (0.40 mA M1-S6: pi 14.71 us at gain 1500, 7.41
us at 3000, ratio 1.985), so ``pi_at_gain`` scales pi by gain_ref / gain. The swap frequency moves with the gain
squared (the drive's Stark shift): ``fit_shift(points)`` fits f = f0 + a g^2 to (gain, freq) points and
``swap_freq_at_gain`` evaluates it (S6: 1247.067 MHz at 1500 and 1247.425 at 3000 give 1249.8 MHz at the old working
gain 7336, outside the chevron window of cdk79 that failed there).

Windows (findings 16 and 12):
- ``chevron_window(center, pi)``: frequency rows over ``span_rates`` (6) on-resonance rates rabi = 1 / (2 pi), in 11
  rows (a step of 0.6 rabi; the stored accepted chevrons have 0.27-1.05), and lengths to 1.5 periods at resonance;
- ``swap_rabi_window(pi)``: the length Rabi to ``span_pi`` (3) pi lengths, 1.5 periods (0.40 mA M1-S5: pi 2.49 us in a
  fixed 3 us window gave 0.6 period, and error amplification then moved the gain by -5 %).

Floquet start at a new bias (finding 14). A Floquet pulse is the storage swap drive played for ``length`` (flat top
with Gaussian ramps of ``ramp_sigma``) at a lower gain, pi_frac of them making one swap:
- ``floquet_gain(swap_gain, swap_pi, pi_frac, length, ramp_sigma)``: the rate is linear in the gain, so one pulse turns
  pi / pi_frac when gain = swap_gain swap_pi / (pi_frac L_eff), L_eff = length + ``RAMP_FACTOR`` ramp_sigma. RAMP_FACTOR
  3.0 is fitted on the 0.15 mA tables (12-08 to 12-12): L_eff 0.0658-0.0680 us for 6 of the 7 modes (S2: 0.081; its
  stored pi may belong to another pulse);
- ``floquet_freq(f_weak, g_weak, f_swap, g_swap, g_floquet)``: the swap frequency at the Floquet gain from the shift
  model through the weak line (spectroscopy at low gain) and the calibrated swap. At 0.15 mA, with the gain-1000
  spectroscopy lines of 12-12: 8-20 kHz from the calibrated Floquet frequencies of S4-S7.
The failed 0.40 mA start (ch66y, c2rva) used the gain this rule gives but the storage frequency minus the 0.15 mA
Floquet offset, and its rows never reach the bright level (P_e <= 0.85 anywhere in 0.8 MHz); the locate scan that
stream J should run is in ``docs/log/2026-12-18_storage-fits.md``.
"""
from __future__ import annotations

import numpy as np

RAMP_FACTOR = 3.0          # L_eff = length + RAMP_FACTOR ramp_sigma (fitted on the 0.15 mA Floquet tables)


def seed_from_reference(reference: dict, known: dict) -> dict:
    """{row: seed} for every row of ``reference``: reference + the median of (known - reference) over the rows known in
    both (module doc). Empty when no row is known in both. A known row keeps its seed too (leave-one-out tests)."""
    common = [k for k in known if k in reference and np.isfinite(known[k]) and np.isfinite(reference[k])]
    if not common:
        return {}
    off = float(np.median([float(known[k]) - float(reference[k]) for k in common]))
    return {k: float(v) + off for k, v in reference.items() if np.isfinite(v)}


def reference_offset(reference: dict, known: dict) -> tuple[float, float, int]:
    """(median offset, its spread = 1.4826 MAD, number of rows) of known - reference."""
    d = np.array([float(known[k]) - float(reference[k]) for k in known if k in reference])
    if d.size == 0:
        return np.nan, np.nan, 0
    med = float(np.median(d))
    return med, float(1.4826 * np.median(np.abs(d - med))) if d.size > 1 else np.nan, int(d.size)


def seed_from_m1_shift(old: float, f_m1_old: float, f_m1_new: float) -> float:
    """The swap frequency after M1 moved from f_m1_old to f_m1_new (swap = f_S - f_M1, f_S fixed)."""
    return float(old) - (float(f_m1_new) - float(f_m1_old))


def swap_seed_from_spec(weak: float, stored: float, keep: float = 1.0) -> tuple[float, str]:
    """(swap frequency to keep or write, the rule) from the weak spectroscopy line (module doc)."""
    if abs(float(stored) - float(weak)) < keep:
        return float(stored), "swap frequency kept (weak line within SPEC_KEEP)"
    return float(weak), "swap frequency moved to the weak line"


def fit_shift(points) -> tuple[float, float]:
    """(f0, a) of f = f0 + a g^2 through (gain, freq) points (least squares; two points give the exact line)."""
    p = np.asarray(points, float).reshape(-1, 2)
    if p.shape[0] < 2 or np.ptp(p[:, 0] ** 2) == 0:
        return np.nan, np.nan
    a, f0 = np.polyfit(p[:, 0] ** 2, p[:, 1], 1)
    return float(f0), float(a)


def swap_freq_at_gain(points, gain):
    """The swap frequency at ``gain`` (a number or an array) from the shift model through (gain, freq) points."""
    f0, a = fit_shift(points)
    out = f0 + a * np.asarray(gain, float) ** 2
    return float(out) if out.ndim == 0 else out


def pi_at_gain(pi_ref: float, gain_ref: float, gain: float) -> float:
    """The swap pi length at ``gain`` when it is pi_ref at gain_ref (rate linear in the gain)."""
    return float(pi_ref) * float(gain_ref) / float(gain)


def chevron_window(center: float, pi: float, *, n_rows: int = 11, span_rates: float = 6.0, n_lengths: int = 50,
                   periods: float = 1.5, start: float = 0.02) -> dict:
    """The chevron window (module doc): sweep_start, sweep_stop, sweep_npts (MHz) and start, step, expts (us)."""
    rabi = 1.0 / (2.0 * float(pi))
    span = span_rates * rabi
    step = periods * 2.0 * float(pi) / (n_lengths - 1)
    return dict(sweep_start=float(center) - span / 2, sweep_stop=float(center) + span / 2, sweep_npts=int(n_rows),
                start=float(start), step=float(step), expts=int(n_lengths))


def swap_rabi_window(pi: float, *, n: int = 60, span_pi: float = 3.0, start: float = 0.02) -> dict:
    """The swap length Rabi window (module doc): start, step, expts (us)."""
    return dict(start=float(start), step=float(span_pi) * float(pi) / (n - 1), expts=int(n))


def floquet_gain(swap_gain: float, swap_pi: float, pi_frac: int, length: float, ramp_sigma: float) -> float:
    """The Floquet pulse gain that turns pi / pi_frac per pulse (module doc)."""
    return float(swap_gain) * float(swap_pi) / (int(pi_frac) * (float(length) + RAMP_FACTOR * float(ramp_sigma)))


def floquet_freq(f_weak: float, g_weak: float, f_swap: float, g_swap: float, g_floquet: float) -> float:
    """The swap frequency at the Floquet gain from the shift model through the weak line and the swap (module doc)."""
    return swap_freq_at_gain([(g_weak, f_weak), (g_swap, f_swap)], g_floquet)
