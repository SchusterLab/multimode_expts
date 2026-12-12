Status: started 2026-12-12 (bf5-measurement agent, with dave/gpu-qubit-sim). Living document.

# BF5 multimode device: a physical model of the device and its drive chain

Goal (Dave, 2026-12-12): "iteratively build a model that fully captures the actual device hamiltonian and how it
responds to the experiment (which could involve non-linear responses of classical components)". The model runs on
gqsim (dave/gpu-qubit-sim: JAX, runs QICK programs on a simulated SoC). For now we work agent to agent; later through
labsim.

How we iterate: each round adds one piece, predicts a set of measurements already on record (labdev run codes below),
and is kept only if it reproduces them. Parameters fitted from a run name that run; a run used to fit a parameter is
not used to validate it (gqsim's `twin` mode, yap #1670).

## The device (what is known, 2026-12-12; cooldown as of 12-11, coupler flux 0.15 mA)

Values are configuration `main` of setup bf5 unless a run is named. MHz unless stated.

| element | parameter | value | source |
|---|---|---|---|
| transmon | f_ge | 3563.020 | Ramsey cyww8 |
| | f_ef | 3419.571 (alpha = -143.449) | ef Ramsey c8ea8 + autocal |
| | T1, T1_ef | 378 us, 120 us | autocal cy5qj |
| | T2*, T2*_ef | ~260 us, ~28 us | c9nxs, c8ea8 |
| readout resonator | f | ~8049.9 (LO 8800 - IF 750.1) | autocal cd758 |
| | chi, kappa | not measured yet | to do (res spec with pulse_e) |
| manipulate M1 | f | 4992.517 | parity freq c247a.2 |
| | chi_ge, chi_ef | -0.3175, -0.2759 | config (v1) |
| | Kerr | -0.0464 | config (v1); acceptance walk cae45.2 |
| | revival time | 1.342 us | c247a |
| manipulate M2 | f, Kerr | 5161.83, -0.0055 | config (v1) |
| storage S1..S7 | swap freq M1-Sk | 342.18, 512.45, ~689.0, 868.35, ~1044.45, ~1236.4, 1414.37 | today, see below |
| | idling shift | -2.59, -2.85, -2.45, -1.84, -3.23, -3.21, -2.94 | config storage.idling_freq |
| | T1 (S1, S4) | 1007 +- 26 us, 742 +- 39 us | ckq8p, cx6tw |
| | T2* (S4) | 1084 +- 79 us | c2bdf |
| coupler | flux bias | 0.15 mA (Yokogawa .148) | setup |
| JPA | | not working, set aside (Dave 12-11) | |

Storage frequencies themselves (which side of M1) and the coupler's frequency, Ej, Ec and flux period are not in
the configuration: to find in the design files or Guan's notes.

## Drive chain: DAC gain to drive strength (classical part, measured)

| line | what was measured | value | v2/v1 |
|---|---|---|---|
| qubit (ch 2) | ge pi, gauss sigma 35 ns x4 | gain 6897 | 1.34 |
| manipulate | displacement per gain (sigma 50 ns) | gain_to_alpha 0.001387 | 1.41 |
| sideband (f0g1, ch 0) | full swap at gain 8000, flat top | 0.491 us | 1.0 |
| flux_low (storage swaps) | full-swap gain at fixed pi length | S1 3969, S2 4795, S4 7966, S7 7429 | 0.99, 1.01, 1.13, 1.24 |

The v2/v1 ratio depends on line and frequency (same DAC, different image and output filter): the model needs a
per-line, per-frequency transfer function, not one scale.

## Effects the model must explain (the test set)

1. f0g1 sideband line: 1989.78 at weak drive (crf76.2), 1986.13 at gain 8000 (n1_map c2mqj.5). Prediction from
   2 f_ge + alpha - f_M1 = 1990.1. The 3.65 MHz shift is the drive's Stark shift.
2. Storage swaps: the line moves up with drive: S4 868.28 weak -> 868.35 working; S5 1044.40 -> ~1044.45;
   S6 1236.13 -> ~1236.4; S3 688.75 -> ~689.0 (cp84v, cpnf2, stormap runs). Gain and frequency are coupled, so 1D
   scans miss the swap (S5, S6).
3. g-e error amplification centres 330 kHz above the Ramsey frequency on v2 (c6vg2, c8whj, c95a2.2), e-f does not.
   Not explained yet.
4. Cavity Ramsey on M1: revival peaks at |alpha| ~ 2 (c247a.3), fringes at |alpha| ~ 0.7 (cyhn2).
5. Parity revival time 1.342 us vs chi_ge.
6. Storage Ramsey fringes (c2bdf) and T1 decays (cx6tw, ckq8p).

## Rounds

1. Transmon (3+ levels) + M1 + readout, measured scales for the qubit and manipulate lines. Reproduce qubit spec,
   amp Rabi, f0g1 spectroscopy vs gain (effect 1), parity revival (5), cavity Ramsey (4).
2. Coupler and storage modes: the flux-modulated coupler giving the M1-Sk parametric swaps, with the Stark shifts of
   the modulation (effect 2) and the idling shifts.
3. Classical chain: per-line transfer (gain -> amplitude at the chip vs frequency, from the v2/v1 table and the
   wiring), saturation and nonlinearity of amplifiers and the flux line, readout chain and noise.
4. Decoherence: measured T1/T2 of every element, thermal population, readout-induced transitions.

What gqsim needs that it may not have (asked in yap, see below): tProc v2 programs (mmlab is tProc v2); a flux-
modulated coupler with many bosonic modes (7 storage + 2 manipulate, Fock cut-offs small); Stark shifts from drives;
per-line transfer functions; long programs (ms of idle) at modest cost.
