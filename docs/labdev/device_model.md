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
| readout resonator | f (qubit g / e), reflection, low power (G = 100) | 8049.970 / 8049.623 MHz (IF 750.03 / 750.38; RF = 8800 - IF) | crh5c |
| | 2 chi = f_e - f_g; kappa/2pi | -0.347 +- 0.010 MHz (chi/2pi = -0.174); 0.70 +- 0.01 (g), 0.67 +- 0.02 (e) MHz | crh5c |
| | kappa_ext / kappa | 1.11 +- 0.02 (overcoupled; > 1 from a small impedance mismatch, phi = -0.22) | crh5c |
| | g (from chi, Delta = 4487, alpha) ; n_crit | ~154 MHz ; ~210 photons | derived |
| | photons vs readout gain (linear regime) | n ~ 2.2e-4 G^2 (Stark phase / 2 chi; agrees with Gamma_m = 8 chi^2 n / kappa) | cg8vc |
| readout chain | efficiency eta (box window, 1.5 us) | 0.026 +- 0.002; matched filter 0.032 (R = 1.24, ca9mq) | cg8vc + cy65r |
| | added noise n_add ; T_N at 8.05 GHz | 18.7 +- 1.4 photons ; 7.2 +- 0.6 K (matched filter: ~15, ~5.8 K) | same |
| | linearity | linear to G ~ 150-200; at G = 1720 (config) the response is compressed ~5x (SNR 5.4 vs 26.5 linear); compression is on the drive side (qubit Stark shift from an off-resonant readout-line pump saturates, cgc8r) | cmck9, cv8v7, cgc8r |
| manipulate M1 | f | 4992.517 | parity freq c247a.2 |
| | chi_ge, chi_ef | -0.3175, -0.2759 | config (v1) |
| | Kerr | -0.0464 | config (v1); acceptance walk cae45.2 |
| | revival time | 1.342 us | c247a |
| manipulate M2 | f, Kerr | 5161.83, -0.0055 | config (v1) |
| storage S1..S7 | swap freq M1-Sk | 342.18, 512.45, ~689.0, 868.35, ~1044.45, ~1236.4, 1414.37 | today, see below |
| | idling shift | -2.59, -2.85, -2.45, -1.84, -3.23, -3.21, -2.94 | config storage.idling_freq |
| | swap freq at the working drive (12-12) | S1 342.18, S2 512.45, S3 689.174, S4 868.35, S5 1044.929, S6 1236.722, S7 1414.37 | autocal + chevrons cz83v, c9fgh, cyn6y |
| | full-swap gain (pi length fixed) | S1 3969, S2 4795, S3 5055, S4 7966, S5 9001, S6 9220, S7 7429 | ea_gain runs |
| | idle detuning from the swap frame | S1 3.85, S2 3.55, S3 4.43, S4 3.96, S5 4.44, S6 4.49, S7 3.87 MHz (magnitude) | c3vpd (30 ns steps) |
| | T1 | S1 1123+-93, S2 1358+-111, S3 1281+-90, S4 942+-163, S5 1131+-75, S6 1165+-83, S7 339+-47 us | c5tky (one job, 7 modes) |
| | T2* | S1 1035+-182, S2 1075+-101, S3 1417+-210, S5 2063+-391, S6 2022+-453 us; S4, S7 Ramsey not reliable | c3w8f, c4rcd |
| | T2 echo (1 echo) | S4 943+-233, S7 750+-181 us | cn2qe |
| coupler | flux bias | 0.15 mA (Yokogawa .148) | setup |
| JPA | | not working, set aside (Dave 12-11); the chain above is without it | |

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

Readout efficiency method (12-13): the same 1.5 us readout pulse (a) between the pi/2 pulses of a Ramsey, gain swept,
|rho_ge| = exp(-k G^2), and (b) as the single-shot readout, SNR = s G; eta = s^2 / (8 k) (ideal homodyne 1,
quantum-limited phase-preserving 1/2), n_add = (1/eta - 1)/2, T_N = n_add h f / k_B. Code:
mmlab/experiments/single_qubit/readout_efficiency.py, fitting/readout_efficiency.py.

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
7. The storage idle detunings (3.5-4.5 MHz, c3vpd) against v1's storage.idling_freq (-1.8..-3.2 MHz): the swap
   drive's Stark shift of each M1-Sk difference frequency at the v2 gains.
8. Chevrons of S3, S5, S6 (cz83v, c9fgh, cyn6y) and the gain-dependent swap frequency (Stark shift ~ gain^2: the
   scaling predicted the post-gain-change frequencies within 8-29 kHz).
9. Readout: measurement-induced dephasing exp(-1.14e-3 G^2) and Stark phase 7.3e-4 G^2 rad of the 1.5 us pulse
   (cg8vc); SNR = 0.0154 G (box window) to G ~ 150, then saturating to 5.4 at G = 1720 (cy65r, cmck9); g/e traces
   (ca9mq at G = 150, c2z3r at 1720); the qubit Stark shift of a pump 6 MHz off the resonator grows ~G (not G^2)
   from 215 to 430 and is nearly flat above (cgc8r). The drive-side compression (where in the chain: open) is a
   nonlinear classical element the model needs.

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
