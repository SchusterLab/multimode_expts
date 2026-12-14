# Where things stand: automated calibration on labdev

**Last updated: 2026-12-13 evening** (guan with Claude, Alienware). Theme: autocal on labdev / tProc v2, bf5. Branch `labdev-autocal-night`. The v1 autocal state (10-20, worker on `main`) is in git history of this file; v1 design: `docs/autocal.md`.

**Goal:** a minimally supervised autocalibration on labdev. Run real calibrations node by node, read every failure as a finding about the procedure, and change the procedure until a full bias point needs no hand steps.

Records: physics and job results go to the labdev notebook `bf5`. This file holds the code state, the job plan and the procedure findings. Full record of the 12-11 to 12-13 bring-up: `docs/log/2026-12-13_labdev-autocal-bringup-record.md`; handoff laptop → Alienware: `docs/log/2026-12-13_labdev-0.40mA-handoff.md`.

## Code state

- `mmlab/autocal.py`: the v1 autocal graph on the v2 ports. Phases readout, qubit, ladder, manipulate, storage, storage_rabi (on request), floquet, acceptance. `storage_mode` takes a list. Runs through `experiments.autocal.supervise` (recoveries, skip a mode).
- `ea_product` in `experiments/autocal/_util.py` drops an isolated first-point spike in EA scans (v2 artefact, 950fcdd).
- `storage_rabi` phase (1ca67d2): swap length Rabi at the stored gain; saves pi / h_pi only on a good fit.
- Tests: separate venv `~/.venvs/labdev-mm`: `tests/labdev` + `tests/test_autocal*.py`.

## Bias points (config branches on bf5)

| branch | coupler | state |
|---|---|---|
| `flux-0.15mA` | 0.00015 A | full graph done 12-11/12, acceptance passed twice. Kerr too large (~−50 kHz). |
| `flux-0.45mA` | 0.00045 A | Kerr ~−2 kHz. Only S1–S3 swap; S4–S7 failed. Stopped. |
| `flux-0.40mA` | 0.0004 A | **current.** Kerr ~−4 kHz. Ladder rungs 0, 1, f1-g2, manipulate done. Rung 2 not done. Storage in progress. |

## Job plan at 0.40 mA (now)

1. Storage per mode, one job each (`ladder=storage steps=storage.M1-S<m>.* storage_mode=<m>`, overrides `{"storage.*.spec": {"gain": 3000, "reps": 400}, "storage.M1-S<m>.ea_*": {"reps": 300}}`). Done 12-13 (ct2nx cgr6j ccz4q c9ced cf5hb cj9r8 cw5ky): frequencies good for S1–S4, S6 weak, S5 noise, S7 no spec line at gain 3000. EA gain calibrated only for S4 (9587) and S6 (7336, weak).
2. Length Rabi (`ladder=storage_rabi storage_mode=<m>`) on each mode. Usable = clean oscillation in the raw curve. Running 12-13 evening: S4, S1, S2, S3, S6 at stored values, S5 at the spec line 1055.097 (override). S7 needs a spec at higher gain first.
3. Any 4 usable modes → Floquet (`floquet.M1-*`, `floquet.phase_coarse.*`, `floquet.phase_fine.*`) → acceptance.
4. If swaps are bad at 0.40 mA: lower the bias a little (Kerr up to ~5 kHz accepted). Ask guan first.

## Procedure findings (what to fix for minimal supervision)

1. **EA gain scan is ambiguous.** An even number of pulses returns the photon both for "no swap" and for "π swap". Without a clear π peak in the window it fits noise or an edge. Fix direction: use a swap length Rabi (or a short-N odd/even pair) to find the π time first, then EA only to refine.
2. **Swap frequency moves with gain** (L6, all modes; df/(dg/g) ~1.2–1.4 MHz at 0.15 mA). A 1D gain scan at fixed frequency goes off resonance; the convergence check then fails (S5, S6). Fix direction: a 2D frequency × gain (or × length) step, or alternate freq/gain with a looser joint tolerance.
3. **Default sideband EA fails at weak bias points** (rows lose contrast from N ≈ 7). Short EA (N 1–8, 300 reps) works for f0-g1 and f1-g2. Fix direction: choose N range from the measured contrast decay.
4. **f0-g1 qspec reads ~3.5 MHz above the chevron** (probe power / Stark shift). The chevron is the trusted value; qspec only seeds.
5. **Storage seeds across bias:** swaps are f_S − f_M1, so when M1 moves by Δ the swaps move by −Δ. One wrong-sign seed cost three jobs at 0.45 mA. A seed rule from f_M1 should be in code.
6. **gain_to_alpha changed ×1.39 v1 → v2** at 0.15 mA (clean fit; accepted by hand). Cause not known (GAUSS_BUG 1.34× is a candidate).
7. **Kerr:** the ladder estimate K = Δge + Δef − Δsb was wrong by ~30 kHz at 0.45 mA. The cavity-Ramsey global Fock fit is the method (scratch `kerrfit.py`; the overseer's `labdev-guan/kerr-pilot` puts it in `theory/` + `fitting/`). It is not yet an autocal step. 12-13: `mm.hardware.device.manipulate.kerr` M1 set from it on all three branches (−0.0508 / −0.00354 / −0.00252 MHz).
8. **Weak fits pass and are written.** At 0.40 mA `storage.M1-S5.ea_freq_coarse` passed on retries with R² 0.14 and 0.33 (SNR 1.6, 2.2) and wrote a noise frequency 1.2 MHz above the spec line (cf5hb). The pass rule needs an R² / SNR floor on every step that writes.
9. **Retries have no time budget.** `storage.M1-S6.ea_freq_fine` tried 6 times; the job took 1 h 40 min (cj9r8). Fix direction: a time or try budget per step, then stop the mode and go on.

## Tooling notes

- `labdev submit --wait` can drop the connection while the job runs: poll `jobs.status` with `labdev sql` instead. PowerShell breaks SQL quotes: drive the CLI from a small Python script (subprocess with a list of args).
- The labdev Python is the venv above, not the repo's uv env.
