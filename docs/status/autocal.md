# Where things stand: automated calibration on labdev

**Last updated: 2026-12-14 morning** (guan with Claude, Alienware; night run 12-13 22:46 → 12-14 morning). Theme: autocal on labdev / tProc v2, bf5. Branch `labdev-autocal-night`. The v1 autocal state (10-20, worker on `main`) is in git history of this file; v1 design: `docs/autocal.md`.

**Goal:** a minimally supervised autocalibration on labdev. Run real calibrations node by node, read every failure as a finding about the procedure, and change the procedure until a full bias point needs no hand steps.

Records: physics and job results go to the labdev notebook `bf5` (night run: session `guan-autocal-040`, entries N20261213-6865c5 … N20261214-*). This file holds the code state, the job plan and the procedure findings. Full record of the 12-11 to 12-13 bring-up: `docs/log/2026-12-13_labdev-autocal-bringup-record.md`; handoff laptop → Alienware: `docs/log/2026-12-13_labdev-0.40mA-handoff.md`.

## Code state

- `mmlab/autocal.py`: the v1 autocal graph on the v2 ports. Phases readout, qubit, ladder, manipulate, storage, storage_rabi (on request), floquet, acceptance. Since 2026-12-17 the readout and qubit phases are node graphs on the new core (`mmlab/calib`, `docs/labdev/nodes.md`): `mmlab.autocal` runs them first in the job through `mmlab.calib.run`, on a configuration with native keys only. `storage_mode` takes a list. Runs through `experiments.autocal.supervise` (recoveries, skip a mode, max 3 tries per step).
- **Storage graph (e308d05, c1492cc, 25bfb5e):** spec (seed only) → coarse chevron at the stored gain (11 freqs × 50 lengths, rate fit to the generalized Rabi hyperbola) → length Rabi at f0 → EA freq coarse / gain / freq fine / gain fine (24 pulses) / freq fine2 → convergence (gain 1 %, freq 1.5 kHz). `phases(chevron=False)` keeps the old graph.
- Write checks: `swap_rabi` (starts high, ≥ 6 points per period), `ea_baseline` (product median < 0.5) on the coarse frequency and the coarse gain scans, chevron fit checks. `widen()` keeps a gain scan inside [0, GAIN_MAX] (5613313).
- **Storage estimators on the fitting contract (stream I, 12-18, `docs/log/2026-12-18_storage-fits.md`):** the storage, Floquet and acceptance checks are adapters on `fitting/chevron.py` (`STORAGE_FIT`, `AUTOCAL_STORAGE`), `fitting/storage.py`, `fitting/walk.py`; same decisions as before on all 419 stored runs. Finding 17 fixed (the fallback needs a symmetric pattern); finding 4: an edge chevron with a good rate fit moves its window and repeats once; seed rules for findings 5, 12, 14, 15, 16 in `theory/storage_seeds.py` (not yet wired: stream J nodes).
- Step figures can have several panels; EA figures show the raw row heat map above the product fit.
- Tests: separate venv `~/.venvs/labdev-mm`: `tests/labdev` + `tests/test_autocal*.py` (585 passed, 9 skipped at 5613313). The repo uv-env tests were not run for these changes.

## Bias points (config branches on bf5)

| branch | coupler | state |
|---|---|---|
| `flux-0.15mA` | 0.00015 A | full graph done 12-11/12, acceptance passed twice. Kerr too large (~−50 kHz). |
| `flux-0.45mA` | 0.00045 A | Kerr ~−2.5 kHz. Only S1–S3 swap; S4–S7 failed. Stopped. |
| `flux-0.40mA` | 0.0004 A | **current.** Kerr ~−3.5 kHz. Ladder to \|3> done (rung 2 c2e3v 12-14). Storage S1–S5 converged, S6 at low gain (slow), S7 frequency + π only. Floquet not calibrated. |

## 0.40 mA storage table after the night (flux-0.40mA)

Measured values; jobs in the notebook. "conv" = convergence check passed.

| mode | freq (MHz) | gain | π (µs) | job | note |
|---|---|---|---|---|---|
| S1 | 351.2191 | 4079 | 1.545 | cjkq6 | conv (2nd round). Old EA value was 0.32 MHz off. |
| S2 | 522.9188 | 3916 | 1.638 | c886z | conv (1st round). |
| S3 | 698.9108 | 5917 | 1.131 | c2c85 | conv at the edge twice (cr6jn, c2c85: 0.6 kHz / 0.5 % apart); EA rows with ≥ 12 pulses lose contrast. |
| S4 | 878.8123 | 9686 | 1.682 | c33z4 | conv; repeat of c4894 after 5 h: −0.3 kHz, +0.27 % gain. Old EA value 879.12 was 0.31 MHz off. |
| S5 | 1055.0160 | 8521 | 2.488 | c92j8 | conv. Old graph wrote a noise frequency. |
| S6 | 1247.4218 | 2987 | 7.406 | c7mqr, cgb5v | low gain (slow swap). Clean full swap; EA missed conv by 0.4 kHz. At 7336 the chevron failed (cdk79), likely a window below the gain-shifted swap. |
| S7 | 1425.6196 | 9159 | 2.091 | c7e3c | chevron + Rabi clean; EA gain failed (plateau), gain set back to the Rabi value. Old seed 1447.78 was 22 MHz off. |

## Job plan at 0.40 mA (next)

1. Floquet: needs a locate step or a known-good start (finding 14). Ask guan before more Floquet device time.
2. Acceptance after Floquet.
3. S6 at a normal gain: place the chevron window from the shift model (finding 15), e.g. gain 6000 near 1248.9 MHz.
4. S7: EA gain with the baseline check (25bfb5e); if it plateaus again, test the L6 candidate (2D freq × gain).

## Procedure findings (what to fix for minimal supervision)

1. **EA gain scan is ambiguous.** An even number of pulses returns the photon both for "no swap" and for "π swap". Without a clear π peak in the window it fits noise or an edge. *Fixed for storage:* the chevron and the length Rabi now find f0 and π first, EA only refines; the coarse scans need a low product baseline.
2. **Swap frequency moves with gain** (L6). Still a candidate cause of the S7 gain plateau (c7e3c).
3. **Default sideband EA fails at weak bias points** (rows lose contrast from N ≈ 7). Short EA (N 1–8, 300 reps) works for f0-g1, f1-g2 and f2-g3.
4. **f0-g1 qspec reads ~3.5 MHz above the chevron.** For f2-g3 at 0.40 mA the qspec locked on a wrong feature 4.6 MHz away (c2e3v); the chevron (best row one row from the edge), EA and the final length Rabi recovered. Fix direction: a chevron best row must be ≥ 2 rows from each end, else move the window.
5. **Storage seeds across bias:** swaps are f_S − f_M1. The M1-Sn − M2-Sn offset (174–176 MHz) is steady across modes and found S7 (predicted 1425.7, measured 1425.94). A seed rule should be in code.
6. **gain_to_alpha changed ×1.39 v1 → v2** at 0.15 mA. Cause not known.
7. **Kerr:** cavity-Ramsey global Fock fit (overseer's `labdev-guan/kerr-pilot`). Not yet an autocal step. 12-13: M1 Kerr set on all three branches (−0.0508 / −0.00354 / −0.00252 MHz).
8. **Weak fits pass and are written.** *Partly fixed:* storage writes now need the shape checks above. The ladder and Floquet nodes still pass on R² / SNR only.
9. **Retries had no budget.** *Fixed:* max 3 tries per step (S6 cj9r8 took 1 h 40 min before).
10. **The spectroscopy line is only a seed.** Offset from the swap resonance at the working gain: S2 +0.36, S4 −0.15, S1 +0.01 MHz. The chevron span (1.2 MHz) covers it.
11. **The 12-pulse fine gain scan cannot resolve below ~1 %** (peak ~7 % wide fills the ±5 % window; S1/S2 failed "width out of range"). *Fixed:* 24 pulses in the fine gain scan; tolerance 1 % (a 1 % gain error = 2.5e-4 population error, model number). The coarse-to-fine step is a steady +1.2 % (S1), so the first convergence check can fail once.
12. **The 3 µs length Rabi window is short for slow swaps** (S5 π 2.49 µs: 0.6 period; EA then moved the gain −5 %). Fix direction: Rabi window from the chevron π (e.g. 2 π).
13. **Big seed errors need the change limit.** The spec change limit (6 MHz) refused S7 (−21.8) and the S6 low-gain fit (−13.3): correct, but then a hand seed write is needed. Fix direction: a seed rule (finding 5) instead of a larger limit.
14. **Floquet cannot start at a new bias.** Seeds from storage + 0.15 mA offsets, gain scaled by the coupling change: no product peak in a 0.8 MHz frequency scan for S1–S5 (ch66y), nor in a wide S4 gain scan (c2rva). Dips in the N = 1 row near the storage resonances suggest too much rotation. The Floquet graph needs a locate step (a Floquet chevron, or the storage pulse at Floquet gain) before EA.
15. **Gain-dependent feature near M1-S6 at 0.40 mA.** A strong feature moves 1231 → 1233 → ~1243 MHz for spec gain 300 → 1000 → 3000 and widens. The S6 swap itself: 1247.067 MHz / π 14.71 µs at gain 1500, 1247.425 / 7.41 µs at 3000 (rate linear in gain; shift +0.36 MHz, ~gain² gives ~1249.8 MHz at 7336). Fix direction: a seed rule for the swap frequency at the working gain (shift model), so the chevron window follows the gain.
16. **The chevron span must scale with the swap rate.** 1.2 MHz with 11 rows is too coarse for a 33–70 kHz swap (S6: 2 rows oscillate). Fix direction: span ~ 6 Ω/2π from a first estimate (π from the old row, gain ratio).
17. **The symmetry fallback of the coarse EA frequency step passes poor fits** (S6 cgb5v: R² 0.16, product median 0.486). It gave the right value here, but it should need a minimum fit quality too.
18. **The storage graph repeats.** S4 after 5 h: 0.3 kHz, 0.27 % gain, 0.3 % π; S3 after 4.5 h: 0.6 kHz, 0.5 % gain. Each storage mode takes ~30 min (45 min with a retry round).

## Tooling notes

- `labdev submit --wait` can drop the connection while the job runs: poll `jobs.status` with `labdev sql` instead. PowerShell breaks SQL quotes: drive the CLI from a small Python script (subprocess with a list of args).
- The labdev Python is the venv above, not the repo's uv env.
- Local driver (not in the repo) on the Alienware: `C:\Users\cnhaj\labdev-device\chain.py` (submit a JSON list one at a time; `csv_edit` steps between jobs; `after-chain` start), `tools/review_job.py`, `tools/plot_job.py` (overview figure from run data; the labdev figure URL needs a browser session).
