# 2026-11-22: MBR encoder pad for off-diagonal elements (Claude, for guan)

Code record only. Device evidence and results: vault `Lab/guan/HamTomo/2026/11/2026-11-22.md`.
Script: `measurement_notebooks/guan/20261122_ham_tomo_dimer_0p25mA.py`.

## Problem found

Off-diagonal MBR elements (encoder i, decoder j; Hamiltonian tomography, the old D72 jobs) had a
phase like omega_j * L_i. Each Fock state's frame also moves in lab time during the encoder and
decoder, and the decoder of j started at a time set by the encoder length L_i. The decoder
correction (-q * phi_j on the final half-pi) removes only the per-cycle part. No per-state (SPAM)
phase removes omega_j * L_i, so the GEVP of `MBRHamTomoExperiment` fails where the frames of the
states differ. Diagonal jobs (StarkCal, diagonal TimeTrace, MBR spectroscopy) are not affected.

## Change (guan approved the padding approach; branch `hamtomo-pad`)

- `MBRRamseyProgram.body`: optional `encoder_pad_us` (default 0: the program is unchanged), a wait
  before the first qubit half-pi. The program records `encoder_clocks` and `decoder_start_clocks`
  (scheduled tProc clocks: `synci` sums with `loopnz` followed).
- `mbr_campaign.encoder_pads_us(station, campaign, occupations)`: compiles one zero-cycle
  TimeTrace per occupation on the mock station and returns L_max - L_i per occupation. The pads
  depend on the swap dataset and `storage_pulse_wait_us`.
- `tests/test_mbr_encoder_pad.py`: with the pads, the decoder starts at the same clock for every
  N = 1 and N = 2 encoder; a zero pad changes nothing; a negative pad is refused.
- Guan's decision: padding first; a generator phase reset is the alternative (QICK supports it).

## Not changed (module gaps)

- `MBROrthogonalityExperiment` and the assembled TimeTrace sets do not set the pads themselves;
  the script adds `encoder_pad_us` to each job override (`padded_acquire`, cell 12).
- `tests/test_mbr_ham_tomo.py` has 1 failure and 17 errors before and after the change (the same
  set on main and the worktree; the known missing-name failures).

## Ops (2026-11-22)

- The QICK board Pyro server was down from 2026-11-21 08:48. After guan restarted the board, the
  worker had to be restarted too: it builds its station once at start (`job_server/worker.py:205`)
  and keeps the old Pyro address. The worker runs in psmux session `jobs`, pane 0.1 (pane 0.0 is
  the job server); restart with `tmux send-keys -t jobs:0.1 C-c`, then `pixi run worker`.
