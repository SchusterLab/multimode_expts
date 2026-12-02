# 2026-11-18/19: Hamiltonian tomography session (Claude, for guan)

Code record only. Physics and device numbers: vault `Lab/guan/HamTomo/2026/11/2026-11-18.md`
and `2026-11-19.md` (day summary at the end of the 11-19 file).

## What was done

- New script `measurement_notebooks/guan/20261118_ham_tomo_n1.py` (cells 1-20). It runs the MBR
  tomography path of the redesign (`MBRCalibrationSetExperiment`, `MBROrthogonalityExperiment`,
  `MBRHamTomoExperiment`) on the device for the first time at q > 0, for N = 1 and N = 2 over
  M1, S1, S2, S4, S5, and for the M1-S1 dimer. It also runs the sequential heralded walk classes and
  `MBRTimeTraceExperiment` with `spectroscopy_final_occupations` different from the initial occupation.
- `mbr_campaign.smoke()` passed on the mock for swap_stors [1, 2, 4, 5] with sync_cycles 2. The
  acquisition path had no errors on the device (about 130 jobs).
- Offline analysis scripts are in `.cache/kernel_exec/n2_*.py` and `dimer_*.py` (not in git).

## Code findings

- No bug found in `MBRHamTomoExperiment`. `analyze_shared_step` takes the N = 1 theory from the
  saved couplings of the swap modes only (checked: `mbr_saved.saved_parameters`).
- Module gaps are listed in the last markdown cell of the script: walk theory overlay, Kerr fit
  with loss, GEVP per depth, `plan_depths` for any q list, theory for N >= 2 in
  `analyze_shared_step`, set-point settings (sync cycles), a `job_id` on the returned experiment.

## Tooling findings (tools/kernel_exec.py, agent side)

- When the shell call that waits for `run` is moved to the background by the agent harness, its
  result can be lost while the cell has finished in the kernel. On 11-18 this left the device idle
  for about 6 h. Use `--no-wait` and watch the log file
  (`.cache/kernel_exec/<kernel>.log`) for the cell's own print lines instead.
- `run --no-wait` on a busy kernel does not queue: it exits with code 3. `run --code/--file` with a
  timeout on a busy kernel prints "waits in its queue" and times out; the code can still run later.
  It is not clear from the output which of the two happened.
