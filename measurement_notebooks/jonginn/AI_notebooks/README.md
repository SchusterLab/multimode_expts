# AI_notebooks (jonginn)

Notebooks that an agent (Claude Code, Codex, ...) runs in jonginn's kernels, for
debugging and iterated measurements. jonginn's own notebooks stay in the other
folders; the agent edits and runs only the files in this folder, unless jonginn
says otherwise.

## Read first

- `AGENTS.md` (repo root): repo rules.
- Before any job on the real device: `docs/running_experiments.md` (how the code and
  the device behave) and `docs/measurement_session_workflow.md` (roles, kernels,
  records, the order of a session).
- Code state of the measurement theme: `docs/status/measurement.md`.

## Kernels

- jonginn's JupyterLab server: **port 2405**, root `C:\python\multimode_expts`,
  Lab settings in `C:\Users\slab\.jupyter\sandboxes\jonginn\`.
- The agent reaches a kernel by its session name with the repo tool:
  ```
  pixi run python tools/kernel_exec.py --port 2405 list
  pixi run python tools/kernel_exec.py --port 2405 start --name jonginn-ai --dir C:/python/multimode_expts/measurement_notebooks/jonginn/AI_notebooks
  pixi run python tools/kernel_exec.py --port 2405 cells --script measurement_notebooks/jonginn/AI_notebooks/mbr_tomography.py
  pixi run python tools/kernel_exec.py --port 2405 run --kernel jonginn-ai --script mbr_tomography.py --cell "9-1"
  pixi run python tools/kernel_exec.py --port 2405 interrupt --kernel jonginn-ai
  ```
  jonginn connects to the same kernel from Lab (or VS Code: Select Kernel ->
  Existing Jupyter Server -> `http://localhost:2405`).
- `kernel_exec.py` needs a **token** in the server's runtime file. A server started
  with `launch_lab.py` has only the shared slab password, and the tool gets 403
  (found 2026-12-01). Start the server as guan does, with `~/bin/nb.ps1`:
  ```
  nb -Name jonginn
  ```
  It runs the server in psmux on jonginn's port (2405, from `launch_lab.py` PORTS)
  with jonginn's Lab sandbox and a fresh token per start; the browser still logs in
  with the shared password. Stop a running 2405 server first (`port_retries=0`).
  The token is in the runtime file only. Never print it or write it to a file.
- VS Code saves only the `.ipynb` (no jupytext pairing), and `kernel_exec.py`
  runs cells from the `.py`. After an edit in VS Code: `pixi run jupytext --sync <file>`.

## Rules for the agent (proposal; jonginn to confirm or edit)

- jonginn chooses what to measure and makes the decisions.
- The agent may, without asking: edit and run the notebooks in this folder; test new
  cells on the mock station first; submit jobs that jonginn asked for, with
  `batch_size` 5 or less; analyze; write `(Claude)` / `(Codex)` notes in the vault.
- The agent asks first before: a new kind of measurement, a change to shared configs,
  editing files outside this folder, a git commit, and anything that runs after a
  deadline jonginn gave.
- Interrupt the kernel first, then cancel queued jobs (a loop submits new ones).

## Records

- Device state and physics results: the vault day file,
  `G:\Shared drives\SLab\Multimode\Lab\Jonginn\<project>\YYYY\MM\YYYY-MM-DD.md`,
  notes start with the author, e.g. `(Claude)`.
- Code changes: `docs/status/*.md` and `docs/log/`, as in `AGENTS.md`.

## Notebooks in this folder

Copied on 2026-12-01 from `../ManybodyRamsey/`; only `experiment_name` was changed
(to `261201_ai_debug`), so the agent's data goes into its own folder.

- `mbr_tomography.py`: Hamiltonian tomography; section 9: tomography over disorder
  realizations, with the zero-disorder check (9-4b) and a deadline (9-5).
- `mbr.py`: phase calibration (StarkCal), spectroscopy, orthogonality.
- `m1_jitter.py` (new, 2026-12-02): repeated M1 Ramsey runs to measure the M1 frequency jitter
  (run-to-run spread for slow jitter, T2* for fast jitter), with an optional M2 control. Built from
  guan's `measurement_notebooks/guan/20261125_m1_monitor.py` cells 6 and 12; uses the current main
  configs. Mock-tested (cells 1-3, and cell 5 on a fake CSV); not yet run on the device.
- `tls_f_hold.py` (new, 2026-12-04): |f,n> hold (`FStateHoldExperiment`, guan's TLS check of
  10-28 and 11-13) at 0.45 mA and 0.35 mA, one job per set point, waits up to 300 us. Mock-tested
  (cells 2-3 on mock stations); not yet run on the device.
- `walk_s2_check.py` (new, 2026-12-09): Fock 1 walks read S2 and S3, and a repeat of the Fock 3
  walk read S2, with the settings of jonginn's JOB-20261209-00001 (0.15 mA). Run on the device:
  JOB-20261209-00005..00007. Analysis and report in the vault, `Jonginn/000000 Separate Lab
  Notebook/AI's oracle/2026-12-09 Walk ...`.

## Open investigation (2026-12-01): N=3 tomography check fails on S2, S5, S6, S7

- Check: `C:\experiments\261130_tomography_revist\assembled_data\MBRHamTomoExperiment_20261201_dis_n3_w60_check.yaml`
  (jobs JOB-20261201-00143..00247; M_0 1000 reps, M_10 and M_20 500 reps; calibration
  `MBRCalibrationSetExperiment_20261201_3photon_calibration_0p25mA_stor_2567_man_1.yaml`).
- Measured: levels vs the zero-detuning model RMS 11.3 kHz (Guan's working N=3 set on
  S4-S7, 11-22/23: 2.7 kHz); recurrence/semigroup residual 0.49 / 1.08 (Guan 0.29 / 0.60);
  |lambda| 0.70-0.93 (Guan mostly 0.9-1.03); GEVP q=10 and q=20 levels differ by about
  8 kHz on average.
- Measured: the summed return over decoders falls with q as in Guan's set (median 0.98 /
  0.88 at q = 10 / 20), so not a general loss; but for some encoders it rises above 1 at
  q=10 (90th percentile 1.29, Guan 1.05).
- Measured: the worst |M_0 ii| are the states with photons in both S2 and S5:
  (1,1,1,0,0) 0.47, (0,2,1,0,0) 0.48, (0,1,1,0,1) 0.52.
- Not tested: (a) StarkCal drift after 12:42 (about 1 deg/cycle is enough for 10 kHz);
  (b) leakage out of the 35-state basis that comes back (not a fixed SPAM map);
  (c) an S2-specific problem, e.g. a sideband shift when S2 and S5 are both occupied.
- Next tests: repeat the StarkCal for about 6 states (single-mode and S2+S5 states) and
  compare with the 12:42 values (~30 min); then, if needed, the same check on S4-S7.

## mbr_n3_demo_0p15mA.py (2026-12-09)

- N=3 MBR Hamiltonian tomography demo at coupler 0.15 mA (not changed), modes [2, 3, 5, 7],
  configs HW-20261208-00110, MP-20260121-00001, M1-20261208-00112, FL-20261208-00250.
- A short form of `mbr_n3_calibrate_and_check.py` part 2, sized to end before 05:50:
  StarkCal over cycle pairs 0-32 at 300 reps; q = 0, 6, 12 (s = 10 aliases at
  K/2pi = -46 kHz); M_q reps set from the time left. Saves after each stage; `RESUME`
  in cell 1 loads saved stages after a crash.
- Run as a script through the queue (the 2405 kernels cannot be reached from the agent).
  Report: Obsidian `Jonginn/000000 Separate Lab Notebook/AI's oracle/`.

## s2_excess_vs_n.py (2026-12-09)

- Fock 2 in M1, read S2, S3, S5, S7 at cycles 0-9 (JOB-20261209-00013..00016), settings of
  JOB-20261209-00001 otherwise; coupler 0.15 mA.
- Measured, cycles 0-2: S2 reads 0.00 / 0.18 / 0.43 for Fock 1 / 2 / 3 in M1 (S3, S5, S7:
  0.06-0.12 at Fock 2, 0.14-0.17 at Fock 3). Zero at n=1 and faster than n: a
  photon-number-dependent detuning of the readout swap, not a fixed swap error.
- Next test (not run): scan the M1-S2 swap frequency with Fock 2 in M1.
