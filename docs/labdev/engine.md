Status: current (2026-12-11). How the BF5 labdev engine is set up to run this repository's jobs.

# The BF5 labdev engine

The engine runs on the measurement PC pippin-meas (pippin, 192.168.137.26), beside the multimode name server and worker
(2026-12-11: it was first installed on the old PC DESKTOP-GONKTN3 by mistake and moved; agent there: dave/bf5-newpc).
labdev's host installer brings the engine's own Python 3.12 under ~/labdev, apart from `C:\python\multimode_expts\.venv`
(the worker's env, qick 0.2.291), which the engine must not use. Install notes from the first PC: the installer needs
uv >= 0.8; `labdev host configure` rewrites host.toml from defaults, so pass all `--extra-requirement`s in one call;
the clock must sync from the subnet gateway 192.168.137.200 (NTP from source port 123 is dropped upstream).
No JPA pump in the setup (its USB cable is on the old PC; Dave: leave it out for now). The GS200 Yokogawas take a
limited number of socket clients: the worker and notebook kernels must leave two free for the engine.

## Environment

labdev runs a job in the engine's own environment, from a clean checkout of the submitted commit. So the engine's venv
needs labdev's `requirements.txt` and this repository's `requirements-labdev.txt`. It is not this repository's uv
environment (pixi on the BF5 PC, uv elsewhere): the engine needs qick 0.2.450 (tProc v2); that env follows the board's v1/v2 slot.

```
python3.12 -m venv C:\labdev\bf5-venv            # or wherever labdev's host installer puts it
C:\labdev\bf5-venv\Scripts\pip install -r <labdev>\requirements.txt -r <multimode_expts>\requirements-labdev.txt
```

Tested together (Linux, Python 3.12, 2026-12-11): qick 0.2.450, numpy 1.26.4, scipy 1.17.1, h5py 3.16.0,
matplotlib 3.11.2, lmfit 1.3.4, qutip 5.3.1, cvxpy 1.6.7, Pyro4 4.82, PyVISA 1.16.2, SQLAlchemy 2.1.10,
pydantic 2.14.4. (pandas 3.0.6 and tabulate 0.10.0 also worked, outside pyproject's bounds.)

## Setup description

labdev branch `bf5`, `devices/bf5.yaml` (seed; `config import bf5` with the output of
`python -m mmlab.seed --physical devices/bf5.yaml` puts it and the calibrated values in the store). It lists the QICK
board over Pyro (nameserver 192.168.137.26:9090, `Qick101`), the fridge (fleet monitor), the two Yokogawa GS200 and the
JPA pump, and `job_repos: [SchusterLab/multimode_expts]`.

## Before the first job on the board

- The board must be on the v2 image: `mmlab.station` refuses a v1 board and never loads firmware.
- The worker must not hold the board at the same time (today: Brad's v2 morning slots, `uv run mm-infra board fw v2`
  stops the worker).
- Submit: `labdev submit bf5 mmlab.jobs:run experiment=single_qubit.amplitude_rabi:AmplitudeRabiExperiment expt=...`
  from a checkout of branch `labdev`.
- Autocal ladder (`mmlab/autocal.py`, the steps of `experiments/autocal` on the v2 ports): one job, one labdev run per
  step (`autocal.<step>`), values written back after each step's run. By default it runs through
  `experiments.autocal.supervise` (recovery rules; a storage / Floquet mode with no rule left is skipped, values kept;
  `recover=false` for a plain stop at the first failed check). When it stops, the job is done, not ok, `error` names
  the step. Phases: readout, qubit, ladder, manipulate, storage, floquet, acceptance; `storage_mode=4,5,6,7` sets the
  modes of storage, floquet and acceptance. The 12-10 v1 night plan (124 steps, about 3.2 h by the v1 estimate) is
  `ladder=all ladder_top=3 storage_mode=4,5,6,7`; submit it one phase (or one mode / rung) per job:
  `labdev submit bf5 mmlab.autocal:autocal --wait ladder=readout,qubit`,
  `... steps=qubit.ge_spec,qubit.ge_ramsey`, `... ladder=qubit start_at=qubit.ge_amprabi stop_at=qubit.t1_ge`,
  `... overrides='{"*": {"reps": 50}}'` (merged over the steps' arguments). Same function: `mmlab.jobs:autocal`.

## Engine qick 0.2.450 against the board's v2 qick 0.2.418

The board's v2 side runs qick 0.2.418 (`/home/xilinx/qick-v2`); the engine runs 0.2.450. Over Pyro the program is
compiled on the engine and the board's `QickSoc` executes the calls. Checked offline (2026-12-11) by comparing the two
versions' server-side method signatures with every `soc.*` call the 0.2.450 client makes (qick_asm.py, asm_v2.py):
all exist in 0.2.418 with the same arguments, except `set_mixer_freq(..., fullscale=)` (0.2.450 only), which the
client calls only for generators declared with `mixer_freq` (none in mmlab: the BF5 v2 generators are full-speed
`axis_signal_gen_v6`), and `clear_interrupts` (not called by the client). The 0.2.450 client parses the board's
0.2.418 description (`configs/soccfg_snapshot_v2.json`, which every mmlab test uses). So no board upgrade is needed
to start; the first job on the board is the real test. Upgrading the board's v2 library to 0.2.450 would mean a new
entry in `tools/board/qick_daemon.py` beside the old one (reversible).
