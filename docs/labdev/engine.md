Status: current (2026-12-11). How the BF5 labdev engine is set up to run this repository's jobs.

# The BF5 labdev engine

Dave (2026-12-11): the engine runs on the BF5 agent's computer, DESKTOP-GONKTN3 (192.168.137.25; not pippin); the goal is
the whole system on labdev, after which it stays there. On that PC multimode runs from a pixi env
(`D:\python\multimode_expts\.pixi\envs\default`), and there is no other usable Python 3.12: labdev's host installer
brings the engine's own. Until then the multimode worker (`main`, `C:\python\multimode_expts`) keeps the board on the v1 image.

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
  step (`autocal.<step>`), values written back after each step's run; it stops at the first failed check (job done,
  not ok, `error` names the step):
  `labdev submit bf5 mmlab.autocal:autocal --wait ladder=readout,qubit`,
  `... steps=qubit.ge_spec,qubit.ge_ramsey`, `... ladder=qubit start_at=qubit.ge_amprabi stop_at=qubit.t1_ge`,
  `... overrides='{"*": {"reps": 50}}'` (merged over the steps' arguments). Same function: `mmlab.jobs:autocal`.
