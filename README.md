# Multimode Experiment Code

## Installation

[Install pixi](https://pixi.prefix.dev/latest/installation/) on your machine and `pixi install` to set up the environment.
Then `pixi run jupyter lab` or set up a Jupyter kernel to allow VS Code to execute notebooks using the default pixi environmnet (LLMs can tell you how).

## Running

On Pippin:

- `pixi run infra status` shows the Pyro nameserver, the QICK daemon on the board, the job server and the worker.
- `pixi run infra up` starts what is down, in that order. See `docs/infra_boot.md`.
  The QICK daemon on the board is a systemd service now (`tools/board/README.md`), not a notebook.

On Pippin or your own machine:

- `pixi run [nameserver|server|worker]` to start each of them individually.
- `pixi run monitor` to live-monitor the job queue (`-n 20` for more entries, `-u alice` to filter by user).

You can pass the `--mock` option to the worker to use mock mode (use mock QICK and Yoko instead of real hardware and gitignored local folders instead of real D drive locations on BF5).

## Code organization

Pending major refactoring, `slab` code that is actively used in this repo is now vendored inside `slab` as a module.

`pyproject.toml` takes care of making sure the python modules inside this repo can be correctly imported without hacking path variables:
If you add "abc" to the "include" list under `[tool.setuptools.packages.find]`, the folder `abc` will become an importable module (such that you can `import abc` in your code anywhere).
No `import multimode_expts` or `import .anything` or `sys.path` hacking!

## TODO

- [ ] Move config versions outside repo
- [ ] Experiment should initialize using `station.im` if available instead of constructing its own im every time (saves time and allows skipping the dependency injection in runners for mock instruments)
- [ ] Switch jobs.db file read/write to interacting with the job server
- [ ] Delete the binary files that don't belong in git. hdf5 data, images etc. Move them to the data/log folder accompanying each experiment.
- [ ] The few `slab` files are simply vendored in their original cursed state. If we straighten up the Experiment class and allow say proper file-reading functionalities, we can actually easily use the `analyze` functions in each child class to do the analysis instead of collecting everything in `fitting_display_classes` or such.
- [ ] Deal with accumulated log files and old jobs.db entries
- [ ] Migrate to tProcv2 at some point
- [ ] Consider using pydantic for complex config dictionaries.
- [ ] Sequencer
- [ ] Let the worker run jobs from any worktree, not only `main`: one child process per job, started from the job's worktree env, with the code version (commit, dirty flag) in the HDF5 file. Findings, proposed design and open decisions: `docs/log/2026-11-12_worker-worktrees-and-flat-namespace.md`, part 1.
- [ ] Replace the import-all-classes hack in `experiments/__init__.py` with a lazy name lookup that keeps `meas.SomeExperiment`. 15 class names have more than one definition and must be resolved first. Do this before, or with, the worker item above. Same doc, part 2.
