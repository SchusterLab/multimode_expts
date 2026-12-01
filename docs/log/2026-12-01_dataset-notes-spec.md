# 2026-12-01: AGP data set inventory and the data set notes spec

guan with Claude, branch `theory`.

## Done

- Inventory of the AGP scans that `analysis_notebooks/datasets/agp_scans.yaml` does not list:
  `analysis_notebooks/guan/agp/dataset_inventory.md`. There are 23 scans from 11-12 to 11-21, in
  `261111AGPlowKerr`, `agp_disorder_ensemble` and `agp_sequential_disorder_ensemble` on pippin.
  The bias of each scan comes from the hardware config versions in its job files
  (`yoko_coupler.current`). The labels come from jonginn's notes in the vault.
- Spec `docs/dataset_notes.md` (draft): one vault note per data set, written as a stub by
  `save()`, read by `load_scan(key)`, with a Bases table.

## Found

- `agp_scans.yaml` was not designed as a registry. It came with the load and compare helpers on
  11-03 (`2192e1e`) and copied `mbr_datasets.yaml`. It stopped at 11-07 because nobody had the
  job of registering new scans, and because jonginn's commits are on `main`.
- The scan names give the wrong bias: `at_25e-3mA` is 0.25 mA and `at_45e-3mA` is 0.45 mA, by
  the configs.
- `list_scans` finds only `CentralBosonAGPDisorderScan`. The ensemble scan classes are only on
  `main`. Their manifests list the child files by bare file name; `data_paths.locate` does not
  resolve these, so the inventory script read them from the manifest's folder.
- `MULTIMODE_VAULT_ROOT` is in `.env.example`, but no code reads it. The station uses
  `data_management.vault_root` from the hardware config.

## Decisions

- guan: the registry should be in the vault (data, not code), with Obsidian Bases. The details
  are open questions in the spec.

## Built (later the same day)

guan answered the six open questions of the spec (recorded in it). Then, on `theory`:

- `experiments/vault_datasets.py`: `vault_root()` (`MULTIMODE_VAULT_ROOT`), `dataset_notes`,
  `find_note`, `dataset`, `manifest_path`, `link_key`; `manifest_properties` (manifest, child
  manifests, first and last job files); `make_note` (never changes a note that exists, also not
  one found by an alias), `refresh_note` (keeps the body and `HUMAN_PROPERTIES`; adds the save
  name to `aliases` after a rename), `check`.
- `experiments/qsim/agp.py`: `vault_properties(parameters, first_job)`,
  `VAULT_PROPERTY_CLASSES` (so the ensemble classes on `main` get their properties here too),
  and `CentralBosonAGPDisorderScan.vault_dataset` and `.vault_properties`.
- `tools/dataset_notes.py`: `make`, `refresh`, `check`.
- `tests/test_vault_datasets.py`: 13 synthetic tests on a saved fake scan and a temp vault.
  Mutation check: with the "exists" test in `make_note` removed, 2 tests fail.
- Dry run on 8 real manifests (slab and pippin), notes written to a temp folder only: bias,
  configs, day notes, directions, patterns and herald are right. About 2-7 s per note over SMB.

Found: the ensemble pilot `n3_direction0_seed20261116` is heralded and has 500 patterns; the
inventory said it was not heralded (fixed). The October scans (`s7_fine` etc.) have no day
notes: the first AGP day file in the vault is from 10-21.

Not done: the notes in the real vault, the switch of `load_scan` to the notes, the `.base`
file, and the writer in `save()` (on `main`, after jonginn agrees).

## The AGP notes in the vault (later the same day)

guan said to write them. `tools/migrate_agp_dataset_notes_20261201.py` made 34 notes in
`<vault>/Lab/datasets/AGP/` (the folder did not exist before): the 11 keys of `agp_scans.yaml`
(keys unchanged, Purpose = the registry label) and the 23 scans of the inventory (keys = save
names). Status: 26 current, 6 part, 1 superseded (`agp_flow_reanalysis_20261118_series1`), 1
test (the ensemble pilot). `kerr_khz` is 28 or 3 for the scans from 11-12 on, and empty for the
older ones, which have no Kerr record in the registry. Checked: all links resolve, all keys
unique, `check` finds no scan without a note in the five AGP folders.

## `load_scan` reads the notes (later the same day)

guan said to switch. In `experiments/qsim/agp.py`: `SCAN_REGISTRY` is gone;
`registered_scans(statuses=("current",), classes=(SCAN_CLASS,))` reads the notes (23 on
12-01; `label` is the first paragraph of Purpose, from the new `vault_datasets.section`);
`scan_manifest(key)` finds a key or alias through the notes, with any status, and a path as
before. `analysis_notebooks/datasets/agp_scans.yaml` and `dataset_inventory.md` are deleted;
`tools/migrate_agp_dataset_notes_20261201.py` says to check out `8b2ff7d` to run it again.
`agp_remeasure_20261029.py` is pinned to the 11 keys of the registry of 11-10 (`KEYS`), so it
does not load the 23 current scans. The `labbook/q*.py` scripts have their own fixed keys and are
unchanged. The registry test in `tests/test_agp_scans.py` is replaced by a temp-vault test in
`tests/test_vault_datasets.py` (mutation check: without the status filter it fails). 72 AGP tests
pass. Real vault: `registered_scans()` 0.1 s, `load_scan("s7_fine")` 2.7 s.

To know: every machine that loads by key needs `MULTIMODE_VAULT_ROOT` in `.env`; on pippin it is
not set (it is commented out in `.env.example`).

## The Bases table (later the same day)

guan said to make it. `Lab/datasets/datasets.base` (views AGP current, To fill in, Not for use,
This day, All) and `Lab/datasets/AGP.md` (a short guide and three embedded views) are in the
vault. The syntax is from obsidian.md/help/bases (syntax, functions, views). The YAML parses and
every column is a property of the notes. guan checked that the three embedded views render in Obsidian; Obsidian then rewrote the file in its own form (no comment, filters without quotes, `groupBy` without the `note.` prefix). Bases cannot
filter on the note body, and the docs name no YAML key for sorting (see the spec).
