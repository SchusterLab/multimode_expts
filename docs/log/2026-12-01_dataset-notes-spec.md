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
