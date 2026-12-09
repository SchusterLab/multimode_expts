# Spec: data set notes in the vault

Status: draft, 2026-12-01 (guan + Claude); guan answered the open questions the same day.
Built on `theory` (2026-12-01): the reader, the properties, `make_note`, `refresh_note`, `check`
(`experiments/vault_datasets.py`), the AGP hook and `tools/dataset_notes.py`. The 34 AGP notes are in
the vault (`tools/migrate_agp_dataset_notes_20261201.py`). `load_scan` and `registered_scans` read the notes, and
`agp_scans.yaml` and the inventory are deleted. The `.base` file and `AGP.md` are in the vault. Not built: the writer in `save()` (on `main`). Item 5 of "Questions, answered" waits for jonginn. When it is implemented, it replaces
`analysis_notebooks/datasets/agp_scans.yaml` and `analysis_notebooks/guan/agp/dataset_inventory.md`.
Record: `docs/log/2026-12-01_dataset-notes-spec.md`.

## Why

On 2026-12-01 the AGP registry (`agp_scans.yaml`) had 11 scans, up to 11-07. 23 more scans from
11-12 to 11-21 were on pippin, and nobody had registered them. Three things caused this:

- Registering was a separate manual step, done later, by a different person.
- The registry is in the repo, and the repo has branches. jonginn takes data on `main`, and guan
  analyses on `theory`. A new entry needs a commit and a merge before the other person sees it.
- What a data set is (bias, Kerr, why it was retaken, what replaces it) was only in jonginn's
  lab notebook pages. To label the 23 scans, someone had to read those pages and the hardware
  config versions.

`docs/measurement_session_workflow.md` ("Records") already says that device and physics records
go to the vault and code records go to the repo. A data set label is a physics record. So the
registry moves to the vault, as one note per data set. A data set note is made when the data
set is saved, so it cannot fall behind. Obsidian Bases gives the table view, and links connect
each note to the day notes and lab notebook pages.

## Decisions

- One Markdown note per data set, in the vault. Its frontmatter holds the fields for code and
  tables; its body holds the text for people.
- `AssembledExperiment.save()` writes a stub note for the data set, and never changes a note that
  already exists. A person fills in the purpose and the caveats.
- The code finds data sets by key through the notes: `load_scan(key)` keeps its signature.
- One key is one manifest. To join parts (for example a low-W scan and its high-W addendum), save
  a joined scan with its own manifest, as jonginn did with `herald2_all`. The parts get
  `status: part`. The AGENTS.md default applies: a new file with provenance, no change to the
  old ones.
- Tests do not read the vault. A test that pins real data keeps its manifest paths in the repo.

## Layout

```
<vault_root>/Lab/datasets/
    datasets.base             the table views (see "Bases")
    AGP.md                    project index: a short text and the embedded base
    AGP/
        seq_ens_k28.md        one note per data set; the file name is the key
        0p45mA_herald_m1.md
        ...
```

The key is the file name without `.md`. Obsidian keeps file names unique in a folder, and a rename
in Obsidian updates all the links to the note. An old key goes into `aliases`, which is a native
Obsidian property, so old code and old links still work. The reader raises an error if two notes
have the same key or alias.

## The note

### Frontmatter

All properties are flat: text, number, date, list of text, or link. Bases does not show nested
objects well; a table per W stays in the manifest.

Common properties. The writer fills them from the manifest, the job files and the configs.

| Property | Type | Example | Source |
|---|---|---|---|
| `type` | text | `dataset` | always `dataset`; for filters across folders |
| `project` | text | `AGP` | the station `project`; this is also the folder |
| `status` | text | `new` | writer: `new`; person: see below |
| `superseded_by` | link | `"[[seq_ens_k3]]"` | person |
| `part_of` | link | `"[[0p25mA_s5]]"` | person |
| `class` | text | `CentralBosonAGPDisorderScan` | manifest |
| `manifest` | text | `261111AGPlowKerr/assembled_data/CentralBosonAGPDisorderScan_x.yaml` | relative to the data root, POSIX |
| `user` | text | `jonginn` | station user |
| `created` | date | `2026-11-16` | manifest `created` |
| `dates` | list | `[2026-11-14, 2026-11-15]` | the days of the job IDs |
| `jobs` | number | `255` | count of job IDs, children included |
| `job_first`, `job_last` | text | `JOB-20261114-00379` | job IDs |
| `day_notes` | list of links | `"[[Jonginn/AGP/2026/11/2026-11-14]]"` | one per day in `dates` |
| `hw_configs` | list | `[CFG-HW-20261114-00007]` | config versions of the first and last job |
| `bias_mA` | number | `0.45` | `hw.yoko_coupler.current` in the first job's `config` attribute, in mA |
| `aliases` | list | `[261114_..._herald5]` | writer: the save name, if the key is different |

Project properties. Each assembled class gives these through a new classmethod
`vault_properties(parameters, first_job)`: the manifest parameters, and the first job's
`config`, `config_versions`, `derived_params` and dataset shapes. The tool reads manifests
only, so it needs no class instance. For the AGP classes (`experiments.qsim.agp.vault_properties`;
`VAULT_PROPERTY_CLASSES` names the AGP classes that are only on `main`):

| Property | Type | Example |
|---|---|---|
| `N` | number | `3` |
| `directions` | list | `[M1, S4, S5, S6, S7]` |
| `W_khz` | list | `[0, 20, 30, 40, 55, 65, 80, 100, 120]` |
| `W_max_khz` | number | `120` |
| `cycles_max` | number | `796` |
| `patterns` | number | `1` for one fixed pattern, else the number of patterns (manifest, else the first job's `disorder_detunings_mhz`) |
| `herald` | boolean | `true` when the first job has a `herald*` or `kept_fraction` dataset |
| `g_khz` | number | `20.36`, the median of the first job's `couplings_MHz` |
| `kerr_khz` | number | `28`. The person fills it in (see answer 3) |

`status` values:

| Value | Meaning |
|---|---|
| `new` | made by the writer; nobody has read it yet |
| `current` | use it |
| `part` | its jobs are in a larger data set (`part_of`); use that one |
| `superseded` | a newer data set replaces it (`superseded_by`) |
| `test` | a pilot or a check of the method, not for physics |
| `bad` | do not use; the body says why |

### Body

The writer makes these headings, each with `vault.PLACEHOLDER` (`_add interpretation here_`):

```markdown
# seq_ens_k28

## Purpose
## Caveats
## Results
```

- Purpose: why the data was taken, and what changed from the run before.
- Caveats: stops, retakes, calibration problems, wrong names. Example: "`at_25e-3mA` is 0.25 mA".
- Results: links to the analysis entries (`station.log_analysis`), to lab notebook pages and to
  figures.

The writer never writes the body again. A note whose body still holds the placeholder has not
been filled in; a base view can find these notes.

### Example (made by hand from the 2026-12-01 inventory)

```markdown
---
type: dataset
project: AGP
status: current
class: CentralBosonAGPSequentialEnsembleDisorderScan
manifest: agp_sequential_disorder_ensemble/assembled_data/CentralBosonAGPSequentialEnsembleDisorderScan_agp_flow_at_Kerr_28KHz_20261120_series1.yaml
user: jonginn
created: 2026-11-20
dates: [2026-11-19, 2026-11-20]
jobs: 315
job_first: JOB-20261119-00191
job_last: JOB-20261120-00105
day_notes: ["[[Jonginn/AGP/2026/11/2026-11-19]]", "[[Jonginn/AGP/2026/11/2026-11-20]]"]
hw_configs: [CFG-HW-20261119-00033]
bias_mA: 0.25
aliases: [agp_flow_at_Kerr_28KHz_20261120_series1]
N: 3
directions: [M1, S4, S5, S6, S7]
W_khz: [0, 20, 30, 40, 55, 65, 80, 100, 120]
W_max_khz: 120
cycles_max: 796
patterns: 500
herald: true
kerr_khz: 28
---
# seq_ens_k28

## Purpose
Heralded sequential ensemble at the 28 kHz Kerr point; the same 500 patterns for all directions.

## Caveats
Joins the two `pilot_detuning` scans of 11-19 and 11-20 ([[...pilot_detuning_herald]],
[[...pilot_detuning_add_herald]], status `part`).

## Results
[[Jonginn/000000 Separate Lab Notebook/20261001 AGP/20261112 AGP 0.25mA#11/20/2026]]
```

## Bases

`Lab/datasets/datasets.base` (written 2026-12-01; syntax from obsidian.md/help/bases). Global
filter: `file.inFolder("datasets")` and `type == "dataset"`. Views:

| View | Filter | Grouped by | Columns |
|---|---|---|---|
| AGP current | `project == "AGP"` and `status == "current"` | `kerr_khz` | name, bias, Kerr, herald, patterns, directions, W max, cycles max, jobs, saved, user |
| To fill in | `status == "new"` | | name, project, user, saved, jobs |
| Not for use | `status` is `part`, `superseded`, `test` or `bad` | `status` | name, project, part of, superseded by, saved |
| This day | `file.hasLink(this.file)`: the notes that link to the note that embeds the view (their `day_notes`) | | name, status, directions, W max, Kerr |
| All | | `project` | name, status, bias, Kerr, herald, patterns, directions, W max, saved |

A Bases filter cannot read the note body, so "To fill in" shows only `status: new`; `check()`
also finds notes whose body still has the placeholder. The docs give no YAML key for the sort
order, so the file sets none; a sort chosen in Obsidian is saved into the file.

`Lab/datasets/AGP.md` (outside `AGP/`, so it is not a data set note) explains the notes in a few
lines and embeds "AGP current", "To fill in" and "Not for use". A day note can embed
`![[datasets.base#This day]]`.

## Code

### Reader: `experiments/vault_datasets.py` (new)

- `vault_root()`: `MULTIMODE_VAULT_ROOT` from `.env`, through `experiments.local_env`. The variable
  is already in `.env.example`, but no code reads it yet. The station keeps
  `data_management.vault_root` from the hardware config for the day file logging. On pippin, both
  must point to the same folder; a test checks this when both are set.
- `dataset_notes(project=None)` -> a table (pandas DataFrame) of all notes with `type: dataset`:
  one row per note, the frontmatter as columns, plus `key` and `path`.
- `dataset(key)` -> the frontmatter of one note, found by its file name or an alias. Raises an
  error if the key is not found or is found twice.
- Frontmatter is read with `yaml.safe_load`. Links stay as text (`"[[key]]"`);
  `dataset_link_key(text)` gives the key.

`experiments/qsim/agp.py`: `registered_scans()` and `scan_manifest(key)` read through
`dataset_notes("AGP")`; `load_scan(key)` is unchanged for its callers. `SCAN_REGISTRY` and
`agp_scans.yaml` are deleted. Any data set, of any class: `vault_datasets.load(key)` (12-02)
imports the class that the manifest names and loads the assembled HDF5 (`from_h5file`), or the
job files with `jobs=True` (`from_manifest`).

### Writer: in `AssembledExperiment.save()`

- Only classes with `vault_dataset = True` write a note: the scan classes, not the per-W
  children. Without this rule, there would be one note for each of the 326
  `CentralBosonAGPExperiment` files in one folder.
- The key is the save `name`. A person may rename the note in Obsidian to a short key later; then
  the save name must go into `aliases`. The refresh tool (below) adds it if it is missing, so
  the manifest's save name always finds the note.
- If a note with that key or alias already exists: no write; print one line that names the note.
- If no vault root is set: no write; print one line, as `log_measurement` does.
- The file is written to a temp file and moved with `os.replace`, as `vault.add_note` does.
- After the note is written: `vault.add_note` on the entry of the last job, with the text
  `(code) saved as data set [[<key>]]`. So the day file links to the data set too.
- A failure in the note writing must not fail the save: the manifest and the HDF5 are the data.
  The writer prints the error.

### Tool: `tools/dataset_notes.py`

The writer and this tool use the same function, which makes the properties from a manifest.

- `make <manifest>`: makes the stub note for an existing manifest, with the same rules as
  `save()` (no write if the note exists). The migration uses it.
- `refresh <key>`: writes the machine properties again from the manifest, the job files and the
  configs. It keeps the body and the properties that people fill in (`status`, `superseded_by`,
  `part_of`, `kerr_khz`, and any property that the writer does not make). It adds the save name
  to `aliases` if the note was renamed.
- `check`: lists the notes with `status: new` or with the placeholder in the body, notes whose
  manifest is missing, and manifests of scan classes that have no note. This finds a backlog
  such as the one of 2026-12-01.

### Tests

- Synthetic: a temp vault and a fake scan. The stub has the right properties; a second save with
  the same key does not change the note; a child class writes nothing; with no vault root,
  nothing is written; a duplicate key raises an error in the reader.
- Mutation check: break the "never overwrite" rule; a test must fail.
- `tests/test_agp_scans.py` stops reading the registry. It keeps its manifest paths in the
  repo (a small YAML under `tests/`).

## Migration (once)

1. Reader and the `agp.py` switch, on `theory`. The 11 keys in `agp_scans.yaml` become notes, with
   the old keys unchanged so the notebooks keep working.
2. 23 more notes, made with `tools/dataset_notes.py make` and renamed to the keys in the last
   table of `analysis_notebooks/guan/agp/dataset_inventory.md`. Kerr, status and caveats come
   from that file. The two `highW` addenda at 0.25 mA
   and the parts of the ensemble scans get `status: part`. The joined scans for the `highW`
   addenda are saved first (decision "one key is one manifest").
3. Delete `agp_scans.yaml` and `dataset_inventory.md`. Change the line on
   `analysis_notebooks/datasets/` in `AGENTS.md`.
4. The writer goes on `main`, after jonginn agrees, because his notebooks call `save()`. After
   it lands on `main`, merge `main` into `theory`.
5. Later, a separate decision: `mbr_datasets.yaml` (the same kind of catalog) and
   `pole_registry.yaml`. `fock_population_datasets.yaml` stays in the repo; it records the
   conversion of old jobs.

## MBR notes (2026-12-04 and 2026-12-08)

The 25 data sets of `analysis_notebooks/datasets/mbr_datasets.yaml` have notes. A Claude session
for guan made them on 2026-12-04, with no script in the repo. 20 are in `Lab/datasets/MBR/`
(`project: MBR`): the diagonal sets (kinds `spectrum`, `disorder`, `disorder_pairs`,
`stark_cal`). 5 are in `Lab/datasets/HamTomo/` (`project: HamTomo`): the off-diagonal sets
(kinds `orthogonality`, `propagator`). `Lab/datasets/MBR.md` and `HamTomo.md` explain them, and
`datasets.base` has the views "MBR current" and "HamTomo current".

- The key is the catalog key. The save name of the manifest (`260924_163516_MBRSpectrumExperiment`)
  is in `aliases`. Two manifests have the same save name; only `august_N3` has it as an alias.
- Properties: the common ones, plus `kind`, `N`, `states`, `modes`, `g_khz` (from the first job's
  `derived_params`), `cycle_us`, `reps`, `W_khz`, `cycles_max`, `t_max_us`, `calibration`,
  `realizations`, and `kerr_khz` (the rough K of the catalog heading). The notes do not have the
  catalog fields `K_source`, `floquet_config` and `folder`.
- Status: `quality: ok` gives `current`, except `september_N3` (`part`: the calibration of
  `sep05_pairs_K3p6_g30`), `august_quickplot` (`test`: a code fixture) and the 5 HamTomo notes
  (`bad`: taken before the encoder pad of 2026-11-22). `quality: concern` gives `test`.
- `tools/migrate_mbr_dataset_notes_20261208.py` is the record in the repo. It plans the notes from
  the catalog and writes only the notes that are missing. Its dry run prints how each existing
  note differs from its plan. On 2026-12-08 all 25 notes existed, so it wrote nothing.
- `vault_datasets.manifest_properties` (and so `make_note` and `refresh_note`) does not work on
  an MBR manifest: the manifest lists a job as a phase pair `JOB-A+JOB-B`, and the function looks
  for it as one job ID in every data root. Do not run `tools/dataset_notes.py refresh` on an MBR
  note until this is fixed. The migration script splits the pairs.
- `mbr_datasets.yaml` stays in the repo for now: the conversion tools and `tests/mbr_reference.py`
  read it.

## Questions, answered (guan, 2026-12-01)

1. Keys: the save name is the key of the stub. A person may rename the note to a short key in
   Obsidian; the save name stays as an alias.
2. Folders: one folder per project (`Lab/datasets/AGP/`).
3. Kerr: for now a person writes `kerr_khz`. Later, the self-Kerr measurement writes the value into
   the hardware config, and the writer reads it as it reads the bias. That later step changes the
   calibration code, so it is a separate item.
4. Refresh: yes. `tools/dataset_notes.py` makes notes from existing manifests (also for the
   migration), refreshes the machine properties and checks for a backlog.
5. The `(code) saved as data set [[key]]` note in the day file: yes, but ask jonginn first,
   because it writes into his day files. Until he agrees, build the writer with this step off.
6. The person who saved the data set fills in Purpose and Caveats, on the same day. The "To fill
   in" view shows what is left.

## Not in scope

- The content of the manifests and the HDF5 files. They stay the source of the data.
- `jobs.db`. Nothing here reads it.
- Single jobs that are not part of an assembled data set.
