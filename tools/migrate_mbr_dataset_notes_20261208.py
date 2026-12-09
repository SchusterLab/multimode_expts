"""One-off, 2026-12-08: vault notes for the 25 MBR data sets of analysis_notebooks/datasets/mbr_datasets.yaml.

    pixi run python tools/migrate_mbr_dataset_notes_20261208.py              # dry run: print, write nothing
    pixi run python tools/migrate_mbr_dataset_notes_20261208.py --write      # write the missing notes
    pixi run python tools/migrate_mbr_dataset_notes_20261208.py --vault DIR  # another vault root (a test copy)

Run from the repo root. Spec: docs/dataset_notes.md ("MBR notes"). Record:
docs/log/2026-12-08_mbr-dataset-notes.md.

Per catalog entry: key = the YAML key (already short); the save name of the manifest goes
into ``aliases`` unless another note already has it (two manifests are saved as
``260924_163516_MBRSpectrumExperiment``). Purpose = the catalog ``label``. Caveats = the
catalog ``notes``, and for ``quality: concern`` the line "jonginn excluded it from his
analysis (catalog quality: concern)". Status: ``ok`` -> ``current``, ``concern`` -> ``bad``.
Flat properties from the catalog: ``kind``, ``g_catalog_khz`` (``g_kHz``), ``kerr_khz``
(``K_kHz``), ``kerr_source`` (``K_source``), ``floquet_config``, ``folder``.

A note that exists (by key or alias, in any project) is never changed. For each one, the
script prints how it differs from the planned note (status, project, the catalog
properties), so a person can decide. The 25 notes were in fact made on 2026-12-04 (projects
MBR and HamTomo); the run of 2026-12-08 wrote nothing.

``experiments.vault_datasets.manifest_properties`` is not used: MBR manifests list a job as
a phase pair ``JOB-A+JOB-B``, which it looks up as one job ID (it then walks every data
root). This script splits the pairs and reads the first and last job from the converted
files that the manifest lists.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import yaml

from experiments import vault_datasets as vd
from experiments.assembled_data import read_manifest
from experiments.data_paths import locate
from experiments.vault import PLACEHOLDER

CATALOG = Path("analysis_notebooks/datasets/mbr_datasets.yaml")
PROJECT = "MBR"
USER = "Jonginn"
# jonginn's day files of July to September 2026 are in these project folders.
DAY_FILE_PROJECTS = ("DarkModeReadout", "EncSpec")
STATUS = {"ok": "current", "concern": "bad"}
CONCERN = "jonginn excluded it from his analysis (catalog quality: concern)."
SOURCE = "From `analysis_notebooks/datasets/mbr_datasets.yaml` (2026-12-08 migration)"
# catalog field -> note property
FLAT = (("kind", "kind"), ("g_kHz", "g_catalog_khz"), ("K_kHz", "kerr_khz"),
        ("K_source", "kerr_source"), ("floquet_config", "floquet_config"), ("folder", "folder"))


def split_jobs(ids):
    """-> the single job IDs of a manifest list whose entries may be ``A+B`` pairs, sorted."""
    return sorted({job for entry in ids or [] for job in str(entry).split("+")})


def manifest_jobs(manifest):
    """-> the job IDs of a read manifest and of its child manifests."""
    ids = list(manifest.get("job_ids") or [])
    for child in manifest.get("raw_files", []):
        if Path(child).suffix in (".yaml", ".yml"):
            ids += read_manifest(child).get("job_ids") or []
    return split_jobs(ids)


def job_files(manifest):
    """-> the job HDF5 files a manifest lists, through its child manifests, in order."""
    files = []
    for raw in manifest.get("raw_files", []):
        if Path(raw).suffix in (".yaml", ".yml"):
            files += job_files(read_manifest(raw))
        else:
            files.append(Path(raw))
    return files


def properties(path, entry, root):
    """-> the frontmatter of the planned note of the catalog ``entry`` (manifest at ``path``)."""
    manifest = read_manifest(path)
    jobs = manifest_jobs(manifest)
    days = sorted({vd._job_date(job) for job in jobs})
    files = job_files(manifest)
    first = vd.job_record(files[0]) if files else {}
    last = vd.job_record(files[-1]) if len(files) > 1 else first
    hw = [record.get("config_versions", {}).get("hardware_config") for record in (first, last)]
    lab = vd._root(root) / vd.LAB_DIR
    created = manifest.get("created")
    props = {
        "type": vd.NOTE_TYPE,
        "project": PROJECT,
        "status": STATUS[entry["quality"]],
        "superseded_by": None,
        "part_of": None,
        "class": manifest.get("class"),
        "manifest": vd.manifest_text(path),
        "user": USER,
        "created": datetime.fromisoformat(created).date() if created else None,
        "dates": days,
        "jobs": len(jobs),
        "job_first": jobs[0] if jobs else None,
        "job_last": jobs[-1] if jobs else None,
        "day_notes": [link for project in DAY_FILE_PROJECTS
                      for link in vd.day_note_links(lab, USER, project, days)],
        "hw_configs": sorted({version for version in hw if version}),
        "bias_mA": vd.coupler_bias_ma(first.get("config", {})),
        "aliases": [],
    }
    for field, prop in FLAT:
        props[prop] = entry.get(field)
    return props


def body(key, entry):
    caveats = " ".join(part for part in (CONCERN if entry["quality"] == "concern" else "",
                                         entry.get("notes", "").strip()) if part)
    sections = {"Purpose": f"jonginn's catalog heading: \"{entry['label']}\".",
                "Caveats": caveats or PLACEHOLDER,
                "Results": f"_{SOURCE}; add results here._"}
    text = "\n\n".join(f"## {heading}\n\n{sections[heading]}" for heading in vd.BODY_HEADINGS)
    return f"# {key}\n\n{text}\n"


def differences(note, planned):
    """-> lines that say where an existing note differs from the planned one."""
    props, _ = vd.read_note(note)
    lines = []
    for prop in ("project", "status", "manifest", *(prop for _, prop in FLAT)):
        if props.get(prop) != planned.get(prop):
            lines.append(f"    {prop}: note {props.get(prop)!r}, planned {planned.get(prop)!r}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the missing notes (default: dry run)")
    parser.add_argument("--vault", help="the vault root (the folder with Lab/); default MULTIMODE_VAULT_ROOT")
    args = parser.parse_args(argv)
    root = args.vault
    entries = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))["datasets"]
    print(f"{len(entries)} catalog entries; {'write' if args.write else 'dry run'}; "
          f"vault {vd.datasets_dir(root)}", flush=True)
    made = exists = 0
    for key, entry in entries.items():
        path = locate(entry["manifest"])
        name = vd.save_name(path, read_manifest(path)["class"])
        planned = properties(path, entry, root)
        found = vd._find_all(key, root=root)
        if found:
            exists += 1
            note = found[0]
            print(f"exists  {key} ({note.parent.name}/{note.name})", flush=True)
            for line in differences(note, planned):
                print(line)
            continue
        if name != key and not vd._find_all(name, root=root):
            planned["aliases"] = [name]
        note = vd.datasets_dir(root) / PROJECT / f"{key}.md"
        text = vd.note_text(key, planned, body(key, entry))
        if args.write:
            vd._write(note, text)
            made += 1
            print(f"made    {key}", flush=True)
        else:
            print(f"would make {note}\n{text}", flush=True)
    print(f"done: {exists} exist, {made} made", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
