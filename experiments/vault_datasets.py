"""Data set notes in the vault: one Obsidian note per assembled data set.

Spec: ``docs/dataset_notes.md``. A note is ``<vault>/Lab/datasets/<project>/<key>.md``.
Its YAML frontmatter holds the properties that code and the Obsidian Bases tables
use; its body holds the purpose and the caveats, which people write.

- Read: ``dataset_notes(project)`` (a table), ``dataset(key)`` (one note's
  properties), ``find_note(key)``. A key is the note's file name or one of its
  ``aliases``.
- Write: ``make_note(manifest, user, project)`` makes the stub of a data set from
  its manifest and never changes a note that exists; ``refresh_note(key)`` writes
  the machine properties again and keeps the body and the properties people fill in.
- ``check(project, folders)``: notes to fill in, notes whose manifest is missing,
  and scan manifests without a note.

The machine properties come from the manifest, the child manifests and the first
job file (its ``config`` and ``derived_params`` attributes). The class of the data
set can add its own: a classmethod ``vault_properties(parameters, first_job)``.

The vault root is ``MULTIMODE_VAULT_ROOT`` (``.env``): the folder that holds
``Lab/``, the Obsidian vault.
"""

import importlib
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

import h5py
import yaml

from experiments.assembled_data import read_manifest
from experiments.data_paths import locate, relative, resolve_job_path
from experiments.local_env import load_env
from experiments.vault import PLACEHOLDER

VAULT_ROOT_ENV = "MULTIMODE_VAULT_ROOT"
LAB_DIR = "Lab"
DATASETS_DIR = "datasets"
NOTE_TYPE = "dataset"
STATUSES = ("new", "current", "part", "superseded", "test", "bad")
# Properties that people fill in; refresh_note never changes them.
HUMAN_PROPERTIES = ("status", "superseded_by", "part_of", "kerr_khz")
BODY_HEADINGS = ("Purpose", "Caveats", "Results")
JOB_ID_RE = re.compile(r"JOB-(\d{8})-\d{5}")
LINK_RE = re.compile(r"^\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]$")


class DatasetNoteError(LookupError):
    """A data set note is missing, found twice, or cannot be written."""


########################################################################
# Paths
########################################################################

def vault_root():
    """-> the vault root (the folder with ``Lab/``) from ``MULTIMODE_VAULT_ROOT``, or None."""
    load_env()
    raw = os.environ.get(VAULT_ROOT_ENV)
    return Path(os.path.expanduser(raw)) if raw else None


def _root(root):
    root = vault_root() if root is None else Path(root)
    if root is None:
        raise DatasetNoteError(f"{VAULT_ROOT_ENV} is not set (.env); it is the folder that holds Lab/")
    return root


def datasets_dir(root=None):
    """-> ``<vault>/Lab/datasets``."""
    return _root(root) / LAB_DIR / DATASETS_DIR


########################################################################
# Read
########################################################################

def split_note(text):
    """-> (properties dict, body text) of a note with YAML frontmatter."""
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---", 4)
    if end < 0:
        return {}, text
    properties = yaml.safe_load(text[4:end]) or {}
    body = text[end + 4:].lstrip("\n")
    return properties, body


def read_note(path):
    """-> (properties, body) of the note at ``path``."""
    return split_note(Path(path).read_text(encoding="utf-8"))


def link_key(text):
    """-> the note name of an Obsidian link: ``"[[a/b|x]]"`` -> ``"b"``; None for no link."""
    if not text:
        return None
    match = LINK_RE.match(str(text).strip())
    if not match:
        return None
    return match.group(1).strip().split("/")[-1]


def section(body, heading):
    """-> the first paragraph under ``## <heading>`` in a note body, or ``""``."""
    match = re.search(rf"^## {re.escape(heading)}\s*\n(.*?)(?=^## |\Z)", body, re.M | re.S)
    if not match:
        return ""
    text = match.group(1).strip()
    return text.split("\n\n")[0].strip() if text else ""


def _note_paths(project=None, root=None):
    base = datasets_dir(root)
    pattern = f"{project}/*.md" if project else "*/*.md"
    return sorted(base.glob(pattern))


def _names(path, properties):
    return [path.stem, *[str(alias) for alias in properties.get("aliases") or []]]


def dataset_notes(project=None, root=None):
    """-> a table (pandas DataFrame) of the data set notes: one row per note.

    Columns: ``key`` (the file name), ``path``, ``filled`` (the body has no
    placeholder), ``purpose`` (its first paragraph) and the frontmatter properties.
    Only notes with ``type: dataset``.
    """
    import pandas as pd

    rows = []
    for path in _note_paths(project, root):
        properties, body = read_note(path)
        if properties.get("type") != NOTE_TYPE:
            continue
        rows.append(dict(key=path.stem, path=str(path), filled=PLACEHOLDER not in body,
                         purpose=section(body, "Purpose"), **properties))
    return pd.DataFrame(rows)


def _find_all(key, project=None, root=None):
    found = []
    for path in _note_paths(project, root):
        properties, _ = read_note(path)
        if properties.get("type") == NOTE_TYPE and key in _names(path, properties):
            found.append(path)
    return found


def find_note(key, project=None, root=None):
    """-> the path of the note whose file name or alias is ``key``. Raises DatasetNoteError."""
    found = _find_all(key, project, root)
    if not found:
        raise DatasetNoteError(f"no data set note named {key!r} in {datasets_dir(root)}")
    if len(found) > 1:
        raise DatasetNoteError(f"{key!r} names {len(found)} notes: {[str(p) for p in found]}")
    return found[0]


def dataset(key, project=None, root=None):
    """-> the properties of the data set ``key``, with ``key`` (the file name) and ``path``."""
    path = find_note(key, project, root)
    properties, _ = read_note(path)
    return dict(properties, key=path.stem, path=str(path))


def manifest_path(key, project=None, root=None):
    """-> the manifest of the data set ``key`` on this machine (``data_paths.locate``)."""
    entry = dataset(key, project, root)
    if not entry.get("manifest"):
        raise DatasetNoteError(f"data set note {entry['path']} has no manifest")
    return locate(entry["manifest"])


def dataset_class(manifest):
    """-> the class that saved a read manifest (its ``module`` and ``class``)."""
    return getattr(importlib.import_module(manifest["module"]), manifest["class"])


def load(key, project=None, jobs=False, root=None):
    """-> the data set ``key`` (a note name or alias), as an object of the class that saved it.

    By default from its assembled HDF5 alone (``from_h5file``): the top-level arrays in
    ``data``, in seconds. With ``jobs=True``, or when there is no HDF5, from the manifest
    (``from_manifest``: every job file, minutes over SMB).
    """
    path = manifest_path(key, project, root)
    manifest = read_manifest(path)
    cls = dataset_class(manifest)
    h5_path = path.with_name(manifest.get("assembled_h5") or path.with_suffix(".h5").name)
    if not jobs and h5_path.is_file():
        return cls.from_h5file(h5_path)
    return cls.from_manifest(path)


########################################################################
# Properties from a manifest
########################################################################

def manifest_text(path):
    """-> the manifest path as a note stores it: below the data root (POSIX), else as given."""
    rel = relative(path)
    return str(rel) if rel is not None else str(path)


def save_name(path, class_name):
    """-> the name a data set was saved under: ``<class>_<name>.yaml`` -> ``name``."""
    stem = Path(path).stem
    prefix = class_name + "_"
    return stem[len(prefix):] if stem.startswith(prefix) else stem


def manifest_job_ids(manifest):
    """-> the sorted job IDs of a read manifest and of its child manifests."""
    ids = set(manifest.get("job_ids") or [])
    for child in manifest.get("raw_files", []):
        if Path(child).suffix in (".yaml", ".yml"):
            with open(child, encoding="utf-8") as handle:
                ids |= set((yaml.safe_load(handle) or {}).get("job_ids") or [])
    return sorted(ids)


def _job_file(manifest_file, job_id):
    data_dir = Path(manifest_file).parent.parent / "data"
    found = sorted(data_dir.glob(f"{job_id}_*.h5"))
    return found[0] if found else resolve_job_path(job_id)


def _attr(handle, name):
    value = handle.attrs.get(name)
    if value is None:
        return {}
    if isinstance(value, bytes):
        value = value.decode()
    return json.loads(value) if isinstance(value, str) else value


def job_record(path):
    """-> {``config``, ``config_versions``, ``derived_params``, ``datasets``} of a job file;
    ``datasets`` is {name: shape} of its top-level datasets."""
    with h5py.File(path, "r") as handle:
        record = {name: _attr(handle, name) for name in ("config", "config_versions", "derived_params")}
        record["datasets"] = {name: tuple(getattr(item, "shape", ()) or ())
                              for name, item in handle.items()}
    return record


def coupler_bias_ma(config):
    """-> the coupler bias in mA from a job's config (``hw.yoko_coupler.current``, in A), or None."""
    current = ((config.get("hw") or {}).get("yoko_coupler") or {}).get("current")
    return None if current is None else round(float(current) * 1e3, 6)


def _job_date(job_id):
    match = JOB_ID_RE.match(job_id)
    if match is None:
        raise DatasetNoteError(f"not a job ID: {job_id!r}")
    return datetime.strptime(match.group(1), "%Y%m%d").date()


def _user_folder(lab, user):
    """-> the name of the user's folder in ``Lab/`` (case as on disk), or ``user``."""
    if lab.is_dir():
        for child in lab.iterdir():
            if child.is_dir() and child.name.lower() == str(user).lower():
                return child.name
    return user


def day_note_links(lab, user, project, days):
    """-> ``[[<user>/<project>/YYYY/MM/YYYY-MM-DD]]`` for each day whose day file exists."""
    folder = _user_folder(lab, user)
    links = []
    for day in days:
        rel = f"{folder}/{project}/{day:%Y}/{day:%m}/{day:%Y-%m-%d}"
        if (lab / f"{rel}.md").exists():
            links.append(f"[[{rel}]]")
    return links


def _class_hook(manifest):
    """-> the class's ``vault_properties`` or None. Classes that are not importable here
    (for example, only on another branch) can be named in a module's
    ``VAULT_PROPERTY_CLASSES`` with that module's ``vault_properties``."""
    try:
        return getattr(dataset_class(manifest), "vault_properties", None)
    except (ImportError, AttributeError, KeyError):
        pass
    from experiments.qsim import agp
    if manifest.get("class") in agp.VAULT_PROPERTY_CLASSES:
        return agp.vault_properties
    return None


def manifest_properties(path, user, project, root=None):
    """-> the machine properties of the data set saved at the manifest ``path``.

    ``user`` and ``project`` say where its day files are
    (``Lab/<user>/<project>/YYYY/MM/``) and which ``datasets/`` folder it goes in.
    """
    path = Path(path)
    manifest = read_manifest(path)
    jobs = manifest_job_ids(manifest)
    days = sorted({_job_date(job) for job in jobs})
    first = job_record(_job_file(path, jobs[0])) if jobs else {}
    last = job_record(_job_file(path, jobs[-1])) if len(jobs) > 1 else first
    hw = [record.get("config_versions", {}).get("hardware_config") for record in (first, last)]
    created = manifest.get("created")
    properties = {
        "type": NOTE_TYPE,
        "project": project,
        "status": "new",
        "superseded_by": None,
        "part_of": None,
        "class": manifest.get("class"),
        "manifest": manifest_text(path),
        "user": user,
        "created": datetime.fromisoformat(created).date() if created else None,
        "dates": days,
        "jobs": len(jobs),
        "job_first": jobs[0] if jobs else None,
        "job_last": jobs[-1] if jobs else None,
        "day_notes": day_note_links(_root(root) / LAB_DIR, user, project, days),
        "hw_configs": sorted({version for version in hw if version}),
        "bias_mA": coupler_bias_ma(first.get("config", {})),
        "aliases": [],
    }
    hook = _class_hook(manifest)
    if hook is not None:
        properties.update(hook(manifest.get("parameters") or {}, first))
    return properties


########################################################################
# Write
########################################################################

def _dump(properties):
    return yaml.safe_dump(properties, sort_keys=False, allow_unicode=True, width=1000)


def note_text(key, properties, body=None):
    """-> the text of a note: frontmatter, then ``body`` or the stub body."""
    if body is None:
        sections = "\n\n".join(f"## {heading}\n\n{PLACEHOLDER}" for heading in BODY_HEADINGS)
        body = f"# {key}\n\n{sections}\n"
    return f"---\n{_dump(properties)}---\n\n{body}"


def _write(path, text):
    """Write ``text`` to ``path`` through a temp file in the same folder and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".md")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as out:
            out.write(text)
        os.replace(temp, path)
    except BaseException:
        if os.path.exists(temp):
            os.remove(temp)
        raise


def make_note(path, user, project, key=None, root=None):
    """Make the stub note of the data set at manifest ``path``. -> (note path, made).

    ``key`` defaults to the save name. If a note with that key or alias exists in
    any project, nothing is written and ``made`` is False.
    """
    manifest = read_manifest(path)
    name = save_name(path, manifest["class"])
    key = key or name
    for candidate in dict.fromkeys((key, name)):
        if _find_all(candidate, root=root):
            return find_note(candidate, root=root), False
    properties = manifest_properties(path, user, project, root)
    if key != name:
        properties["aliases"] = [name]
    note = datasets_dir(root) / project / f"{key}.md"
    _write(note, note_text(key, properties))
    return note, True


def refresh_note(key, project=None, root=None):
    """Write the machine properties of the note ``key`` again. -> the note path.

    Keeps the body, the properties people fill in (``HUMAN_PROPERTIES``) and every
    property the writer does not make. Adds the save name to ``aliases`` if the
    note was renamed.
    """
    path = find_note(key, project, root)
    old, body = read_note(path)
    manifest_file = locate(old["manifest"])
    new = manifest_properties(manifest_file, old.get("user"), old.get("project"), root)
    name = save_name(manifest_file, new["class"])
    aliases = [str(alias) for alias in old.get("aliases") or []]
    if path.stem != name and name not in aliases:
        aliases.append(name)
    merged = dict(old)
    for prop, value in new.items():
        if prop not in HUMAN_PROPERTIES:
            merged[prop] = value
    merged["aliases"] = aliases
    _write(path, note_text(path.stem, merged, body))
    return path


def check(project=None, folders=(), pattern="*DisorderScan_*.yaml", root=None):
    """-> {``to_fill``, ``missing_manifest``, ``without_note``}: lists of keys or manifests.

    ``to_fill``: notes with ``status: new`` or a placeholder in the body.
    ``missing_manifest``: notes whose manifest is not found on this machine.
    ``without_note``: manifests matching ``pattern`` in the ``assembled_data`` of each
    experiment folder in ``folders`` that no note lists.
    """
    table = dataset_notes(project, root)
    result = {"to_fill": [], "missing_manifest": [], "without_note": []}
    listed = set()
    for row in table.to_dict("records"):
        if row.get("status") == "new" or not row["filled"]:
            result["to_fill"].append(row["key"])
        listed.add(str(row.get("manifest")))
        try:
            locate(row.get("manifest"))
        except Exception:
            result["missing_manifest"].append(row["key"])
    for folder in folders:
        base = locate(folder)
        if (base / "assembled_data").is_dir():
            base = base / "assembled_data"
        for path in sorted(base.glob(pattern)):
            if manifest_text(path) not in listed:
                result["without_note"].append(manifest_text(path))
    return result
