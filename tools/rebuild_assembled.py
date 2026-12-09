"""Write the top-level HDF5 of data sets again from their job files, with every stage (in place).

Spec: ``docs/qsim/dataset_stages.md`` ("Rebuild"); the MBR stages: ``docs/qsim/mbr_dataset_stages.md``.
For each note key: load the data set from its job files (``from_manifest``), analyze it with the
settings that made the saved file (``cls.rebuild_settings(attrs)``), compare with the saved
arrays, and write the new HDF5 by the write rule (``experiments.assembled_data.replace_in_roots``:
pippin first, then slab; the old file moves to ``assembled_data_old_<YYYYMMDD>/``; the manifest is
not changed). The new file must load again with ``from_h5file``. For any class that has
``rebuild_settings``; the AGP ensemble scans have their own tool (``rebuild_ensemble_scans.py``).

    pixi run python tools/rebuild_assembled.py --dry-run KEY...    # compare, write nothing
    pixi run python tools/rebuild_assembled.py --local DIR KEY...  # write into DIR only (a check)
    pixi run python tools/rebuild_assembled.py KEY...              # write in place
"""
import argparse
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments import vault_datasets as vd
from experiments.assembled_data import (code_version, read_assembled_h5, read_manifest,
                                        replace_in_roots, write_assembled_h5)

TOOL = "tools/rebuild_assembled.py"


def rebuild(key):
    """-> (the analyzed data set, its class, the saved arrays, the saved HDF5 path)."""
    manifest_path = vd.manifest_path(key)
    manifest = read_manifest(manifest_path)
    cls = vd.dataset_class(manifest)
    if not hasattr(cls, "rebuild_settings"):
        raise ValueError(f"{cls.__name__} has no rebuild_settings()")
    h5_path = Path(manifest_path).with_name(manifest["assembled_h5"])
    saved = cls.from_h5file(h5_path)
    settings = cls.rebuild_settings(saved.attrs)
    print(f"{key}: {cls.__name__}, {len(manifest.get('raw_files', []))} files, {settings}", flush=True)
    expt = cls.from_manifest(manifest_path)
    expt.analyze(**settings)
    return expt, cls, read_assembled_h5(h5_path)[0], h5_path


def compare(arrays, old):
    for name in sorted(set(arrays) & set(old)):
        new, previous = np.asarray(arrays[name]), np.asarray(old[name])
        if new.shape != previous.shape or new.dtype.kind not in "fciu":
            continue
        scale = np.nanmax(np.abs(previous)) or 1.
        print(f"    {name}: largest change {np.nanmax(np.abs(new - previous)) / scale:.2e} of its largest value")
    added = sorted(set(arrays) - set(old))
    print(f"    new arrays: {added}", flush=True)


def write(expt, cls, h5_path, version, folder=None):
    attrs = {"class": cls.__name__, "manifest": Path(h5_path).with_suffix(".yaml").name,
             "code_version": version, **expt.assembled_attrs(),
             "rebuilt": f"{datetime.now().isoformat(timespec='seconds')} by {TOOL}"}
    if folder is not None:
        path = write_assembled_h5(Path(folder) / Path(h5_path).name, expt.assembled_arrays(), attrs)
        cls.from_h5file(path)
        print(f"    wrote {path} (check only)", flush=True)
        return [path]
    with tempfile.TemporaryDirectory() as temp:
        local = write_assembled_h5(Path(temp) / Path(h5_path).name, expt.assembled_arrays(), attrs)
        cls.from_h5file(local)  # it reads back, and its spectrum follows from its A
        written = replace_in_roots(local, h5_path)
    for target in written:
        print(f"    wrote {target} ({target.stat().st_size / 1e6:.2f} MB); old: {target.parent.name}_old_"
              f"{datetime.now():%Y%m%d}/", flush=True)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("keys", nargs="+", help="data set note keys")
    parser.add_argument("--dry-run", action="store_true", help="analyze and compare; write nothing")
    parser.add_argument("--local", help="write the new HDF5 into this folder only (a check)")
    args = parser.parse_args()
    version = code_version()
    if not (args.dry_run or args.local) and (version.endswith("+dirty") or version == "unknown"):
        sys.exit(f"code_version is {version}: commit first, so the files name the code that made them")
    failed = []
    for key in args.keys:
        start = time.time()
        try:
            expt, cls, old, h5_path = rebuild(key)
        except (ValueError, KeyError, OSError, RuntimeError) as error:
            print(f"  {key}: FAILED, nothing written: {type(error).__name__}: {error}", flush=True)
            failed.append(key)
            continue
        compare(expt.assembled_arrays(), old)
        if not args.dry_run:
            write(expt, cls, h5_path, version, folder=args.local)
        print(f"  {key}: {time.time() - start:.0f} s", flush=True)
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
