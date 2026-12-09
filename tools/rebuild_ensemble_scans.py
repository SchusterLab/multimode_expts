"""Write the HDF5 of sequential-ensemble AGP scans again, with every stage (in place).

Spec: ``docs/qsim/dataset_stages.md`` ("Rebuild"). For each scan note (vault, class
``CentralBosonAGPSequentialEnsembleDisorderScan``): load each W from its own HDF5 (the
single-shot labels; no job files), analyze it with the saved cutoffs (300 bootstrap draws,
seed 0), stack, and run the stages with the saved background start. The new scan HDF5 has
the populations, the bootstrap draws of the correlations and every stage, so the scan
analyzes and draws from that one file.

Write rule. Read from the first data root that has the files (slab, fast over the VPN). Write
the new HDF5 into every root whose experiment folder has the old one, the live root (pippin)
first, so the nightly backup cannot copy pippin's old file over the new one on slab. In each
root, the old HDF5 moves to ``<experiment>/assembled_data_old_<YYYYMMDD>/``; the manifest is
not changed. The tool refuses to write from a checkout with changes (``code_version``).

    pixi run python tools/rebuild_ensemble_scans.py --dry-run KEY     # compare, write nothing
    pixi run python tools/rebuild_ensemble_scans.py                   # every ensemble scan note
    pixi run python tools/rebuild_ensemble_scans.py --stages-only KEY # stages again, from the file

``--stages-only`` runs only the stages again, from the scan file itself (after a fix in
``fitting/qsim/agp_stages.py``). It replaces only a file that this tool made (attr
``rebuilt``), and keeps no copy of it: that file is made again from the original, which stays in
``assembled_data_old_<date>/``.
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments import vault_datasets
from experiments.assembled_data import (ASSEMBLED_DIR, code_version, decoded_attrs, read_assembled_h5,
                                        read_manifest, write_assembled_h5)
from experiments.data_paths import mounted_roots, relative
from experiments.qsim.agp_sequential_ensemble import (
    CentralBosonAGPSequentialEnsembleDisorderScan as Scan,
    CentralBosonAGPSequentialEnsembleExperiment as Part,
)

BOOTSTRAP_SAMPLES, SEED = 300, 0
TOOL = "tools/rebuild_ensemble_scans.py"


def scan_keys():
    notes = vault_datasets.dataset_notes("AGP")
    return notes[notes["class"] == Scan.__name__]["key"].tolist()


def part_h5(part_manifest):
    manifest = read_manifest(part_manifest)
    return Path(part_manifest).with_name(manifest["assembled_h5"])


def analyzed_part(path, mu_khz, cache, fallback_couplings=None):
    """-> the W of ``path``, analyzed at ``mu_khz``; once per (file, cutoffs) in one run.

    ``fallback_couplings`` ({W: couplings}): for W files saved before the couplings were kept
    (only their mean ``coupling_mhz``), the couplings that the old scan file holds for that W.
    """
    key = (str(path), tuple(mu_khz))
    if key not in cache:
        start = time.time()
        part = Part.from_h5file(path)
        if part.frozen_inputs is None:
            raise ValueError(f"{path.name} has no single-shot labels: it cannot be analyzed")
        if part.recorded_couplings_mhz() is None:
            couplings = (fallback_couplings or {}).get(float(part.disorder_khz))
            if couplings is None:
                raise ValueError(f"{path.name} has no recorded couplings, and the scan file none for it")
            mean = float(np.asarray(part.data["coupling_mhz"]).reshape(-1)[0])
            if not np.allclose(np.mean(np.abs(couplings)), mean, rtol=1e-9):
                raise ValueError(f"{path.name}: the scan file's couplings do not match its coupling_mhz")
            part.frozen_inputs["recorded_couplings_mhz"] = np.asarray(couplings, dtype=float)
            part.couplings_from_scan_file = True
            print(f"    W = {part.disorder_khz:g} kHz: couplings from the old scan file", flush=True)
        # The theory Kerr of the saved analysis (it can be set by hand, not the recorded one).
        kerr = (part.analysis or {}).get("kerr_mhz")
        part.analyze(mu=list(mu_khz), bootstrap_samples=BOOTSTRAP_SAMPLES, seed=SEED, theory=True,
                     kerr_mhz=kerr)
        print(f"    W = {part.disorder_khz:g} kHz: {time.time() - start:.0f} s "
              f"({int(part.data['bootstrap_valid_samples'])} draws)", flush=True)
        cache[key] = part
    return cache[key]


def rebuild(key, cache):
    """-> (scan, old arrays, old attrs, the scan HDF5 path that was read)."""
    manifest_path = vault_datasets.manifest_path(key)
    manifest = read_manifest(manifest_path)
    h5_path = Path(manifest_path).with_name(manifest["assembled_h5"])
    old_arrays, old_attrs = read_assembled_h5(h5_path)
    old_analysis = decoded_attrs(old_attrs).get("analysis", {})
    mu_khz = old_analysis.get("mu_khz") or np.atleast_1d(old_arrays["agp_mu"]).tolist()
    start_us = old_analysis.get("background_start_us")
    # A part (note ``part_of``) without its own background start takes the settings of the
    # scan it is part of, so the part and the joined scan show the same stages.
    parent = vault_datasets.dataset(key).get("part_of")
    if start_us is None and parent:
        parent_manifest = vault_datasets.manifest_path(vault_datasets.link_key(parent))
        parent_h5 = Path(parent_manifest).with_name(read_manifest(parent_manifest)["assembled_h5"])
        parent_analysis = decoded_attrs(read_assembled_h5(parent_h5)[1]).get("analysis", {})
        start_us = parent_analysis.get("background_start_us")
        mu_khz = parent_analysis.get("mu_khz") or mu_khz
        print(f"  settings of {vault_datasets.link_key(parent)} (part_of)", flush=True)
    print(f"{key}: {len(manifest['raw_files'])} W, mu = {mu_khz} kHz, background from "
          f"{start_us} us", flush=True)
    fallback = ({float(w): row for w, row in zip(old_arrays["disorder_khz"], old_arrays["couplings_mhz"])}
                if "couplings_mhz" in old_arrays else {})
    parts = [analyzed_part(part_h5(path), mu_khz, cache, fallback) for path in manifest["raw_files"]]
    scan = Scan(parts)
    scan.manifest_path = Path(manifest_path)
    scan.stage_settings = {**Scan.STAGE_DEFAULTS, "background_start_us": start_us}
    scan._stack_parts()
    scan.analysis["stages"]["couplings_from_scan_file_khz"] = [
        float(part.disorder_khz) for part in parts if getattr(part, "couplings_from_scan_file", False)]
    scan.analysis["stages"]["rebuilt_from"] = [
        str(relative(part_h5(path))) for path in manifest["raw_files"]]
    return scan, old_arrays, old_attrs, h5_path


def restage(key):
    """-> (scan with its stages made again from its own file, arrays before, attrs, path)."""
    manifest_path = vault_datasets.manifest_path(key)
    h5_path = Path(manifest_path).with_name(read_manifest(manifest_path)["assembled_h5"])
    old_arrays, old_attrs = read_assembled_h5(h5_path)
    if TOOL not in str(old_attrs.get("rebuilt", "")):
        raise ValueError(f"{h5_path.name} was not made by {TOOL}: rebuild it first")
    scan = Scan.from_h5file(h5_path)
    scan.manifest_path = Path(manifest_path)
    kept = {name: value for name, value in decoded_attrs(old_attrs)["analysis"]["stages"].items()
            if name in ("couplings_from_scan_file_khz", "rebuilt_from")}
    print(f"{key}: stages again from {h5_path.name}", flush=True)
    scan.analyze()
    scan.analysis["stages"].update(kept)
    return scan, old_arrays, old_attrs, h5_path


def compare(scan, old):
    """Print the largest relative change of the central values that both files have."""
    for name in ("C1", "C1_corrected", "C_metric", "agp", "agp_metric", "agp_theory"):
        if name in old and name in scan.data and np.shape(old[name]) == np.shape(scan.data[name]):
            new, previous = np.asarray(scan.data[name], float), np.asarray(old[name], float)
            finite = np.isfinite(new) & np.isfinite(previous)
            scale = np.nanmax(np.abs(previous[finite])) if finite.any() else np.nan
            change = np.nanmax(np.abs(new[finite] - previous[finite])) / scale if finite.any() else np.nan
            print(f"    {name}: largest change {change:.2e} of its largest value", flush=True)
    for name in ("agp_err", "agp_metric_err"):
        print(f"    {name}: finite {np.isfinite(scan.data[name]).mean():.0%} (was "
              f"{np.isfinite(old[name]).mean():.0%})", flush=True)


def targets(h5_path):
    """-> the copies of this scan HDF5 in the mounted roots, the last root (live) first."""
    tail = relative(h5_path)
    return [root / tail for root in reversed(mounted_roots()) if (root / tail).exists()]


def write(scan, old_attrs, h5_path, version, folder=None, retire=True):
    """Write the new HDF5 once locally, then into each root; the old one moves aside.

    With ``folder``: write it there only (a check), and touch no data root. With
    ``retire=False`` (``--stages-only``): the file is replaced and not kept.
    """
    now = datetime.now().isoformat(timespec='seconds')
    attrs = {key: value for key, value in old_attrs.items() if key in ("parameters", "part_job_ids", "notes")}
    attrs.update({"class": Scan.__name__, "manifest": Path(h5_path).with_suffix(".yaml").name,
                  "code_version": version, "analysis": scan.analysis,
                  "rebuilt": f"{now} by {TOOL}" if retire else old_attrs["rebuilt"]})
    if not retire:
        attrs["stages_rewritten"] = f"{now} by {TOOL} --stages-only"
    stamp = datetime.now().strftime("%Y%m%d")
    if folder is not None:
        path = write_assembled_h5(Path(folder) / Path(h5_path).name, dict(scan.data), attrs)
        print(f"    wrote {path} (check only)", flush=True)
        return [path]
    with tempfile.TemporaryDirectory() as folder:
        local = write_assembled_h5(Path(folder) / Path(h5_path).name, dict(scan.data), attrs)
        size = local.stat().st_size
        Scan.from_h5file(local)  # it reads back
        written = []
        for target in targets(h5_path):
            retired = target.parent.with_name(f"{ASSEMBLED_DIR}_old_{stamp}") / target.name
            if not retire:
                new = target.with_name(target.name + ".new")
                shutil.copyfile(local, new)
                if new.stat().st_size != size:
                    raise OSError(f"{new}: copied {new.stat().st_size} of {size} bytes")
                os.replace(new, target)
                written.append(target)
                print(f"    wrote {target} ({size / 1e6:.1f} MB); stages only, replaced", flush=True)
                continue
            if retired.exists():
                raise FileExistsError(f"{retired} exists: the scan was rebuilt today already")
            new = target.with_name(target.name + ".new")
            shutil.copyfile(local, new)
            if new.stat().st_size != size:
                raise OSError(f"{new}: copied {new.stat().st_size} of {size} bytes")
            retired.parent.mkdir(exist_ok=True)
            shutil.move(target, retired)
            new.rename(target)
            written.append(target)
            print(f"    wrote {target} ({size / 1e6:.1f} MB); old: {retired.parent.name}/", flush=True)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("keys", nargs="*", help="scan note keys (default: every ensemble scan note)")
    parser.add_argument("--dry-run", action="store_true", help="analyze and compare; write nothing")
    parser.add_argument("--local", help="write the new HDF5 into this folder only (a check)")
    parser.add_argument("--stages-only", action="store_true",
                        help="run only the stages again, from the scan file this tool made")
    args = parser.parse_args()
    version = code_version()
    if not (args.dry_run or args.local) and (version.endswith("+dirty") or version == "unknown"):
        sys.exit(f"code_version is {version}: commit first, so the files name the code that made them")
    cache = {}
    failed = []
    for key in args.keys or scan_keys():
        start = time.time()
        try:
            scan, old_arrays, old_attrs, h5_path = (restage(key) if args.stages_only
                                                    else rebuild(key, cache))
        except (ValueError, KeyError, OSError) as error:
            print(f"  {key}: FAILED, nothing written: {type(error).__name__}: {error}", flush=True)
            failed.append(key)
            continue
        compare(scan, old_arrays)
        if args.local:
            write(scan, old_attrs, h5_path, version, folder=Path(args.local),
                  retire=not args.stages_only)
        elif not args.dry_run:
            write(scan, old_attrs, h5_path, version, retire=not args.stages_only)
        print(f"  {key}: {time.time() - start:.0f} s", flush=True)
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
