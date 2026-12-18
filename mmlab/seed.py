"""The labdev setup description of BF5 for the v2 port, with the calibration as starting values.

    python -m mmlab.seed [--set NAME] [--sim] > bf5.yaml       then (a person)   bin/labdev config import bf5 bf5.yaml

The physical part (backend, instruments, limits, wiring) comes from labdev's devices/bf5.yaml when given (--physical
FILE), else a minimal one; `mm_hw` is the v2 wiring translated port by port from the config set's v1 indices.
The config set becomes native keys (mmlab/core/keys.py, docs/labdev/keys.md) under their targets (`q`, `M1`, `S4`,
`M1-S4`, ...; "" for the whole setup), nested by the dots of each key as a setup file holds them: labdev stores one
value per leaf, each with its own history; `config import` only adds values the store lacks, so measured values are
never overwritten by a seed.
"""
from __future__ import annotations

import argparse
import json
import sys

import yaml

from . import config, legacy


def setup_doc(config_set: str = "preload_current", physical: dict | None = None, sim: bool = False) -> dict:
    from experiments.qsim.mbr_campaign import pinned_config_set
    files = pinned_config_set(config_set)
    v2 = config.from_files(**files)
    doc = dict(physical or {})
    if sim:
        doc["backend"] = {"type": "sim"}
    doc.setdefault("targets_key", "targets")
    doc["mm_hw"] = {"dacs": dict(v2.hw.soc.dacs), "adcs": dict(v2.hw.soc.adcs)}
    doc["mm_hw_report"] = v2._v2_report
    targets = doc.setdefault("targets", {})
    for target, kv in legacy.native(v2).items():
        node = targets.setdefault(target, {})
        for key, value in kv.items():
            *path, last = key.split(".")
            n = node
            for k in path:
                n = n.setdefault(k, {})
            n[last] = value
    return json.loads(json.dumps(doc))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="preload_current", help="pinned config set (tests/data/config_set)")
    ap.add_argument("--physical", help="labdev setup description to start from (devices/bf5.yaml)")
    ap.add_argument("--sim", action="store_true", help="backend sim (MockQickSocV2)")
    a = ap.parse_args(argv)
    phys = yaml.safe_load(open(a.physical)) if a.physical else None
    yaml.safe_dump(setup_doc(a.set, phys, a.sim), sys.stdout, sort_keys=False)


if __name__ == "__main__":
    main()
