"""Equivalence of the storage, Floquet and acceptance decisions: the autocal step evaluations of one code tree on
every stored run of tests/data/storage_fits/runs.json.gz.

    uv run python docs/log/2026-12-18_storage-fits/storage_equivalence.py <tree> <out.json>

<tree>: a directory whose ``experiments/``, ``fitting/`` and ``theory/`` go first on sys.path (a ``git archive`` of
labdev 693ae77 for the old code, the repo root for the new). Each run is evaluated by the step's own ``evaluate``
(``experiments/autocal/_storage``, ``_floquet``, ``_walk``) with a stand-in station (the swap table row of the run's
config snapshot) and a stand-in Experiment (the stored arrays; ``analyze`` recomputes the product fit as
ErrorAmplificationExperiment does). Output: per run ok, the value of the first change, recentre, reason.
``compare.py`` compares two outputs.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

TREE = Path(sys.argv[1]).resolve()
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TREE))

from tools.storage_replay import evaluate  # noqa: E402
from experiments.autocal import _storage  # noqa: E402

assert __import__('pathlib').Path(_storage.__file__).resolve().is_relative_to(TREE), _storage.__file__


def main(out):
    runs = json.load(gzip.open(ROOT / 'tests' / 'data' / 'storage_fits' / 'runs.json.gz', 'rt'))['runs']
    res = {}
    for r in runs:
        try:
            e = evaluate(r)
        except Exception as exc:      # noqa: BLE001 - a record, not a test
            e = dict(error=f'{type(exc).__name__}: {exc}')
        if e is not None:
            res[r['code']] = dict(node=r['node'], branch=r['branch'], autocal_ok=r['autocal_ok'], **e)
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    print(len(res), 'runs ->', out)


if __name__ == '__main__':
    main(sys.argv[2])
