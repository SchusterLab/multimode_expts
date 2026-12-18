"""Move a configuration from the v1 form (`mm.*` under target "") to native keys (docs/labdev/keys.md).

As a labdev job, on a branch made for it (never on the branch people use until a person has looked at the result):

    labdev config branch bf5 rebuild-native-0.40mA rebuild-0.40mA
    labdev submit bf5 mmlab.migrate:native --config rebuild-native-0.40mA --wait [dry_run=true]

The job reads the configuration it runs on, converts it (mmlab.legacy.values_from_mm), checks that the ports would get
exactly the same cfg from the native values (mmlab.legacy.mismatches: every leaf and dataset cell; it refuses
otherwise), writes every native key with ctx.set_param, and sets every `mm.*` value to null (labdev keeps no way to
delete a key; null makes a port on an old commit fail loudly instead of reading stale values). At job end labdev
stores the new version and moves the branch. It touches no instrument. One run records what it did.

`mmlab.migrate:storage_keys` moves a configuration that is native already to the key shapes of the storage phase
(the swap-table polynomials in the gain fraction, under new names; RENAMED below). Same rules: a branch made for it.

Offline, on a stored configuration document (a JSON file {"": {...}, "@setup": {...}} or a tests/data/labdev_config
fixture): `uv run python -m mmlab.migrate FILE` prints the same summary without writing anything.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from . import config, legacy
from .core import keys as K
from .core.device import is_native, values_of


class MigrationRefused(RuntimeError):
    """The native values would not give the ports the cfg they get now."""


def plan(dev: dict) -> dict:
    """ctx.device() of a configuration in the v1 form -> {native, retire, summary}: the native values to write and the
    `mm.*` keys to null. Raises MigrationRefused if the round trip is not exact."""
    if "mm" not in dev:
        raise MigrationRefused("this configuration has no mm.* values")
    mm, wiring = dev["mm"], dev.get("mm_hw")
    native = legacy.values_from_mm(mm)
    bad = legacy.mismatches(config.from_values({"mm": mm}, wiring), legacy.to_v1(native, wiring))
    if bad:
        raise MigrationRefused(f"{len(bad)} v1 value(s) would change, first: {bad[:3]}")
    retire = sorted(k for k in values_of(dev)[""] if k.split(".")[0] == "mm")
    per_kind = Counter(K.kind(t) for t, kv in native.items() for _ in kv)
    summary = dict(native_keys=sum(len(kv) for kv in native.values()), targets=len(native),
                   keys_per_kind=dict(per_kind), retired_mm_keys=len(retire),
                   dropped_multiphoton_keys=sum(1 for k in retire if k.startswith("mm.multiphoton.")),
                   v1_passthrough_keys=sum(1 for t, kv in native.items() for k in kv if K.spec(t, k).v1),
                   round_trip="exact: every v1 leaf and dataset cell (last_update dropped)")
    return dict(native=native, retire=retire, summary=summary)


def native(ctx, dry_run: bool = False) -> dict:
    """labdev job entry: migrate the configuration this job runs on to native keys (see the module docstring)."""
    dev = ctx.device()
    if is_native(dev):
        result = dict(ok=True, note="already native: nothing to do", dry_run=bool(dry_run))
        ctx.save("MigrateNative", {}, result, title="native keys: already there (mmlab.migrate)")
        return result
    p = plan(dev)
    if not dry_run:
        for target, kv in p["native"].items():
            for key, value in kv.items():
                ctx.set_param(key, value, target=target)
        for key in p["retire"]:
            ctx.set_param(key, None, target="")
    result = dict(ok=True, dry_run=bool(dry_run), **p["summary"])
    ctx.save("MigrateNative", {}, result, cfg=dict(native=p["native"], retired=p["retire"]),
             title=("planned: " if dry_run else "") + "configuration moved to native keys (mmlab.migrate)")
    return result


# ---- native -> native: key shapes that changed after the first migration ---------------------------------------------
# 2026-12-18 (phase 3, storage): the swap-table polynomials were carried over in v1 DAC units under their v1 names.
# They are now in the gain fraction under new names; a native branch written before that holds the old keys.
RENAMED = {f"swap.bs_rate_coeffs_{s}": (f"swap.rate_poly_{s}", legacy.POLY) for s in "ge"} | \
    {f"swap.freq_coeffs_{s}": (f"swap.freq_poly_{s}", legacy.POLY) for s in "ge"} | \
    {f"swap.gain_range_{s}": (f"swap.poly_range_{s}", legacy.Elementwise(legacy.GAIN)) for s in "ge"}


def upgrade_plan(values: dict) -> dict:
    """Native values {target: {key: value}} written before a key shape change -> {writes, retire, summary}: the new
    keys to write [(target, key, value)] and the old keys to null [(target, key)]. Empty when there is nothing to do."""
    writes, retire = [], []
    for target, kv in values.items():
        if target.startswith("@"):
            continue
        for key, value in (kv or {}).items():
            if value is None or key not in RENAMED:
                continue
            new, conv = RENAMED[key]
            if kv.get(new) is not None:
                raise MigrationRefused(f"{target}:{key} and {target}:{new} are both set")
            v = conv.fwd(value)
            K.check(target, new, v)
            writes.append((target, new, v))
            retire.append((target, key))
    return dict(writes=writes, retire=retire,
                summary=dict(renamed=len(writes), keys=sorted({k for _, k in retire})))


def storage_keys(ctx, dry_run: bool = False) -> dict:
    """labdev job entry: move a native configuration to the current storage key shapes (RENAMED). Run it only on a
    branch made for it (rebuild-storage-*)."""
    dev = ctx.device()
    if not is_native(dev):
        raise MigrationRefused("not a native configuration: run mmlab.migrate:native first")
    p = upgrade_plan(values_of(dev))
    if not dry_run:
        for target, key, value in p["writes"]:
            ctx.set_param(key, value, target=target)
        for target, key in p["retire"]:
            ctx.set_param(key, None, target=target)
    result = dict(ok=True, dry_run=bool(dry_run), **p["summary"])
    ctx.save("MigrateStorageKeys", {}, result, cfg=dict(writes=p["writes"], retired=p["retire"]),
             title=("planned: " if dry_run else "") + "storage keys moved to the current shapes (mmlab.migrate)")
    return result


def _nest(flat: dict) -> dict:
    out: dict = {}
    for k, v in flat.items():
        *p, last = k.split(".")
        n = out
        for x in p:
            n = n.setdefault(x, {})
        n[last] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("file", help="configuration document as JSON ({'': {...}, '@setup': {...}} or a fixture)")
    a = ap.parse_args(argv)
    with open(a.file) as fh:
        doc = json.load(fh)
    values = doc.get("values", doc)
    wiring = doc.get("mm_hw") or (values.get("@setup") or {}).get("mm_hw")
    dev = dict(_nest(values[""]), mm_hw=wiring)
    p = plan(dev)
    json.dump(p["summary"], sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
