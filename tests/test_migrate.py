"""mmlab.migrate: the job that moves a configuration from the v1 form (mm.*) to native keys, on a fake labdev ctx with
the stored bf5 branches (tests/data/labdev_config). The new document is built the way labdev's worker builds it
(set_param per key, the version stored at job end)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from mmlab import config, legacy, migrate
from mmlab.core import keys as K
from mmlab.core.device import Device, is_native, values_of

DATA = Path(__file__).parent / "data" / "labdev_config"


def nest(static: dict, doc: dict) -> dict:
    """labdev/worker.py Worker.device: the setup with each value nested by the dots of its key."""
    dev = copy.deepcopy(static)
    for target, kv in doc.items():
        for key, value in kv.items():
            node = dev.setdefault(static.get("targets_key", "targets"), {}).setdefault(target, {}) if target else dev
            *path, last = key.split(".")
            for k in path:
                node = node.setdefault(k, {})
            node[last] = value
    return dev


class Ctx:
    """The engine's interface as the job uses it: device(), set_param (into a copy of the document), save."""

    def __init__(self, doc: dict, mm_hw: dict):
        self.doc, self.static = copy.deepcopy(doc), dict(mm_hw=mm_hw, targets_key="targets", backend={"type": "sim"})
        self.saved, self.params = [], []

    def device(self):
        return nest(self.static, self.doc)

    def set_param(self, key, value, target=None):
        self.params.append((target, key, value))
        self.doc.setdefault(target, {})[key] = value

    def save(self, name, data, result, cfg=None, title=None, figure=None, axes=None):
        self.saved.append(dict(name=name, result=result, cfg=cfg, title=title))


def fixture(branch):
    fx = json.loads((DATA / f"bf5-{branch}.json").read_text())
    return fx["values"], fx["mm_hw"]


@pytest.mark.parametrize("branch", ["flux-0.15mA", "flux-0.40mA", "flux-0.45mA"])
def test_migration_job_writes_native_keys_and_retires_mm(branch):
    doc, mm_hw = fixture(branch)
    ctx = Ctx(doc, mm_hw)
    before = config.from_values({"mm": ctx.device()["mm"]}, mm_hw)
    result = migrate.native(ctx)
    assert result["ok"] and not result["dry_run"] and result["dropped_multiphoton_keys"] == 100
    new = ctx.doc
    assert all(v is None for k, v in new[""].items() if k.startswith("mm."))
    assert len([k for k in doc[""] if k.startswith("mm.")]) == result["retired_mm_keys"]
    assert new[""]["mmlab.schema"] == K.SCHEMA_NAME and new[""]["coupler.current"] == before.hw.yoko_coupler.current
    dev = ctx.device()
    assert is_native(dev)
    d = Device.from_values(values_of(dev), mm_hw, strict=True)
    assert d.q.ge.pi().gain == before.device.qubit.pulses.pi_ge.gain[0] / 32766
    assert legacy.mismatches(before, legacy.to_v1(values_of(dev), mm_hw)) == []
    (run,) = ctx.saved
    assert run["name"] == "MigrateNative" and run["result"]["native_keys"] == sum(len(kv) for kv in run["cfg"]["native"].values())
    # a second run on the migrated branch does nothing
    ctx2 = Ctx(new, mm_hw)
    assert migrate.native(ctx2)["note"].startswith("already native") and ctx2.params == []


def test_dry_run_writes_nothing():
    doc, mm_hw = fixture("flux-0.40mA")
    ctx = Ctx(doc, mm_hw)
    r = migrate.native(ctx, dry_run=True)
    assert r["dry_run"] and ctx.params == [] and ctx.doc == doc and ctx.saved[0]["title"].startswith("planned")


def test_refuses_when_the_ports_would_see_a_change(monkeypatch):
    doc, mm_hw = fixture("flux-0.40mA")
    real = legacy.to_v1

    def off_by_one(values, wiring):
        cfg = real(values, wiring)
        cfg.device.qubit.f_ge = [cfg.device.qubit.f_ge[0] + 1e-9]
        return cfg
    monkeypatch.setattr(legacy, "to_v1", off_by_one)
    ctx = Ctx(doc, mm_hw)
    with pytest.raises(migrate.MigrationRefused, match="device.qubit.f_ge"):
        migrate.native(ctx)
    assert ctx.params == []


# ---- native -> native: the storage key shapes (phase 3) ---------------------------------------------------------------
def _old_native(name="flux-0.15mA"):
    """A native document as mmlab.migrate:native wrote it before 2026-12-18: the polynomials under their v1 names, in
    DAC units."""
    fx = json.loads((DATA / f"bf5-{name}.json").read_text())
    new = legacy.values_from_mm(migrate._nest(fx["values"][""])["mm"])
    old = {t: dict(kv) for t, kv in new.items()}
    for oldk, (newk, conv) in migrate.RENAMED.items():
        for t, kv in old.items():
            if newk in kv:
                kv[oldk] = conv.back(kv.pop(newk))
    return new, old, fx["mm_hw"]


def test_upgrade_plan_moves_the_old_polynomial_keys_exactly():
    new, old, _ = _old_native()
    p = migrate.upgrade_plan(old)
    assert p["writes"] and len(p["writes"]) == len(p["retire"]) == 6
    up = {t: dict(kv) for t, kv in old.items()}
    for t, k in p["retire"]:
        up[t].pop(k)
    for t, k, v in p["writes"]:
        up[t][k] = v
    assert up == new
    assert migrate.upgrade_plan(new)["writes"] == []                 # nothing to do on the current shapes
    both = {t: dict(kv) for t, kv in old.items()}
    both["M1-S1"]["swap.rate_poly_g"] = [1.0]
    with pytest.raises(migrate.MigrationRefused):
        migrate.upgrade_plan(both)


def test_storage_keys_job_on_a_fake_ctx():
    new, old, mm_hw = _old_native()
    ctx = Ctx(old, mm_hw)
    r = migrate.storage_keys(ctx, dry_run=True)
    assert r["renamed"] == 6 and ctx.params == []
    r = migrate.storage_keys(ctx)
    assert r["renamed"] == 6
    doc = {t: {k: v for k, v in kv.items() if v is not None} for t, kv in ctx.doc.items()}
    assert doc == new
    assert Device.from_values(doc, mm_hw).unknown == ()


def test_a_job_on_a_branch_with_the_old_key_names_is_refused_at_start():
    """New code on a native branch written before the rename: Device.from_values (every timeline job and node) and
    legacy.to_v1 (every port job through LabdevStation) refuse with the migration to run; after it, both work."""
    from mmlab.core.keys import StaleKeys
    new, old, mm_hw = _old_native()
    with pytest.raises(StaleKeys, match="mmlab.migrate:storage_keys"):
        Device.from_values(old, mm_hw)
    with pytest.raises(StaleKeys, match="mmlab.migrate:storage_keys"):
        legacy.to_v1(old, mm_hw)
    ctx = Ctx(old, mm_hw)
    with pytest.raises(StaleKeys):
        Device.from_ctx(ctx)
    migrate.storage_keys(ctx)
    assert Device.from_ctx(ctx).unknown == ()
    assert legacy.mismatches(legacy.to_v1(new, mm_hw), legacy.to_v1(values_of(ctx.device()), mm_hw)) == []
