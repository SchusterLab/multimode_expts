"""The multimode cfg (`hw`, `device`, `aliases`, datasets attached) for v2 programs, built without MultimodeStation.

Two sources, one shape:
  * files: the four configs the station loads (hardware YAML, multiphoton YAML, M1-storage and Floquet swap CSVs),
    e.g. a pinned set (`pinned()`, tests) or a config version from pippin's archive;
  * labdev: the setup's values (`from_values`): `mm.hardware` (the hardware config document), `mm.multiphoton`,
    `mm.storage_swap_csv` and `mm.floquet_swap_csv` (the CSV text, byte for byte), with `mm_hw` from the setup
    description as the v2 wiring. A job updates one field with ctx.set_param("mm.hardware.device.qubit.f_ge", [...]).

`hw.soc` is always replaced by the v2 wiring: from the setup description when given, else translated port by port
from the v1 indices (mmlab/hw.py). Gains, frequencies and lengths stay in the units of the v1 config.
"""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import yaml

from slab import AttrDict

from . import hw as HW


def _datasets(storage_path: Path, floquet_path: Path):
    from experiments.dataset import FloquetStorageSwapDataset, StorageManSwapDataset
    out = (StorageManSwapDataset(storage_path.name, storage_path.parent),
           FloquetStorageSwapDataset(floquet_path.name, floquet_path.parent))
    for ds in out:
        # pandas >= 3 reads text columns as its string dtype, and MMDataset.update_value writes datetime.now() into
        # `last_update`, which that dtype refuses (TypeError). The repository pins pandas < 3; labdev's environment
        # has 3.x. An object column takes both and writes the same CSV text.
        if "last_update" in ds.df.columns:
            ds.df["last_update"] = ds.df["last_update"].astype(object)
    return out


def attach(cfg: AttrDict, ds_storage, ds_floquet, multiphoton: dict | None = None) -> AttrDict:
    cfg.device.storage._ds_storage = ds_storage
    cfg.device.storage._ds_floquet = ds_floquet
    if multiphoton is not None:
        cfg._multiphoton = AttrDict(multiphoton)
    return cfg


def to_v2(cfg: AttrDict, wiring: dict | None = None, v1_soccfg: dict | None = None, v2_soccfg: dict | None = None):
    """-> (cfg with hw.soc on the v2 image, report). `wiring` (a v2 hw.soc, e.g. the setup's mm_hw) wins."""
    cfg = AttrDict(cfg)
    if wiring is not None:
        cfg.hw.soc = AttrDict(copy.deepcopy(wiring))
        return cfg, {"source": "setup description"}
    v1 = v1_soccfg or HW.load_soccfg(HW.V1_SNAPSHOT)
    v2 = v2_soccfg or HW.load_soccfg(HW.V2_SNAPSHOT)
    soc, report = HW.translate(dict(cfg.hw.soc), v1, v2)
    cfg.hw.soc = AttrDict(soc)
    return cfg, report


def from_files(hardware_config, multiphoton_config, storage_man_file, floquet_file, **v2kw) -> AttrDict:
    hw_path, mp_path = Path(hardware_config), Path(multiphoton_config)
    cfg = AttrDict(yaml.safe_load(hw_path.read_text()))
    ds_s, ds_f = _datasets(Path(storage_man_file), Path(floquet_file))
    cfg = attach(cfg, ds_s, ds_f, yaml.safe_load(mp_path.read_text()))
    cfg, report = to_v2(cfg, **v2kw)
    cfg._v2_report = report
    return cfg


def pinned(name: str = "preload_current", **v2kw) -> AttrDict:
    """A committed config set (tests/data/config_set): what the v1 golden tests compile."""
    from experiments.qsim.mbr_campaign import pinned_config_set
    return from_files(**pinned_config_set(name), **v2kw)


def from_values(values: dict, wiring: dict | None, workdir: Path | None = None) -> AttrDict:
    """From labdev values: `values["mm"]` = {hardware, multiphoton, storage_swap_csv, floquet_swap_csv}.
    The CSV text is written to `workdir` (a job's scratch directory) because the dataset classes read files."""
    mm = values["mm"]
    cfg = AttrDict(copy.deepcopy(mm["hardware"]))
    d = Path(workdir or tempfile.mkdtemp(prefix="mmlab-"))
    d.mkdir(parents=True, exist_ok=True)
    sp, fp = d / "storage_swap.csv", d / "floquet_swap.csv"
    sp.write_text(mm["storage_swap_csv"])
    fp.write_text(mm["floquet_swap_csv"])
    ds_s, ds_f = _datasets(sp, fp)
    cfg = attach(cfg, ds_s, ds_f, mm.get("multiphoton"))
    cfg, report = to_v2(cfg, wiring=wiring)
    cfg._v2_report = report
    return cfg


def values_from_files(hardware_config, multiphoton_config, storage_man_file, floquet_file) -> dict:
    """The labdev values for a config set (the seed of a setup's `mm` values): the documents as they are."""
    return {"mm": {
        "hardware": yaml.safe_load(Path(hardware_config).read_text()),
        "multiphoton": yaml.safe_load(Path(multiphoton_config).read_text()),
        "storage_swap_csv": Path(storage_man_file).read_text(),
        "floquet_swap_csv": Path(floquet_file).read_text(),
    }}
