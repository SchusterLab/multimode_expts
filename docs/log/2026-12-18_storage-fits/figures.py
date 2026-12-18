"""Figure of the storage-fits record (docs/log/2026-12-18_storage-fits.md), from the fixtures only:

    uv run python docs/log/2026-12-18_storage-fits/figures.py old.json

old.json: the output of storage_equivalence.py on labdev 693ae77 (the chevron values of the old code).
Panels: (a) storage chevron f0, new - old; (b) the mirror quality of the stored coarse frequency scans and of noise
rows, with the finding-17 limit; (c) the Floquet seed rule against the calibrated 0.15 mA values; (d) the shift model
of 0.40 mA M1-S6 and the chevron window of cdk79.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from fitting.storage import fit_swap_ea  # noqa: E402
from theory.storage_seeds import (  # noqa: E402
    floquet_freq,
    floquet_gain,
    swap_freq_at_gain,
)
from tools.storage_replay import evaluate  # noqa: E402

runs = json.load(gzip.open(ROOT / "tests/data/storage_fits/runs.json.gz", "rt"))["runs"]
tables = json.loads((ROOT / "tests/data/storage_fits/tables.json").read_text())["branches"]
old = json.loads(Path(sys.argv[1]).read_text())
fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) chevrons
codes, d = [], []
for r in runs:
    if r["family"] == "Chevron" and old[r["code"]]["ok"]:
        e = evaluate(r)
        codes.append(r["code"])
        d.append(1e3 * (e["value"] - old[r["code"]]["value"]))
ax[0, 0].bar(range(len(d)), d, color="#2a78d6")
ax[0, 0].set_xticks(range(len(d)), codes, rotation=60, fontsize=7)
ax[0, 0].set_ylabel("f0 new - old (kHz)")
ax[0, 0].set_title("(a) accepted storage chevrons: rate-fit f0, new row fit", fontsize=9)

# (b) mirror quality
q_ok, q_fb, q_noise = [], [], []
for r in runs:
    if r["family"] == "SwapEA" and "ea_freq" in r["node"] and "wide" not in r["node"]:
        a = {k: np.asarray(v, float) for k, v in r["arrays"].items()}
        f = fit_swap_ea(a["x_pts"], a["prod_avgi"], a["avgi"])
        how = r["stored"].get("how")
        (q_fb if how == "symmetry" else q_ok).append(f["mirror_corr"])
x = np.linspace(0, 1, 75)
for s in range(200):
    rows = 0.5 + 0.2 * np.random.default_rng(s).normal(size=(7, 75))
    prod = np.clip(np.prod(rows, axis=0), 1e-6, None)
    q_noise.append(fit_swap_ea(x, prod / prod.max(), rows)["mirror_corr"])
bins = np.linspace(-0.2, 1.0, 49)
ax[0, 1].hist(q_ok, bins, alpha=0.6, label="stored scans (product fit)")
ax[0, 1].hist(q_fb, bins, alpha=0.9, label="stored scans that used the fallback")
ax[0, 1].hist(q_noise, bins, alpha=0.5, label="noise rows (200 seeds)")
ax[0, 1].axvline(0.75, color="k", ls="--", label="min_mirror_corr 0.75")
ax[0, 1].set_xlabel("mirror quality")
ax[0, 1].legend(fontsize=8)
ax[0, 1].set_title("(b) finding 17: the mirror-centre fallback needs a symmetric pattern", fontsize=9)

# (c) Floquet seed at 0.15 mA
st, fl = tables["flux-0.15mA"]["last"]["storage"], tables["flux-0.15mA"]["last"]["floquet"]
lines = {v["row"]: v for v in tables["flux-0.15mA"]["spec_lines"]}
ks = range(1, 8)
g = [floquet_gain(st[f"M1-S{k}"]["gain"], st[f"M1-S{k}"]["pi"], fl[f"M1-S{k}"]["pi_frac"], fl[f"M1-S{k}"]["length"],
                  fl[f"M1-S{k}"]["ramp_sigma"]) / fl[f"M1-S{k}"]["gain"] - 1 for k in ks]
ax[1, 0].bar([k - 0.2 for k in ks], [100 * v for v in g], 0.4, label="gain: rule / calibrated - 1 (%)")
fk = [k for k in ks if f"M1-S{k}" in lines]
ff = [1e3 * (floquet_freq(lines[f"M1-S{k}"]["weak"], lines[f"M1-S{k}"]["gain"], st[f"M1-S{k}"]["freq"],
                          st[f"M1-S{k}"]["gain"], fl[f"M1-S{k}"]["gain"]) - fl[f"M1-S{k}"]["freq"]) for k in fk]
ax[1, 0].bar([k + 0.2 for k in fk], ff, 0.4, label="frequency: rule - calibrated (kHz)")
ax[1, 0].set_xticks(list(ks), [f"S{k}" for k in ks])
ax[1, 0].axhline(0, color="k", lw=0.8)
ax[1, 0].legend(fontsize=8)
ax[1, 0].set_title("(c) Floquet seed rule against the calibrated 0.15 mA table", fontsize=9)

# (d) S6 shift model at 0.40 mA
pts = [(1500, 1247.067), (3000, 1247.425)]
gg = np.linspace(0, 8000, 200)
ax[1, 1].plot(gg, swap_freq_at_gain(pts, gg), "-", label="f0 + a g^2 through the two chevrons")
ax[1, 1].plot(*zip(*pts), "o", label="chevron f0 (cc4hh, c7mqr.2)")
ax[1, 1].plot([2987], [1247.4218], "s", label="converged EA (cgb5v)")
ax[1, 1].fill_between([7300, 7372], 1246.52, 1247.72, color="0.7", label="cdk79 window at gain 7336 (failed)")
ax[1, 1].set_xlabel("swap gain")
ax[1, 1].set_ylabel("M1-S6 swap frequency (MHz)")
ax[1, 1].legend(fontsize=8)
ax[1, 1].set_title("(d) finding 15: the swap moves with the gain squared", fontsize=9)
fig.tight_layout()
out = Path(__file__).with_name("storage_fits.png")
fig.savefig(out, dpi=110)
print(out)
