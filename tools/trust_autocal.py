"""Cross-check: run the trust-rule estimators on the stored autocal runs and compare with autocal's own verdict.

Input: the cache that ``tools/trust_fetch.py autocal`` writes (labdev read only). This script needs no labdev: run it
in the uv venv of this repo, from the repo root:

    uv run python tools/trust_autocal.py [cache_dir] [out_dir]

The node -> estimator map is ``tools/trust_fetch.py: AUTOCAL``. The estimator gets the same arrays and expt config
as for an mmlab run of that family (``trust_replay.estimate``). autocal's verdict is ``runs.ok``; its checks are in
``experiments/autocal/_checks.py`` on branch labdev-autocal-night (fit quality, plus for some nodes a limit on the
change from the old value, which the estimators do not have).

Output in out_dir (default docs/log/2026-12-14_trust-autocal/): ``autocal.md`` (agreement per node, then one row
per run), ``autocal.json`` and ``disagreements.png`` (data, fit, both verdicts, for each run where they differ).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from trust_replay import KEYVALS, _fmt, estimate, plot_run, readout_levels  # noqa: E402

CACHE = ROOT / ".trust_cache" / "autocal"
OUT = ROOT / "docs" / "log" / "2026-12-14_trust-autocal"
# (autocal result key, estimator key) of the value both report
VALUE = {"Histogram": ("fid", "fidelity"), "ResonatorSpectroscopy": ("fit_freq", "f0"),
         "PulseProbeSpectroscopy": ("x0", "f0"), "AmplitudeRabi": ("pi", "pi_gain"), "Ramsey": ("freq", "freq"),
         "T1": ("T", "T1"), "LengthRabiGeneralF0g1": ("pi", "pi_length")}


def node_group(node: str) -> str:
    """autocal.storage.M1-S3.spec -> storage.*.spec; autocal.ladder.g0-e0.ramsey -> ladder.*.ramsey."""
    parts = node.split(".")[1:]
    if parts[0] in ("storage", "ladder") and len(parts) == 3:
        return f"{parts[0]}.*.{parts[2]}"
    return ".".join(parts)


def compare(cache=CACHE, out=OUT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cache, out = Path(cache), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((cache / "runs.json").read_text())
    rows, skipped, diffs = [], [], []
    for m in meta:
        if m.get("data_mismatch"):
            skipped.append(m)
            continue
        with np.load(cache / f"{m['code']}.npz") as z:
            a = {k: z[k] for k in z.files}
        fam = m["experiment"]
        try:
            r = estimate(fam, a, m["expt"], readout_levels(m.get("readout")))
        except KeyError as e:  # arrays the estimator needs are not stored
            skipped.append(dict(m, data_mismatch=f"array {e} not stored"))
            continue
        ka, ke = VALUE[fam]
        res = m["result"]
        row = dict(node=m["node"], group=node_group(m["node"]), family=fam, code=m["code"],
                   started=m["started_at"][:16], autocal_ok=bool(m["autocal_ok"]), new_ok=bool(r["ok"]),
                   autocal_reason=str(res.get("reason", "")), new_reason=r["reason"] or r.get("note", ""),
                   autocal_value=res.get(ka), new_value=r.get(ke))
        row["agree"] = row["autocal_ok"] == row["new_ok"]
        rows.append(row)
        if not row["agree"]:
            diffs.append((m, a, r, row))

    if diffs:
        n = len(diffs)
        nc = min(4, n)
        nr = (n + nc - 1) // nc
        fig, axs = plt.subplots(nr, nc, figsize=(4.4 * nc, 3.1 * nr), squeeze=False)
        for ax in axs.flat[n:]:
            ax.axis("off")
        for ax, (m, a, r, row) in zip(axs.flat, diffs):
            plot_run(ax, m["experiment"], a, m["expt"], r)
            ax.set_title(f"{m['code']} {row['node'][8:]}\nautocal {'ok' if row['autocal_ok'] else 'NOT ok'}"
                         f"{': ' + row['autocal_reason'][:40] if row['autocal_reason'] else ''}\n"
                         f"new {'ok' if row['new_ok'] else 'NOT ok: ' + row['new_reason'][:55]}", fontsize=6.5)
            ax.tick_params(labelsize=6)
        fig.suptitle(f"autocal vs trust rules: {n} runs where the verdicts differ", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "disagreements.png", dpi=80)
        plt.close(fig)

    groups = {}
    for row in rows:
        g = groups.setdefault((row["group"], row["family"]), dict(n=0, both_ok=0, both_not=0, only_autocal=0,
                                                                  only_new=0))
        g["n"] += 1
        g["both_ok" if row["autocal_ok"] and row["new_ok"] else "both_not" if not (row["autocal_ok"] or row["new_ok"])
          else "only_autocal" if row["autocal_ok"] else "only_new"] += 1
    head = ["| autocal node | estimator | runs | both ok | both not ok | ok only by autocal | ok only by new rule |",
            "|---|---|---|---|---|---|---|"]
    for (g, fam), c in groups.items():
        head.append(f"| {g} | {fam} | {c['n']} | {c['both_ok']} | {c['both_not']} | {c['only_autocal']} | "
                    f"{c['only_new']} |")
    tot = {k: sum(c[k] for c in groups.values()) for k in ("n", "both_ok", "both_not", "only_autocal", "only_new")}
    head.append(f"| **all** | | {tot['n']} | {tot['both_ok']} | {tot['both_not']} | {tot['only_autocal']} | "
                f"{tot['only_new']} |")
    lines = ["| node | run | started | autocal | new | autocal value | new value | autocal reason | new reason |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in sorted(rows, key=lambda r: (r["agree"], r["node"], r["started"])):
        mark = "" if row["agree"] else " **differ**"
        lines.append(f"| {row['node'][8:]}{mark} | {row['code']} | {row['started']} | "
                     f"{'ok' if row['autocal_ok'] else 'no'} | {'ok' if row['new_ok'] else 'no'} | "
                     f"{_fmt(row['autocal_value'])} | {_fmt(row['new_value'])} | "
                     f"{row['autocal_reason'].replace('|', '/')} | {row['new_reason'].replace('|', '/')} |")
    skip = [f"- {m.get('node')} {m['code']} ({m['started_at'][:16]}, {m.get('data_path')}): {m['data_mismatch']}"
            for m in skipped]
    text = ("## Agreement per node\n\n" + "\n".join(head) + "\n\n## Runs (disagreements first)\n\n" + "\n".join(lines)
            + f"\n\n## Skipped ({len(skipped)})\n\n" + "\n".join(skip) + "\n")
    (out / "autocal.md").write_text(text)
    (out / "autocal.json").write_text(json.dumps(rows, indent=1, default=float))
    return tot, len(skipped)


if __name__ == "__main__":
    args = sys.argv[1:]
    print(compare(*(args + [CACHE, OUT][len(args):])))
