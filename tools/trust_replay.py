"""Replay the trust rules (the ``fitting/`` estimators that the Experiments' analyze() calls) on stored bf5 runs.

Input: the cache that ``tools/trust_fetch.py`` writes (labdev read only; run that first, with the labdev client).
This script needs no labdev: run it in the uv venv of this repo, from the repo root:

    uv run python tools/trust_replay.py [cache_dir] [out_dir]

Output in out_dir (default docs/log/2026-12-13_trust-rules/): ``replay.md`` (one table row per run: experiment, run
code, new ok, reason, key values), ``replay.json`` and one figure per family, ``<Experiment>.png`` (every run: data,
fit, verdict). Runs whose data file does not match their labdev ``datasets`` record (the trust_fetch check) are
listed and skipped.

``estimate(experiment, arrays, expt)`` is the same call each Experiment's analyze() makes, on the stored arrays.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fitting.decay import decay_curve, fit_t1  # noqa: E402
from fitting import readout_efficiency as reff  # noqa: E402
from fitting.rabi import fit_amplitude_rabi, fit_length_rabi  # noqa: E402
from fitting.ramsey import DISPLACEMENT_RAMSEY_TRUST, fit_phase_fringe, fit_ramsey, fringe, ramsey_curve  # noqa: E402
from fitting.single_shot import assess_single_shot  # noqa: E402
from fitting.spectroscopy import fit_lorentzian, fit_resonator, fit_stark_rows  # noqa: E402
from fitting import fitting as fitter  # noqa: E402

CACHE = ROOT / ".trust_cache"
OUT = ROOT / "docs" / "log" / "2026-12-13_trust-rules"
RAMSEYS = ("Ramsey", "CavityModeRamsey", "CavityDisplacementRamsey")


def ramsey_time(arrays, expt):
    """xpts as RamseyFitting uses them: times (1 + N) for an echo Ramsey (expt echoes = [True, N])."""
    t = np.asarray(arrays["xpts"], float)
    echoes = expt.get("echoes")
    if isinstance(echoes, (list, tuple)) and echoes and echoes[0]:
        t = t * (1 + echoes[1])
    return t


def estimate(experiment, arrays, expt):
    """The estimator result of one run, as the Experiment's analyze() computes it (None: no rule)."""
    a = arrays
    if experiment == "Histogram":
        k = "_rot" if "Ig_rot" in a else ""
        return assess_single_shot(a["Ig" + k], a["Qg" + k], a["Ie" + k], a["Qe" + k])
    if experiment == "AmplitudeRabi":
        return fit_amplitude_rabi(a["xpts"], a["avgi"])
    if experiment in RAMSEYS:
        if expt.get("sweep", "wait") == "phase":
            return fit_phase_fringe(a["xpts"], a["avgi"])
        kw = DISPLACEMENT_RAMSEY_TRUST if experiment == "CavityDisplacementRamsey" else {}
        return fit_ramsey(ramsey_time(a, expt), a["avgi"], expt["ramsey_freq"], **kw)
    if experiment == "T1":
        return fit_t1(a["xpts"], a["avgi"], drop_last=True)
    if experiment == "CavityModeT1":
        readout = expt.get("readout", "map")
        return fit_t1(a["xpts"], a["avgi"], model="exp" if readout == "map" else "parity",
                      fock=int(expt.get("fock", 1)))
    if experiment in ("PulseProbeSpectroscopy", "PulseProbeF0g1Spectroscopy"):
        return fit_lorentzian(a["xpts"], a["avgi"])
    if experiment == "ResonatorSpectroscopy":
        return fit_resonator(a["xpts"], a["amps"])
    if experiment == "LengthRabiGeneralF0g1":
        return fit_length_rabi(a["xpts"], a["avgi"])
    if experiment == "ACStarkShiftPulseProbe":
        return fit_stark_rows(a["freqpts"], a["gainpts"], a["avgi"])
    if experiment == "MeasDephasing":
        return dict(reff.assess_dephasing(a["gains"], reff.fit_dephasing(a)), _fit=reff.fit_dephasing(a))
    if experiment == "ReadoutSNR":      # from the shots, or from the per-gain SNR the run stored (the test fixture)
        fit = reff.fit_snr(a) if "Ig" in a else dict(snr=a["snr"], **reff.snr_line(a["gains"], a["snr"]))
        return dict(reff.assess_snr(a["gains"], fit), _snr=fit["snr"])
    return None      # ReadoutLinearity, ReadoutTrace: diagnostics, no rule


KEYVALS = {
    "Histogram": ("fidelity", "separation_widths", "p_e_given_g", "p_g_given_e"),
    "AmplitudeRabi": ("pi_gain", "hpi_gain", "snr"),
    "T1": ("T1", "T1_err", "snr"), "CavityModeT1": ("T1", "T1_err", "snr"),
    "PulseProbeSpectroscopy": ("f0", "width", "snr"), "PulseProbeF0g1Spectroscopy": ("f0", "width", "snr"),
    "ResonatorSpectroscopy": ("f0", "width", "snr"),
    "LengthRabiGeneralF0g1": ("pi_length", "snr", "pts_per_period"),
    "ACStarkShiftPulseProbe": ("shift_max", "shift_max_err", "rows_trusted"),
    "MeasDephasing": ("beta_per_gain2", "beta_per_gain2_err", "beta_max"),
    "ReadoutSNR": ("snr_per_gain", "snr_per_gain_err", "max_dev"),
}
for _e in RAMSEYS:
    KEYVALS[_e] = ("freq", "freq_err", "decay", "snr")


def _fmt(v):
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if not np.isfinite(v):
            return "nan"
        return f"{v:.4g}"
    return str(v)


def plot_run(ax, experiment, a, expt, r):
    if experiment == "Histogram":
        k = "_rot" if "Ig_rot" in a else ""
        rot = np.exp(-1j * np.radians(r["angle_deg"])) if np.isfinite(r["angle_deg"]) else 1
        g = ((np.asarray(a["Ig" + k]) + 1j * np.asarray(a["Qg" + k])) * rot).real
        e = ((np.asarray(a["Ie" + k]) + 1j * np.asarray(a["Qe" + k])) * rot).real
        ax.hist(g, 60, alpha=0.55, label="g")
        ax.hist(e, 60, alpha=0.55, label="e")
        if np.isfinite(r["threshold"]):
            ax.axvline(r["threshold"], color="k", lw=0.8)
        ax.set_xlabel("I along g->e (ADC)")
        return
    if experiment == "ResonatorSpectroscopy":
        x, y = np.asarray(a["xpts"], float), np.asarray(a["amps"], float)
        ax.plot(x, y, ".", ms=2)
        if r.get("_p") is not None and np.all(np.isfinite(r["_p"])) and len(r["_p"]) == 7:
            ax.plot(x[1:-1], fitter.hangerS21func_sloped(x[1:-1], *r["_p"]), "-", lw=1)
        if np.isfinite(r["f0"]):
            ax.axvline(r["f0"], color="k", lw=0.6, ls="--")
        ax.set_xlabel("MHz")
        return
    if experiment == "ACStarkShiftPulseProbe":
        g, f0, f0e = np.asarray(a["gainpts"], float), r["f0"], r["f0_err"]
        ax.pcolormesh(np.asarray(a["freqpts"], float), g, np.asarray(a["avgi"], float), shading="auto")
        ax.errorbar(f0, g, xerr=f0e, fmt="o", color="w", ms=3)
        ax.set_xlabel("MHz")
        return
    if experiment == "MeasDephasing":
        g, fit = np.asarray(a["gains"], float), r["_fit"]
        ax.errorbar(g, fit["coherence"], fit["coherence_err"], fmt=".")
        gg = np.linspace(0, g.max(), 300)
        ax.plot(gg, np.exp(fit["lnC0"] - fit["beta_per_gain2"] * gg ** 2), "-", lw=1)
        ax.set_xlabel("readout gain (DAC)")
        ax.set_ylabel("coherence")
        return
    if experiment == "ReadoutSNR":
        g = np.asarray(a["gains"], float)
        snr = r["_snr"]
        ax.plot(g, snr, "o", ms=3)
        ax.plot([0, g.max()], [0, r["snr_per_gain"] * g.max()], "-", lw=1)
        ax.set_xlabel("readout gain (DAC)")
        ax.set_ylabel("SNR")
        return
    if experiment in RAMSEYS and expt.get("sweep", "wait") == "phase":
        x, y = np.asarray(a["xpts"], float), np.asarray(a["avgi"], float)
        ax.plot(x, y, "o", ms=3)
        xx = np.linspace(x.min(), x.max(), 400)
        ax.plot(xx, fringe(xx, r["fringe_offset"], r["fringe_amp"], r["fringe_phase_deg"]), "-", lw=1)
        return
    y = np.asarray(a["avgi"], float)
    x = ramsey_time(a, expt) if experiment in RAMSEYS else np.asarray(a["xpts"], float)
    ax.plot(x, y, ".", ms=2)
    p = r.get("_p")
    if p is None or not np.all(np.isfinite(p)):
        return
    xx = np.linspace(x.min(), x.max(), 2000)
    if experiment in RAMSEYS:
        ax.plot(xx, ramsey_curve(xx, p, r["envelope"]), "-", lw=0.8)
    elif experiment in ("AmplitudeRabi", "LengthRabiGeneralF0g1"):
        ax.plot(xx, fitter.decaysin(xx, *p), "-", lw=1)
        pi = r.get("pi_gain", r.get("pi_length"))
        if np.isfinite(pi):
            ax.axvline(pi, color="k", lw=0.6, ls="--")
    elif experiment in ("T1", "CavityModeT1"):
        ax.plot(xx, decay_curve(xx, p, r["model"], r["fock"]), "-", lw=1)
    else:
        ax.plot(xx, fitter.lorfunc(xx, *p), "-", lw=1)
        ax.axvline(r["f0"], color="k", lw=0.6, ls="--")


def replay(cache=CACHE, out=OUT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cache, out = Path(cache), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((cache / "runs.json").read_text())
    rows, skipped, fams = [], [], {}
    for m in meta:
        if m.get("data_mismatch"):
            skipped.append(m)
            continue
        with np.load(cache / f"{m['code']}.npz") as z:
            a = {k: z[k] for k in z.files}
        r = estimate(m["experiment"], a, m["expt"])
        if r is None:
            continue
        row = dict(experiment=m["experiment"], code=m["code"], started=m["started_at"][:16], ok=bool(r["ok"]),
                   reason=r["reason"] or "", **{k: r.get(k) for k in KEYVALS[m["experiment"]]})
        rows.append(row)
        fams.setdefault(m["experiment"], []).append((m, a, r))

    for ex, runs in fams.items():
        n = len(runs)
        nc = min(4, n)
        nr = (n + nc - 1) // nc
        fig, axs = plt.subplots(nr, nc, figsize=(4.2 * nc, 2.9 * nr), squeeze=False)
        for ax in axs.flat[n:]:
            ax.axis("off")
        for ax, (m, a, r) in zip(axs.flat, runs):
            plot_run(ax, ex, a, m["expt"], r)
            vals = ", ".join(f"{k}={_fmt(r.get(k))}" for k in KEYVALS[ex][:3])
            verdict = "OK" if r["ok"] else "NOT OK: " + r["reason"][:60]
            ax.set_title(f"{m['code']} {m['started_at'][5:16]}\n{verdict}\n{vals}", fontsize=7,
                         color="darkgreen" if r["ok"] else "firebrick")
            ax.tick_params(labelsize=6)
        fig.suptitle(f"{ex}: {sum(r['ok'] for _, _, r in runs)} ok / {n} runs", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{ex}.png", dpi=80)
        plt.close(fig)

    lines = ["| experiment | run | started | new ok | reason | key values |", "|---|---|---|---|---|---|"]
    for row in rows:
        vals = ", ".join(f"{k}={_fmt(row[k])}" for k in KEYVALS[row["experiment"]])
        lines.append(f"| {row['experiment']} | {row['code']} | {row['started']} | {'yes' if row['ok'] else 'no'} | "
                     f"{row['reason'].replace('|', '/')} | {vals} |")
    summary = {}
    for row in rows:
        s = summary.setdefault(row["experiment"], [0, 0])
        s[0 if row["ok"] else 1] += 1
    head = ["| experiment | ok | not ok |", "|---|---|---|"] + [f"| {k} | {v[0]} | {v[1]} |" for k, v in summary.items()]
    skip = [f"- {m['experiment']} {m['code']} ({m['started_at'][:16]}, {m.get('data_path')}): {m['data_mismatch']}"
            for m in skipped]
    text = ("## Summary\n\n" + "\n".join(head) + "\n\n## Runs\n\n" + "\n".join(lines) +
            f"\n\n## Skipped: data file does not match the run's datasets record ({len(skipped)})\n\n" + "\n".join(skip)
            + "\n")
    (out / "replay.md").write_text(text)
    (out / "replay.json").write_text(json.dumps(
        [{k: (v if not isinstance(v, (np.floating, np.integer)) else float(v)) for k, v in row.items()} for row in rows],
        indent=1, default=float))
    return summary, len(skipped)


if __name__ == "__main__":
    args = sys.argv[1:]
    print(replay(*(args + [CACHE, OUT][len(args):])))
