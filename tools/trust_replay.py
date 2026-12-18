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

from fitting.chevron import STORAGE_FIT, TRUST_STORAGE, assess_chevron, check_chevron, fit_chevron  # noqa: E402
from fitting.contract import curve, judge  # noqa: E402
from fitting.error_amplification import TRUST as EA_TRUST  # noqa: E402
from fitting.error_amplification import check_error_amplification, ea_product, fit_error_amplification  # noqa: E402
from fitting.storage import STARK_TRUST, check_stark_phase  # noqa: E402
from fitting.decay import assess_t1  # noqa: E402
from fitting.parity import assess_parity_revival, assess_vacuum_width  # noqa: E402
from fitting.rabi import assess_amplitude_rabi, assess_length_rabi  # noqa: E402
from fitting.ramsey import (  # noqa: E402
    DISPLACEMENT_RAMSEY_TRUST,
    assess_phase_fringe,
    assess_ramsey,
)
from fitting.single_shot import assess_single_shot  # noqa: E402
from fitting.spectroscopy import assess_lorentzian, assess_resonator  # noqa: E402

CACHE = ROOT / ".trust_cache"
OUT = ROOT / "docs" / "log" / "2026-12-13_trust-rules"
RAMSEYS = ("Ramsey", "CavityModeRamsey", "CavityDisplacementRamsey", "CavityRamsey")


def ramsey_time(arrays, expt):
    """xpts as RamseyFitting uses them: times (1 + N) for an echo Ramsey (expt echoes = [True, N])."""
    t = np.asarray(arrays["xpts"], float)
    echoes = expt.get("echoes")
    if isinstance(echoes, (list, tuple)) and echoes and echoes[0]:
        t = t * (1 + echoes[1])
    return t


def readout_levels(readout):
    """(Ig, Ie) of qubit 0 from a run's stored device readout record, or None when it has no calibration."""
    try:
        return float(np.ravel(readout["Ig"])[0]), float(np.ravel(readout["Ie"])[0])
    except (KeyError, TypeError, IndexError, ValueError):
        return None


def ea_final_state(expt):
    """The readout state of a right pulse (ErrorAmplificationExperiment's expected_final_state, standard pulses)."""
    kind, transition = (list(expt.get("pulse_type") or ["", ""]) + ["", ""])[:2]
    if kind == "qubit":
        return "g"
    if kind == "multiphoton":
        return "e" if str(transition)[:1] == "f" else "g"
    return "e"


def estimate(experiment, arrays, expt, levels=None):
    """The estimator result of one run, as the Experiment's analyze() computes it (None: no rule). levels: the run's
    readout (Ig, Ie), ``readout_levels(meta["readout"])``."""
    a = arrays
    if experiment == "Histogram":
        k = "_rot" if "Ig_rot" in a else ""
        return assess_single_shot(a["Ig" + k], a["Qg" + k], a["Ie" + k], a["Qe" + k])
    if experiment == "AmplitudeRabi":
        return assess_amplitude_rabi(a["xpts"], a["avgi"])
    if experiment in RAMSEYS:
        if expt.get("sweep", "wait") == "phase":
            return assess_phase_fringe(a["xpts"], a["avgi"])
        kw = DISPLACEMENT_RAMSEY_TRUST if experiment == "CavityDisplacementRamsey" else {}
        return assess_ramsey(ramsey_time(a, expt), a["avgi"], expt["ramsey_freq"], **kw)
    if experiment == "T1":
        return assess_t1(a["xpts"], a["avgi"], drop_last=True)
    if experiment == "CavityModeT1":
        readout = expt.get("readout", "map")
        return assess_t1(a["xpts"], a["avgi"], model="exp" if readout == "map" else "parity",
                      fock=int(expt.get("fock", 1)))
    if experiment in ("PulseProbeSpectroscopy", "PulseProbeF0g1Spectroscopy"):
        return assess_lorentzian(a["xpts"], a["avgi"])
    if experiment == "ResonatorSpectroscopy":
        return assess_resonator(a["xpts"], a["amps"])
    if experiment == "LengthRabiGeneralF0g1":
        if np.ndim(a["avgi"]) == 2 and "freq_sweep" in a:          # the 2D chevron
            t = a["xpts"][0] if np.ndim(a["xpts"]) > 1 else a["xpts"]
            return assess_chevron(a["freq_sweep"], t, a["avgi"])
        return assess_length_rabi(a["xpts"], a["avgi"], levels=levels)
    if experiment == "ParityDelay":
        return assess_parity_revival(a["xpts"], a["avgi"])
    if experiment == "T1Cavity":
        return assess_t1(a["xpts"], a["avgi"], drop_last=True)
    if experiment == "ParityFreq":
        return assess_lorentzian(a["xpts"], a["avgi"], drop_ends=False)
    if experiment == "ParityGain":
        return assess_vacuum_width(a["xpts"][:len(a["parity"])], a["parity"], g2a_start=expt.get("gain_to_alpha"))
    if experiment == "SidebandGeneral":
        if np.ndim(a["avgi"]) == 2 and "freq_sweep" in a:          # the storage chevron
            t = a["xpts"][0] if np.ndim(a["xpts"]) > 1 else a["xpts"]
            r = fit_chevron(a["freq_sweep"], t, a["avgi"], **STORAGE_FIT)
            return judge(r, check_chevron(r, **TRUST_STORAGE)) if r["ok"] else r
        return assess_length_rabi(a["xpts"], a["avgi"], levels=levels)
    if experiment == "FluxSpectroscopyF0g1":
        return assess_lorentzian(a["xpts"], a["avgi"], drop_ends=False)
    if experiment == "SidebandT1General":
        return assess_t1(a["xpts"], a["avgi"], drop_last=True)
    if experiment == "QsimCavityT2":
        return assess_ramsey(a["xpts"], a["avgi"], expt["ramsey_freq"])
    if experiment in ("ErrorAmplification", "SidebandStarkAmplification") and levels is not None:
        stark = experiment == "SidebandStarkAmplification"
        x = a["xpts"] if stark else a["x_pts"]
        state = "g" if stark else (expt.get("state_fin") or ea_final_state(expt))
        r = fit_error_amplification(x, ea_product(a["avgi"], levels, state), periodic=stark or bool(expt.get("periodic")))
        if not r["ok"]:
            return r
        why = check_stark_phase(r, x, **STARK_TRUST) if stark else check_error_amplification(r, **EA_TRUST)[0]
        return judge(dict(r), why)
    return None


KEYVALS = {
    "Histogram": ("fidelity", "separation_widths", "p_e_given_g", "p_g_given_e"),
    "AmplitudeRabi": ("pi_gain", "hpi_gain", "snr"),
    "T1": ("T1", "T1_err", "snr"), "CavityModeT1": ("T1", "T1_err", "snr"),
    "PulseProbeSpectroscopy": ("f0", "width", "snr"), "PulseProbeF0g1Spectroscopy": ("f0", "width", "snr"),
    "ResonatorSpectroscopy": ("f0", "width", "snr"),
    "LengthRabiGeneralF0g1": ("pi_length", "snr", "pts_per_period", "depth"),
    "ParityDelay": ("revival_time", "chi", "snr"), "T1Cavity": ("T1", "T1_err", "snr"),
    "ParityFreq": ("f0", "width", "snr"), "ParityGain": ("gain_to_alpha", "gain_to_alpha_err", "contrast"),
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
        ax.plot(x[1:-1], curve(r, x[1:-1]), "-", lw=1)
        if np.isfinite(r["f0"]):
            ax.axvline(r["f0"], color="k", lw=0.6, ls="--")
        ax.set_xlabel("MHz")
        return
    if experiment in RAMSEYS and expt.get("sweep", "wait") == "phase":
        x, y = np.asarray(a["xpts"], float), np.asarray(a["avgi"], float)
        ax.plot(x, y, "o", ms=3)
        xx = np.linspace(x.min(), x.max(), 400)
        ax.plot(xx, curve(r, xx), "-", lw=1)
        return
    y = np.asarray(a["avgi"], float)
    x = ramsey_time(a, expt) if experiment in RAMSEYS else np.asarray(a["xpts"], float)
    ax.plot(x, y, ".", ms=2)
    xx = np.linspace(x.min(), x.max(), 2000)
    ax.plot(xx, curve(r, xx), "-", lw=0.8)
    for k in ("pi_gain", "pi_length", "f0"):
        if np.isfinite(r.get(k, np.nan)):
            ax.axvline(r[k], color="k", lw=0.6, ls="--")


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
        r = estimate(m["experiment"], a, m["expt"], readout_levels(m.get("readout")))
        if r is None:
            continue
        row = dict(experiment=m["experiment"], code=m["code"], started=m["started_at"][:16], ok=bool(r["ok"]),
                   reason=r["reason"] or r.get("note", ""), **{k: r.get(k) for k in KEYVALS[m["experiment"]]})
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
