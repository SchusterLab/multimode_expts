"""Old against new on the stored M1 autocal runs (tests/data/m1_fits/runs.json): the values and decisions autocal stored
then, and those of the estimators on the contract now. Writes equivalence.txt, chevrons.png and t1_ef.png next to this
file. Run from the repo root: uv run python docs/log/2026-12-18_m1-fits/m1_equivalence.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.autocal import _checks as chk  # noqa: E402
from fitting.chevron import fit_chevron  # noqa: E402
from fitting.decay import fit_t1, fit_t1_ef  # noqa: E402
from fitting.error_amplification import fit_n1_map  # noqa: E402
from fitting.fit_display_classes import ChevronFitting  # noqa: E402
from fitting.models import exp_decay, exp_decay2, rabi_rate  # noqa: E402
from fitting.parity import fit_parity_revival, fit_vacuum_width  # noqa: E402
from fitting.ramsey import AUTOCAL as RAMSEY_AUTOCAL  # noqa: E402
from fitting.ramsey import check_ramsey, fit_ramsey
from fitting.spectroscopy import fit_lorentzian  # noqa: E402

RUNS = json.loads((ROOT / "tests" / "data" / "m1_fits" / "runs.json").read_text())["runs"]


def A(r):
    return {k: np.asarray(v, float) for k, v in r["arrays"].items()}


def principal(z):
    zc = z - z.mean()
    w = np.linalg.eigh(np.cov(np.stack([zc.real, zc.imag])))[1][:, -1]
    return zc.real * w[0] + zc.imag * w[1] + (z.mean() * (w[0] - 1j * w[1])).real


def main():
    lines, changed = [], []
    n1 = {(r["code"].split(".")[0], r["node"].split(".")[2]): r["stored"]["median"] for r in RUNS if r["family"] == "N1Map"}
    chev = [r for r in RUNS if r["family"] == "Chevron"]
    lines.append("## Ladder chevron: old rule (row of largest contrast, ChevronFitting) against f0 of the rate fit")
    lines.append("run | node | autocal ok | old best | old now | new f0 +- err | new ok | N=1 map of the run")
    fig, axs = plt.subplots(len(chev), 2, figsize=(11, 2.8 * len(chev)))
    for (a1, a2), r in zip(axs, chev):
        a = A(r)
        old = ChevronFitting(frequencies=a["freq_sweep"], time=a["xpts"], response_matrix=a["avgi"])
        old.analyze()
        old_best = float(old.results["best_frequency_contrast"])
        fit = fit_chevron(a["freq_sweep"], a["xpts"], a["avgi"])
        ok, info = chk.chevron(fit)
        ref = n1.get((r["code"].split(".")[0], r["node"].split(".")[2]))
        lines.append(f"{r['code']} | {r['node'][8:]} | {r['autocal_ok']} | {r['stored']['best']:.4f} | {old_best:.4f} | "
                     f"{fit['f0']:.4f} +- {fit['f0_err']:.4f} | {ok} {info.get('reason', '')} | "
                     f"{'' if ref is None else f'{ref:.4f}'}")
        if ok != r["autocal_ok"]:
            changed.append(f"{r['code']} {r['node']}: autocal {r['autocal_ok']} -> {ok} ({info.get('reason', 'ok')})")
        a1.pcolormesh(a["xpts"], a["freq_sweep"], a["avgi"], shading="auto")
        a1.axhline(r["stored"]["best"], color="r", ls="--", label="old: largest contrast")
        if np.isfinite(fit["f0"]):
            a1.axhline(fit["f0"], color="w", label="new: rate fit f0")
        if ref is not None:
            a1.axhline(ref, color="c", ls=":", label="N = 1 map (later in the run)")
        a1.legend(fontsize=6)
        a1.set_title(f"{r['code']} {r['node'][8:]}", fontsize=8)
        rows = fit["_rows"]
        a2.plot(rows["freq"], rows["rate"], "o", mfc="none")
        a2.plot(rows["freq"][rows["used"]], rows["rate"][rows["used"]], "o")
        if fit["ok"]:
            ff = np.linspace(a["freq_sweep"].min(), a["freq_sweep"].max(), 200)
            a2.plot(ff, rabi_rate(ff, fit["f0"], fit["rabi"]))
        a2.set_ylabel("row rate (MHz)", fontsize=7)
        a2.set_title(f"autocal {r['autocal_ok']} -> new {ok}: {info.get('reason', 'ok')[:60]}", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "chevrons.png", dpi=70)
    plt.close(fig)

    lines.append("\n## N = 1 map, parity revival, parity frequency, cavity Ramsey, gain to alpha: stored -> new")
    for r in RUNS:
        a, st, fam = A(r), r["stored"], r["family"]
        if fam == "N1Map":
            f = fit_n1_map(a["x_pts"], a["success"])
            ok, _ = chk.n1_map(f, st["old"])
            row = f"median {st['median']:.6f} -> {f['center']:.6f}, spread {st['spread']:.5f} -> {f['spread']:.5f}"
        elif fam == "ParityRevival":
            f = fit_parity_revival(a["xpts"], a["avgi"], start=dict(amp=100, freq=0.1, phase_deg=0))
            ok, _ = chk.both(chk.rabi(f), chk.jump(f["revival_time"], r["config"]["revival_time"], max_rel=0.3))
            row = f"revival {st['pi']:.5f} -> {f['revival_time']:.5f} +- {f['revival_time_err']:.5f} us, chi {f['chi']:.4f} MHz"
        elif fam == "ParityFreq":
            f = fit_lorentzian(a["xpts"], a["avgi"], drop_ends=False)
            ok, _ = chk.both(chk.line(f, a["xpts"], a["avgi"]), chk.jump(f["f0"], st["old"], max_abs=10))
            row = f"f0 {st['x0']:.4f} -> {f['f0']:.4f} MHz"
        elif fam == "CavityRamsey":
            f = fit_ramsey(a["xpts"], a["avgi"], st["ramsey_freq"])
            ok = check_ramsey(f, **RAMSEY_AUTOCAL) == ""
            row = f"freq {st['freq']:.5f} -> {f['freq']:.5f} MHz"
        elif fam == "ParityGain":
            f = fit_vacuum_width(a["xpts"], a["parity"], g2a_start=st["library_gain_to_alpha"])
            ok, _ = chk.both(chk.jump(f["gain_to_alpha"], r["config"]["gain_to_alpha"], max_rel=0.15),
                             chk.jump(f["contrast"], r["config"]["alpha_scale"], max_rel=0.15), chk.vacuum_width(f))
            row = (f"g2a {st['gain_to_alpha']:.6e} -> {f['gain_to_alpha']:.6e} (rel err {st['rel_err']:.4f} -> "
                   f"{f['gain_to_alpha_err'] / f['gain_to_alpha']:.4f}), contrast {st['alpha_scale']:.4f} -> {f['contrast']:.4f}")
        else:
            continue
        lines.append(f"{r['code']} {r['node'][8:]}: autocal {r['autocal_ok']} -> {ok}; {row}")
        if ok != r["autocal_ok"]:
            changed.append(f"{r['code']} {r['node']}: autocal {r['autocal_ok']} -> {ok}")

    lines.append("\n## ef T1 (12-17): one exponential per axis, two exponentials with the configured qubit T1")
    t1 = [r for r in RUNS if r["family"] == "T1ef"]
    fig, axs = plt.subplots(1, len(t1), figsize=(4.2 * len(t1), 3.4))
    for ax, r in zip(axs, t1):
        a = A(r)
        z = a["m_I"] + 1j * a["m_Q"]
        tge = r["config"]["T1_ge"]
        parts = []
        for name, y in (("I", z.real), ("Q", z.imag), ("principal", principal(z))):
            one, two = fit_t1(a["wait"], y), fit_t1_ef(a["wait"], y, tge)
            parts.append(f"{name}: one {one['T1']:.0f} +- {one['T1_err']:.0f}, two {two['T1']:.0f} +- {two['T1_err']:.0f}")
            if name == "principal":
                t = a["wait"]
                ax.plot(t, y, ".", ms=3, color="0.5")
                ax.plot(t, exp_decay(t, one["offset"], one["amp"], one["T1"]), label=f"one exp: {one['T1']:.0f}({one['T1_err']:.0f}) us")
                ax.plot(t, exp_decay2(t, two["offset"], two["amp"], two["T1"], two["amp_ge"], tge),
                        label=f"two exp: {two['T1']:.0f}({two['T1_err']:.0f}) us")
        lines.append(f"{r['code']} (T1_ge {tge:.0f} us): " + "; ".join(parts))
        ax.set_title(f"{r['code']} principal axis, T1_ge {tge:.0f} us", fontsize=8)
        ax.set_xlabel("wait (us)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "t1_ef.png", dpi=80)
    plt.close(fig)

    lines.append("\n## Decisions that changed\n" + ("\n".join(changed) if changed else "none"))
    (OUT / "equivalence.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-3:]))


if __name__ == "__main__":
    main()
