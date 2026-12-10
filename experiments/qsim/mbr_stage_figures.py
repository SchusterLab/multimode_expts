"""Stage figures of an MBR spectrum, raw readout to the summed spectrum (vault notes).

Spec: ``docs/qsim/mbr_dataset_stages.md`` (stages J1, J2, S2 to S5). Each function takes the
``data`` of :class:`experiments.qsim.mbr_spectrum.MBRSpectrumExperiment` (from ``analyze()`` or
``from_h5file``) and returns one figure. Colors as in ``agp_stage_figures``: blue = the output
of the stage, gray = its input, orange = theory. A band is the binomial shot error of the
readout, propagated (``readout_error``).
"""
import matplotlib.pyplot as plt
import numpy as np

from fitting import plot_style
from fitting.qsim import mbr_spectrum as mbr_spectrum_analysis

MEASURED, BEFORE = plot_style.CATEGORICAL[0], plot_style.MUTED
THEORY = plot_style.CATEGORICAL[1]
PAIR_COLORS = plot_style.CATEGORICAL[:4]
MAX_ROWS = 6


def _rows(data):
    """-> the rows to draw: all if at most MAX_ROWS, else MAX_ROWS spread over the sector."""
    count = len(data.reconstruction.occupations)
    if count <= MAX_ROWS:
        return list(range(count))
    return sorted({int(round(i)) for i in np.linspace(0, count - 1, MAX_ROWS)})


def _label(data, row):
    return "".join(str(n) for n in data.reconstruction.occupations[row])


def _grid(rows, columns, width=2.6, height=1.6, sharex=True):
    figure, axes = plt.subplots(rows, columns, squeeze=False, sharex=sharex,
                                figsize=(width * columns + 0.8, height * rows + 0.9),
                                constrained_layout=True)
    return figure, axes


def readout_error(acquired):
    """-> (Pe error, A error) of each point: binomial sqrt(Pe (1 - Pe) / reps), with Pe clipped
    to [0, 1]; the error of A = Q0 - i Q90 is the error of each quadrature (Re and Im alike).
    Readout-assignment error is not in it."""
    pe = np.clip(np.asarray(acquired.Pe, dtype=float), 0, 1)
    reps = np.asarray(acquired.reps, dtype=float).reshape(-1, 1, 1)
    pe_error = np.sqrt(pe * (1 - pe) / reps)
    phases = [tuple(p) for p in np.asarray(acquired.ramsey_phases).tolist()]
    column = {pair: index for index, pair in enumerate(phases)}
    q0 = np.hypot(pe_error[..., column[(0., 0.)]], pe_error[..., column[(180., 0.)]])
    q90 = np.hypot(pe_error[..., column[(0., 90.)]], pe_error[..., column[(180., 90.)]])
    return pe_error, np.hypot(q0, q90) / np.sqrt(2)


def folded(energies_MHz, limit_MHz):
    """-> the energies folded into the sampled band [-limit, limit): with a sampling step of
    several Floquet cycles, a level E shows in the FFT at E mod (2 limit)."""
    width = 2 * float(limit_MHz)
    return (np.asarray(energies_MHz, dtype=float) + limit_MHz) % width - limit_MHz


def _band(axis, x, y, error, color, label=None, **kwargs):
    axis.plot(x, y, color=color, label=label, lw=kwargs.pop("lw", 1.1), **kwargs)
    if error is not None:
        axis.fill_between(x, y - error, y + error, color=color, alpha=0.25, lw=0)


def figure_readout(data):
    """J1: Pe of the four Ramsey phase pairs against the cycle, per row."""
    acquired, rows = data.acquired_reconstruction, _rows(data)
    pe_error, _ = readout_error(acquired)
    cycles = np.asarray(acquired.cycles)
    figure, axes = _grid(len(rows), 1, width=6.5, height=1.4)
    for axis, row in zip(axes[:, 0], rows):
        for index, (prep, analyzer) in enumerate(np.asarray(acquired.ramsey_phases)):
            _band(axis, cycles, acquired.Pe[row, :, index], pe_error[row, :, index],
                  PAIR_COLORS[index], label=f"prep {prep:g}, analyzer {analyzer:g}", marker=".", ms=3)
        for level in (0, 1):
            axis.axhline(level, color=plot_style.MUTED, ls=":", lw=0.8)
        axis.set_ylabel(f"{_label(data, row)}\nPe")
    axes[0, 0].legend(fontsize=6, ncol=4, loc="upper right")
    axes[-1, 0].set_xlabel("Floquet cycles")
    ig, ie = np.unique(acquired.readout_Ig), np.unique(acquired.readout_Ie)
    plot_style.suptitle(figure, f"Readout: Pe = (I - Ig) / (Ie - Ig), Ig = {', '.join(f'{v:.4g}' for v in ig)}, "
                                f"Ie = {', '.join(f'{v:.4g}' for v in ie)}; band: binomial, "
                                f"{int(np.min(acquired.reps))} shots")
    return figure


def figure_quadratures(data):
    """J2: A = Q0 - i Q90 as acquired: Re, Im and |A| against the cycle, and the IQ path."""
    acquired, rows = data.acquired_reconstruction, _rows(data)
    error = readout_error(acquired)[1] if "Pe" in acquired else None
    cycles = np.asarray(acquired.cycles)
    figure, axes = plt.subplots(len(rows), 2, squeeze=False, figsize=(9, 1.5 * len(rows) + 0.9),
                                constrained_layout=True, gridspec_kw=dict(width_ratios=(3, 1)))
    played = (data.get("saved_correction") or {}).get("phase_by_occupation", {})
    for axis_row, row in zip(axes, rows):
        A = acquired.A[row]
        e = None if error is None else error[row]
        occupation = tuple(data.reconstruction.occupations[row])
        if occupation in played:
            axis_row[0].text(0.01, 0.06, f"played correction {played[occupation]:.2f} deg/cycle",
                             transform=axis_row[0].transAxes, fontsize=7)
        _band(axis_row[0], cycles, A.real, e, MEASURED, label="Re A")
        _band(axis_row[0], cycles, A.imag, e, plot_style.CATEGORICAL[2], label="Im A")
        axis_row[0].plot(cycles, np.abs(A), color=BEFORE, ls="--", lw=0.9, label="|A|")
        axis_row[0].set_ylabel(f"{_label(data, row)}\nA")
        axis_row[1].scatter(A.real, A.imag, c=cycles, s=6, cmap="viridis")
        axis_row[1].set_aspect("equal", adjustable="datalim")
        axis_row[1].axhline(0, color=plot_style.GRID, lw=0.6)
        axis_row[1].axvline(0, color=plot_style.GRID, lw=0.6)
    axes[0, 0].legend(fontsize=6, ncol=3, loc="upper right")
    axes[-1, 0].set_xlabel("Floquet cycles")
    axes[-1, 1].set_xlabel("Re A (color: cycle)")
    plot_style.suptitle(figure, "Quadratures: A = Q0 - i Q90, Q = Pe(0, a) - Pe(180, a), as acquired")
    return figure


def figure_phase_frame(data):
    """S2: the unwrapped phase of A as acquired and after the phase frame, and of the theory."""
    rows = _rows(data)
    cycles = np.asarray(data.reconstruction.cycles)
    figure, axes = _grid(len(rows), 1, width=6.5, height=1.4)
    played = (data.get("saved_correction") or {}).get("phase_by_occupation", {})
    for axis, row in zip(axes[:, 0], rows):
        occupation = tuple(data.reconstruction.occupations[row])
        before = np.degrees(np.unwrap(np.angle(data.acquired_reconstruction.A[row])))
        after = np.degrees(np.unwrap(np.angle(data.reconstruction.A[row])))
        theory = np.degrees(np.unwrap(np.angle(data.spectrum.theory_A[row])))
        axis.plot(cycles, before, color=BEFORE, lw=2.2, label="as acquired")
        axis.plot(cycles, after, color=MEASURED, lw=1.1, label=f"frame {data.phase_frame}")
        axis.plot(cycles, theory, color=THEORY, lw=1.1, label="theory")
        text = f"{_label(data, row)}"
        if occupation in played:
            text += f": played {played[occupation]:.2f} deg/cycle"
        axis.set_ylabel(f"{_label(data, row)}\nphase (deg)")
        axis.text(0.01, 0.9, text, transform=axis.transAxes, fontsize=7, va="top")
    axes[0, 0].legend(fontsize=6, ncol=3, loc="lower left")
    axes[-1, 0].set_xlabel("Floquet cycles")
    plot_style.suptitle(figure, "Phase frame: unwrapped phase of A, as acquired (gray), after the "
                                "frame (blue), theory (orange)")
    return figure


def figure_time_domain(data):
    """S3: A / A(0) against time, measured and theory, Re and Im.

    The complex A(0) removes the fixed phase of the readout (as ``A_norm``); the FFT divides by
    |A(0)| only, which does not change its magnitude."""
    rows, spectrum = _rows(data), data.spectrum
    error = readout_error(data.acquired_reconstruction)[1] if "Pe" in data.acquired_reconstruction else None
    times = np.asarray(spectrum.time_us)
    figure, axes = _grid(len(rows), 2, width=3.6, height=1.4)
    for axis_row, row in zip(axes, rows):
        A = data.reconstruction.A[row]
        theory = spectrum.theory_A[row] / spectrum.theory_A[row][0]
        e = None if error is None else error[row] / np.abs(A[0])
        for axis, part in zip(axis_row, (np.real, np.imag)):
            _band(axis, times, part(A / A[0]), e, MEASURED, label="measured")
            axis.plot(times, part(theory), color=THEORY, lw=1.1, label="theory")
            axis.axhline(0, color=plot_style.GRID, lw=0.6)
        axis_row[0].set_ylabel(f"{_label(data, row)}\nA / A(0)")
    axes[0, 0].set_title("Re", fontsize=8)
    axes[0, 1].set_title("Im", fontsize=8)
    axes[0, 0].legend(fontsize=6, loc="upper right")
    for axis in axes[-1]:
        axis.set_xlabel("time (us)")
    plot_style.suptitle(figure, f"Time domain: t = cycle x {data.hardware.floquet_cycle_us:.4f} us; "
                                f"A / A(0) (band: shot error) and the closed-system theory, Kerr "
                                f"{1e3 * spectrum.physical_kerr_MHz:.2f} kHz")
    return figure


def figure_local_spectra(data):
    """S4: the FFT of each row, measured and theory (scaled to the measured peak), LDOS sticks."""
    rows, spectrum = _rows(data), data.spectrum
    energies, weights = mbr_spectrum_analysis.ldos_weights(spectrum)
    limit = spectrum.energy_limit_MHz
    figure, axes = _grid(len(rows), 1, width=6.5, height=1.4)
    for axis, row in zip(axes[:, 0], rows):
        measured, theory = spectrum.measured_local[row], spectrum.theory_local[row]
        scale = np.max(measured) / np.max(theory) if np.max(theory) > 0 else 1.
        axis.plot(spectrum.energy_MHz, measured, color=MEASURED, lw=1.1, label="measured")
        axis.plot(spectrum.energy_MHz, theory * scale, color=THEORY, lw=1.1, label="theory (peak scaled)")
        keep = weights[row] > 1e-3
        axis.vlines(folded(energies[keep], limit), 0, weights[row][keep] * np.max(measured), color=THEORY,
                    lw=0.8, ls=":", label="LDOS weight (x peak)")
        axis.set_xlim(-limit, limit)
        axis.set_ylabel(f"{_label(data, row)}\n|FFT|")
    axes[0, 0].legend(fontsize=6, ncol=3, loc="upper right")
    axes[-1, 0].set_xlabel("energy E/h (MHz)")
    plot_style.suptitle(figure, f"Local spectra: |FFT| / |A(0)|, {spectrum.fft_window} window, "
                                f"bin {1e3 * spectrum.fft_resolution_MHz:.1f} kHz; theory peak scaled")
    return figure


def figure_sum(data):
    """S5: the sum over rows, measured and theory, with the eigenenergies."""
    spectrum = data.spectrum
    figure, axis = plt.subplots(figsize=(7, 2.8), constrained_layout=True)
    axis.plot(spectrum.energy_MHz, spectrum.measured, color=MEASURED, lw=1.2, label="measured")
    axis.plot(spectrum.energy_MHz, spectrum.theory, color=THEORY, lw=1.2, label="theory")
    for energy in folded(spectrum.energies_MHz, spectrum.energy_limit_MHz):
        axis.axvline(energy, color=THEORY, ls=":", lw=0.8)
    axis.set(xlim=(-spectrum.energy_limit_MHz, spectrum.energy_limit_MHz),
             xlabel="energy E/h (MHz)", ylabel="sum of |FFT|")
    axis.legend(fontsize=7)
    name = "complete-basis DOS" if spectrum.complete_basis else "projected spectrum (not every state)"
    plot_style.suptitle(figure, f"Sum over the {len(data.reconstruction.occupations)} rows: {name}; "
                                f"dotted: eigenenergies, folded into the sampled band")
    return figure


CAPTIONS = dict(
    readout=r"The excited-state probability $P_e = (I - I_g)/(I_e - I_g)$ of each of the four "
            r"Ramsey phase pairs (preparation, analyzer) against the Floquet cycle, per occupation. "
            r"Band: binomial shot error $\sqrt{P_e(1-P_e)/n}$; the readout-assignment error is not "
            r"in it.",
    quadratures=r"$A = Q_0 - i Q_{90}$ with $Q_a = P_e(0, a) - P_e(180, a)$, in the frame of the "
                r"acquisition: the analyzer correction played on each job (deg/cycle, from the job "
                r"configs), and its path in the IQ plane.",
    phase_frame=r"What the analysis phase frame did: the unwrapped phase of $A$ as acquired and "
                r"after the frame, and of the closed-system theory. Drawn only when the frame "
                r"changes $A$.",
    time_domain=r"$A/A(0)$ against $t$ = cycle $\times\, T_\mathrm{cycle}$, measured and the "
                r"closed-system theory of the fixed-$N$ Hamiltonian (no loss), real and imaginary "
                r"parts. The complex $A(0)$ removes the fixed phase of the readout.",
    local_spectra=r"$|\mathrm{FFT}(A)|/|A(0)|$ of each occupation, measured and theory (scaled to "
                  r"the measured peak, so only the shape is compared), and the exact LDOS weights "
                  r"of the eigenstates. Levels outside the sampled band (Nyquist: half the "
                  r"inverse sampling step) are folded into it, as the FFT folds them.",
    sum=r"The sum of the local spectra over the occupations, measured and theory, with the "
        r"eigenenergies of the fixed-$N$ Hamiltonian, folded into the sampled band.",
)
FIGURES = [("readout", figure_readout), ("quadratures", figure_quadratures),
           ("phase_frame", figure_phase_frame), ("time_domain", figure_time_domain),
           ("local_spectra", figure_local_spectra), ("sum", figure_sum)]


def frame_is_unchanged(data):
    """-> True if the analysis phase frame left A as acquired (``as_acquired``, branch 0): then
    the phase-frame stage did nothing, and it has no figure."""
    return np.array_equal(data.acquired_reconstruction.A, data.reconstruction.A)


def spectrum_stage_figures(data):
    """-> [(name, caption, figure)] for the stages that ``data`` has, in processing order."""
    results = []
    with plot_style.context():
        for name, make in FIGURES:
            if name == "readout" and "Pe" not in data.acquired_reconstruction:
                continue
            if name == "phase_frame" and frame_is_unchanged(data):
                continue
            results.append((name, CAPTIONS[name], make(data)))
    return results


# --------------------------------------------------------------------------
# Disorder ensembles (MBRDisorderEnsembleExperiment): stages D0 to D10.
# --------------------------------------------------------------------------

def _retitle(figure, prefix):
    if figure._suptitle is not None:
        figure._suptitle.set_text(f"{prefix}{figure._suptitle.get_text()}")
    return figure


def figure_disorder(expt):
    """D0: the onsite detuning of each storage mode, per realization."""
    data, saved = expt.data, expt.saved
    onsite_kHz = -1e3 * np.asarray(saved["detunings"], dtype=float)
    labels = np.asarray(saved["realization"]).tolist()
    modes = len(onsite_kHz[0])
    names = list(expt.attrs.get("mode_labels") or [])[1:] or [f"S{i + 1}" for i in range(modes)]
    figure, axis = plt.subplots(figsize=(7, 2.8), constrained_layout=True)
    for mode in range(modes):
        axis.plot(labels, onsite_kHz[:, mode], "o-", ms=4, lw=0.8,
                  color=plot_style.MODE_COLORS.get(names[mode], MEASURED), label=names[mode])
    axis.axhline(0, color=plot_style.GRID, lw=0.6)
    axis.set(xlabel="realization", ylabel="onsite detuning (kHz)", xticks=labels)
    axis.legend(fontsize=7, ncol=modes)
    rms = np.sqrt(np.mean(onsite_kHz ** 2, axis=1))
    plot_style.suptitle(figure, f"Disorder: onsite detuning per storage mode; RMS over modes "
                                f"{np.min(rms):.1f} to {np.max(rms):.1f} kHz")
    return figure


def figure_pole_fit(part, label):
    """D6: the Matrix Pencil fit of one realization: A / A(0) measured and fitted, per row."""
    rows = _rows(part)
    times = np.asarray(part.spectrum.time_us)
    figure, axes = _grid(len(rows), 2, width=3.6, height=1.4)
    for axis_row, row in zip(axes, rows):
        A, fit = part.reconstruction.A[row], part.mpm_fitted_A[row]
        for axis, take in zip(axis_row, (np.real, np.imag)):
            axis.plot(times, take(A / A[0]), color=BEFORE, lw=1.6, label="measured")
            axis.plot(times, take(fit / A[0]), color=MEASURED, lw=1.0, label="pole fit")
            axis.axhline(0, color=plot_style.GRID, lw=0.6)
        axis_row[0].set_ylabel(f"{_label(part, row)}\nA / A(0)")
    axes[0, 0].set_title("Re", fontsize=8)
    axes[0, 1].set_title("Im", fontsize=8)
    axes[0, 0].legend(fontsize=6, loc="upper right")
    for axis in axes[-1]:
        axis.set_xlabel("time (us)")
    plot_style.suptitle(figure, f"r={label}: Matrix Pencil fit (blue) of the measured return (gray)")
    return figure


def figure_level_match(expt):
    """D7: the poles of each realization against its theory levels; matched pairs joined."""
    records = [r for r in expt.data.realizations if "error" not in r and "match" in r]
    figure, axes = plt.subplots(len(records), 1, squeeze=False, sharex=True,
                                figsize=(8, 0.75 * len(records) + 1.0), constrained_layout=True)
    for axis, record in zip(axes[:, 0], records):
        poles, theory, match = 1e3 * record.poles_MHz, 1e3 * record.theory_levels_MHz, record.match
        axis.vlines(theory, 0.1, 0.9, color=THEORY, lw=1.0)
        axis.vlines(poles, -0.9, -0.1, color=MEASURED, lw=1.0)
        for pole, level in zip(match.pole_rows, match.theory_rows):
            axis.plot([poles[pole], theory[level]], [-0.1, 0.1], color=plot_style.MUTED, lw=0.6)
        axis.set_ylim(-1, 1)
        axis.set_yticks([])
        axis.set_ylabel(f"r={record.realization}\n{match.matched_count}/{len(theory)}",
                        rotation=0, ha="right", va="center", fontsize=7)
    axes[-1, 0].set_xlabel("level (kHz)")
    tolerance = 1e3 * records[0].match.tolerance_MHz if records else float("nan")
    plot_style.suptitle(figure, f"Level match: poles (blue) and theory levels (orange), matched "
                                f"within {tolerance:.2f} kHz (gray)")
    return figure


def figure_gap_ratios(expt):
    """D8: per realization, the adjacent-gap ratios of the poles and of the theory levels."""
    records = [r for r in expt.data.realizations if "error" not in r]
    columns = min(len(records), 5)
    count = -(-len(records) // columns)
    figure, axes = plt.subplots(count, columns, squeeze=False, sharey=True,
                                figsize=(2.2 * columns + 0.8, 1.6 * count + 0.9), constrained_layout=True)
    for axis in axes.ravel()[len(records):]:
        axis.set_visible(False)
    for axis, record in zip(axes.ravel(), records):
        axis.plot(record.theory_ratios, "o", ms=3, color=THEORY, label="theory")
        if record.measured_ratios is not None:
            axis.plot(record.measured_ratios, "o", ms=3, color=MEASURED, label="measured")
        axis.set_title(f"r={record.realization}", fontsize=8)
        axis.set_ylim(0, 1)
    axes[0, 0].set_ylabel("gap ratio")
    axes[0, 0].legend(fontsize=6)
    plot_style.suptitle(figure, f"Gap ratios per realization, by level index, after {expt.data.trim_count} "
                                f"levels cut at each edge")
    return figure


DISORDER_CAPTIONS = dict(
    part_readout=r"Realization $r_0$ (the first): " + CAPTIONS["readout"],
    part_quadratures=r"Realization $r_0$: " + CAPTIONS["quadratures"],
    part_time_domain=r"Realization $r_0$: " + CAPTIONS["time_domain"],
    part_local_spectra=r"Realization $r_0$: " + CAPTIONS["local_spectra"],
    disorder=r"The onsite detuning of each storage mode in each realization (the drawn disorder "
             r"pattern, $-\Delta$ of the part's detunings).",
    pole_fit=r"Realization $r_0$: the Matrix Pencil fit of each return, against the measured "
             r"return, real and imaginary parts. The poles of the fit are the measured levels.",
    level_match=r"The poles of each realization against the theory levels of its fixed-$N$ "
                r"Hamiltonian. A pole matches a level within the tolerance (one assignment "
                r"that minimizes the error); the label gives matched / levels.",
    gap_ratios=r"The adjacent-gap ratios $\tilde r_n = \min(s_n, s_{n+1})/\max(s_n, s_{n+1})$ of "
               r"the poles and of the theory levels, per realization, after the edge cut.",
    pooled=r"The pooled gap ratios of all realizations against theory, Poisson and GOE, the mean "
           r"per realization and, for a complete basis, the spectral form factor "
           r"(`display()` of the class).",
)


def disorder_stage_figures(expt):
    """-> [(name, caption, figure)] for the stages that ``expt.data`` has, in processing order."""
    data, results = expt.data, []
    labels = [r.realization for r in data.realizations]
    with plot_style.context():
        if data.get("parts"):
            first, label = data.parts[0], labels[0]
            for name, make in FIGURES:
                if name in ("phase_frame", "sum"):
                    continue
                if name == "readout" and "Pe" not in first.acquired_reconstruction:
                    continue
                results.append((f"part_{name}", DISORDER_CAPTIONS[f"part_{name}"],
                                _retitle(make(first), f"r={label}: ")))
        results.append(("disorder", DISORDER_CAPTIONS["disorder"], figure_disorder(expt)))
        if data.get("parts") and "mpm_fitted_A" in data.parts[0]:
            results.append(("pole_fit", DISORDER_CAPTIONS["pole_fit"], figure_pole_fit(data.parts[0], labels[0])))
        if any("match" in r for r in data.realizations):
            results.append(("level_match", DISORDER_CAPTIONS["level_match"], figure_level_match(expt)))
        results.append(("gap_ratios", DISORDER_CAPTIONS["gap_ratios"], figure_gap_ratios(expt)))
        results.append(("pooled", DISORDER_CAPTIONS["pooled"], expt.display()))
    return results


# --------------------------------------------------------------------------
# Stark calibration sets (MBRCalibrationSetExperiment): stages C1 to C4.
# --------------------------------------------------------------------------

def _calibration_as_spectrum(expt):
    """-> the calibration set in the form of a spectrum's ``data``, so that the readout and
    quadratures figures draw it (x: physical Floquet cycles)."""
    from slab import AttrDict

    data, stages = expt.data, expt.data.stages
    acquired = AttrDict(dict(cycles=data.physical_cycles, A=data.complex_returns,
                             occupations=data.occupations))
    acquired.update({key: stages[key] for key in ("ramsey_phases", "avgi", "Pe", "readout_Ig",
                                                  "readout_Ie", "reps") if key in stages})
    return AttrDict(dict(acquired_reconstruction=acquired,
                         reconstruction=AttrDict(dict(occupations=data.occupations,
                                                      cycles=data.physical_cycles,
                                                      A=data.complex_returns))))


def figure_phase_fit(expt):
    """C3: the unwrapped phase of the return against the cycle, the linear fit, and the points
    left out of the fit, per occupation."""
    data, stages = expt.data, expt.data.stages
    spectrum = _calibration_as_spectrum(expt)
    rows, cycles = _rows(spectrum), np.asarray(data.physical_cycles)
    figure, axes = _grid(len(rows), 2, width=3.6, height=1.5)
    for axis_row, row in zip(axes, rows):
        kept = np.asarray(stages.valid_mask[row], dtype=bool)
        phase, fit = np.asarray(stages.return_phase[row]), np.asarray(stages.phase_fit[row])
        axis_row[0].plot(cycles[kept], phase[kept], ".", color=MEASURED, ms=3, label="measured")
        axis_row[0].plot(cycles[~kept], phase[~kept], "x", color=BEFORE, ms=4, label="left out")
        axis_row[0].plot(cycles, fit, color=THEORY, lw=1, label="linear fit")
        axis_row[0].set_ylabel(f"{_label(spectrum, row)}\nphase (deg)")
        axis_row[0].text(0.01, 0.06, f"{data.phase_mod180[row]:.2f} ± {data.phase_error[row]:.2f} "
                                     f"deg/cycle (mod 180)", transform=axis_row[0].transAxes, fontsize=7)
        axis_row[1].plot(cycles, stages.relative_return[row], ".-", color=MEASURED, ms=3, lw=0.8)
        axis_row[1].plot(cycles[~kept], np.asarray(stages.relative_return[row])[~kept], "x",
                         color=BEFORE, ms=4)
        axis_row[1].set_ylabel("|A| / |A(0)|")
    axes[0, 0].legend(fontsize=6, ncol=3, loc="upper right")
    axes[-1, 0].set_xlabel("Floquet cycles")
    axes[-1, 1].set_xlabel("Floquet cycles")
    plot_style.suptitle(figure, "Phase fit: unwrapped arg A against the cycle, linear fit on the "
                                "points with |A| above 0.1 of the median")
    return figure


def figure_calibration_summary(expt):
    """C4: the phase per cycle (mod 180) of each occupation, the M1 self-Kerr phase of theory,
    and the analyzer correction that branch 0 gives."""
    data = expt.data
    correction = expt.phase_correction(0)
    kerr = (np.asarray(correction.kerr_phase, dtype=float) + 90.) % 180. - 90.
    rows = np.arange(len(data.occupations))
    figure, axis = plt.subplots(figsize=(7.5, max(3., 0.3 * len(rows) + 1.6)), constrained_layout=True)
    axis.errorbar(data.phase_mod180, rows, xerr=data.phase_error, fmt="o", color=MEASURED, ms=4,
                  label="measured, mod 180")
    axis.plot(kerr, rows, "|", color=THEORY, ms=12, mew=2, label="M1 self-Kerr phase (theory), mod 180")
    axis.plot([correction.phase_by_occupation[tuple(o)] for o in data.occupations], rows, "s", mfc="none", color=BEFORE,
              ms=5, label="analyzer correction, branch 0")
    axis.axvline(0., color=plot_style.GRID, lw=0.8)
    axis.set_yticks(rows)
    axis.set_yticklabels(["".join(str(n) for n in o) for o in data.occupations], fontsize=7)
    axis.invert_yaxis()
    axis.set(xlabel="deg / Floquet cycle", ylabel="occupation")
    axis.legend(fontsize=7, loc="best")
    hardware = data.hardware
    plot_style.suptitle(figure, f"Phase per cycle: K = {1e3 * hardware.physical_kerr_MHz:.2f} kHz, "
                                f"T = {hardware.floquet_cycle_us:.4f} us")
    return figure


CALIBRATION_CAPTIONS = dict(
    readout=CAPTIONS["readout"],
    quadratures=r"The closed-cycle return $A = Q_0 - i Q_{90}$ with $Q_a = P_e(0, a) - P_e(180, a)$ "
                r"against the physical Floquet cycle, and its path in the IQ plane.",
    phase_fit=r"The unwrapped phase $\arg A$ against the cycle and its linear fit, whose slope is "
              r"the phase per cycle. Points with $|A|$ below 0.1 of the median are left out (x). "
              r"Right: $|A|/|A(0)|$.",
    summary=r"The phase per cycle (mod 180) of each occupation with its fit error, the M1 "
            r"self-Kerr phase $-360\,\tfrac{K}{2} n_1(n_1-1)\, T_\mathrm{cycle}$ of theory (mod "
            r"180), and the analyzer correction that branch 0 gives (measured minus Kerr phase).",
)


def calibration_stage_figures(expt):
    """-> [(name, caption, figure)] of a calibration set, in processing order."""
    spectrum, results = _calibration_as_spectrum(expt), []
    with plot_style.context():
        if "Pe" in spectrum.acquired_reconstruction:
            results.append(("readout", CALIBRATION_CAPTIONS["readout"], figure_readout(spectrum)))
        quadratures = figure_quadratures(spectrum)
        plot_style.suptitle(quadratures, "Quadratures: A = Q0 - i Q90, Q = Pe(0, a) - Pe(180, a)")
        results.append(("quadratures", CALIBRATION_CAPTIONS["quadratures"], quadratures))
        results.append(("phase_fit", CALIBRATION_CAPTIONS["phase_fit"], figure_phase_fit(expt)))
        results.append(("summary", CALIBRATION_CAPTIONS["summary"], figure_calibration_summary(expt)))
    return results


# --------------------------------------------------------------------------
# Orthogonality matrices (MBROrthogonalityExperiment): readout to the normalized matrix.
# --------------------------------------------------------------------------

def _occupation_label(occupation):
    return "".join(str(int(n)) for n in occupation)


def figure_ortho_readout(expt):
    """O1: Pe of the four Ramsey phase pairs against the decoder, for some encoder columns; the
    diagonal element (decoder = encoder) is marked."""
    data, readout = expt.data, expt.data.readout
    labels = [_occupation_label(o) for o in data.occupations]
    count = len(labels)
    columns = (list(range(count)) if count <= MAX_ROWS
               else sorted({int(round(i)) for i in np.linspace(0, count - 1, MAX_ROWS)}))
    decoders = np.arange(count)
    figure, axes = _grid(len(columns), 1, width=7.5, height=1.4)
    for axis, column in zip(axes[:, 0], columns):
        pe = np.clip(readout.Pe[column], 0, 1)
        error = np.sqrt(pe * (1 - pe) / float(readout.reps[column]))
        for index, (prep, analyzer) in enumerate(np.asarray(readout.ramsey_phases)):
            axis.errorbar(decoders, readout.Pe[column, :, index], yerr=error[:, index], fmt=".",
                          ms=3, lw=0.8, color=PAIR_COLORS[index], label=f"prep {prep:g}, analyzer {analyzer:g}")
        axis.axvline(column, color=plot_style.MUTED, ls=":", lw=0.9)
        axis.set_ylabel(f"encoder {labels[column]}\nPe")
    axes[0, 0].legend(fontsize=6, ncol=4, loc="upper right")
    axes[-1, 0].set_xticks(decoders)
    axes[-1, 0].set_xticklabels(labels, rotation=90, fontsize=6)
    axes[-1, 0].set_xlabel("decoder occupation (dotted: decoder = encoder)")
    ig, ie = np.unique(readout.readout_Ig), np.unique(readout.readout_Ie)
    plot_style.suptitle(figure, f"Readout: Pe = (I - Ig) / (Ie - Ig), Ig = {', '.join(f'{v:.4g}' for v in ig)}, "
                                f"Ie = {', '.join(f'{v:.4g}' for v in ie)}; bars: binomial, "
                                f"{int(np.min(readout.reps))} shots")
    return figure


def figure_ortho_matrix(expt):
    """O2: |M| and arg M of the raw matrix, and the diagonal |M_ii| against the ideal 1."""
    data = expt.data
    labels = [_occupation_label(o) for o in data.occupations]
    size, ticks = len(labels), np.arange(len(labels))
    raw = np.asarray(data.raw_matrix, dtype=complex)
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.6), constrained_layout=True,
                                gridspec_kw=dict(width_ratios=(1, 1, 0.8)))
    for axis, values, title, cmap, limits in (
            (axes[0], np.abs(raw), "|M_ji| (raw)", "magma", dict(vmin=0.)),
            (axes[1], np.degrees(np.angle(raw)), "arg M_ji (deg)", "twilight", dict(vmin=-180, vmax=180))):
        image = axis.imshow(values, origin="upper", cmap=cmap, **limits)
        axis.set(title=title, xlabel="encoder i", ylabel="decoder j")
        axis.set_xticks(ticks, labels, rotation=90, fontsize=5)
        axis.set_yticks(ticks, labels, fontsize=5)
        figure.colorbar(image, ax=axis, shrink=0.8)
    axes[2].plot(np.abs(np.diag(raw)), ticks, "o", color=MEASURED, ms=4, label="|M_ii| measured")
    axes[2].axvline(1., color=THEORY, lw=1.2, label="ideal (q = 0: identity)")
    axes[2].set_yticks(ticks, labels, fontsize=5)
    axes[2].invert_yaxis()
    axes[2].set(xlabel="|M_ii|", title="diagonal")
    axes[2].legend(fontsize=7, loc="lower left")
    plot_style.suptitle(figure, f"Matrix: M_ji = Q0 - i Q90 of encoder i read by decoder j, "
                                f"q = {expt.cycle}, {size} occupations")
    return figure


ORTHOGONALITY_CAPTIONS = dict(
    readout=r"The excited-state probability $P_e = (I - I_g)/(I_e - I_g)$ of the four Ramsey phase "
            r"pairs against the decoder occupation $j$, for some encoder columns $i$ (dotted: "
            r"$j = i$). Bars: binomial shot error $\sqrt{P_e(1-P_e)/n}$.",
    matrix=r"The raw matrix $M_{ji} = Q_0 - i Q_{90}$ (encoder $i$, decoder $j$): $|M_{ji}|$, "
           r"$\arg M_{ji}$, and the diagonal $|M_{ii}|$. At $q = 0$ the ideal matrix is the "
           r"identity; the diagonal contrast below 1 is the readout and path loss.",
    normalized=r"`display()` of the class: $|M_{ji}|$, its off-diagonal part, and the normalized "
               r"off-diagonal power $|M_{ji}|^2/(|M_{ii}||M_{jj}|)$, the leakage between access paths "
               r"(ideal: 0).",
)


def orthogonality_stage_figures(expt):
    """-> [(name, caption, figure)] of an orthogonality matrix, in processing order."""
    results = []
    with plot_style.context():
        if "Pe" in expt.data.get("readout", {}):
            results.append(("readout", ORTHOGONALITY_CAPTIONS["readout"], figure_ortho_readout(expt)))
        results.append(("matrix", ORTHOGONALITY_CAPTIONS["matrix"], figure_ortho_matrix(expt)))
        results.append(("normalized", ORTHOGONALITY_CAPTIONS["normalized"], expt.display()))
    return results


# --------------------------------------------------------------------------
# Hamiltonian tomography (MBRHamTomoExperiment): the parts' readout and matrices, |M_q|.
# --------------------------------------------------------------------------

def _ham_tomo_part(expt, index):
    """-> part ``index`` in the form the orthogonality figures read."""
    from slab import AttrDict

    data = expt.data
    readout = AttrDict({key: data.readout[key][index] for key in expt.PART_READOUT_KEYS
                        if key in data.readout})
    if "ramsey_phases" in data.readout:
        readout.ramsey_phases = data.readout.ramsey_phases
    return AttrDict(dict(cycle=int(data.cycles[index]), data=AttrDict(dict(
        occupations=data.occupations, readout=readout, raw_matrix=data.raw_matrices[index]))))


def theory_hamiltonian(data):
    """-> (H in MHz in the basis of ``data.occupations``, its eigenenergies) of the fixed-N
    Hamiltonian (``theory.qsim.central_boson.fixed_n_hamiltonian``) with the saved couplings,
    detunings (0 if not saved) and M1 Kerr; None if the couplings are not saved, or if N > 1
    and the Kerr is not saved."""
    from theory.qsim.central_boson import fixed_n_hamiltonian

    occupations = [tuple(int(n) for n in o) for o in data.occupations]
    photons, modes = sum(occupations[0]), len(occupations[0])
    hardware = data.hardware
    kerr = hardware.get("physical_kerr_MHz")
    if hardware.get("couplings_MHz") is None or (kerr is None and photons > 1):
        return None
    detunings = data.get("detunings")
    detunings = np.zeros(modes - 1) if detunings is None else np.asarray(detunings, dtype=float)
    theory = fixed_n_hamiltonian(photons, modes, detunings, np.asarray(hardware.couplings_MHz, dtype=float),
                                 float(kerr or 0.), diagonalize=False)
    order = [theory.fock_index[o] for o in occupations]
    hamiltonian = np.asarray(theory.hamiltonian_MHz)[np.ix_(order, order)]
    return hamiltonian, np.linalg.eigvalsh(hamiltonian)


def theory_propagator(hamiltonian_MHz, cycles, floquet_cycle_us):
    """-> |exp(-i 2 pi H t)| at t = q T_cycle for each q (H in MHz, t in us)."""
    from scipy.linalg import expm

    return np.stack([np.abs(expm(-2j * np.pi * np.asarray(hamiltonian_MHz) * q * floquet_cycle_us))
                     for q in cycles])


def figure_ham_tomo_theory(expt):
    """T3: |M_q| measured, divided by the diagonal contrast of M_0, against the theory
    propagator, per cycle count."""
    data = expt.data
    cycles = [int(c) for c in data.cycles]
    hamiltonian, _ = theory_hamiltonian(data)
    theory = theory_propagator(hamiltonian, cycles, data.floquet_cycle_us)
    contrast = np.abs(np.diag(data.raw_matrices[cycles.index(0)]))
    size = len(data.occupations)
    labels = (list(data.mode_labels) if all(sum(o) == 1 for o in data.occupations)
              else [_occupation_label(o) for o in data.occupations])
    figure, axes = plt.subplots(2, len(cycles), squeeze=False,
                                figsize=(min(3.6, 0.25 * size + 2.4) * len(cycles) + 1,
                                         2 * min(3.2, 0.25 * size + 2.) + 0.6),
                                constrained_layout=True)
    for column, q in enumerate(cycles):
        measured = np.abs(data.raw_matrices[column]) / np.sqrt(np.outer(contrast, contrast))
        for row, (values, name) in enumerate(((measured, "measured"), (theory[column], "theory"))):
            axis = axes[row, column]
            image = axis.imshow(values, origin="upper", cmap="magma", vmin=0., vmax=1.)
            axis.set_title(f"q = {q}: {name}", fontsize=9)
            fontsize = 7 if size <= 6 else 4
            axis.set_xticks(range(size), labels, fontsize=fontsize, rotation=90 if size > 6 else 0)
            axis.set_yticks(range(size), labels, fontsize=fontsize)
            if size <= 6:
                for (j, i), value in np.ndenumerate(values):
                    axis.text(i, j, f"{value:.2f}", ha="center", va="center", color="cyan", fontsize=6)
    figure.colorbar(image, ax=axes, shrink=0.6)
    plot_style.suptitle(figure, "|M_q| / sqrt(|M0_ii| |M0_jj|) against |exp(-i H q T)| of the "
                                "fixed-N Hamiltonian")
    return figure


def figure_endpoint(expt):
    """T4: the endpoint normalization. |M_0| after it, against the identity, and the diagonal of
    M_0 against the calibration's q = 0 self-returns in the IQ plane."""
    data = expt.data
    cycles = [int(c) for c in data.cycles]
    normalized = data.endpoint_normalized_matrices[cycles.index(0)]
    labels = [_occupation_label(o) for o in data.occupations]
    size = len(labels)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    image = axes[0].imshow(np.abs(normalized), origin="upper", cmap="magma", vmin=0.)
    fontsize = 7 if size <= 6 else 4
    axes[0].set_xticks(range(size), labels, fontsize=fontsize, rotation=90)
    axes[0].set_yticks(range(size), labels, fontsize=fontsize)
    axes[0].set(title="|M_0| / sqrt(c_i c_j) (ideal: identity)", xlabel="encoder i", ylabel="decoder j")
    figure.colorbar(image, ax=axes[0], shrink=0.8)
    diagonal, self_returns = np.diag(data.matrices[cycles.index(0)]), data.calibration_self_returns
    axes[1].plot(self_returns.real, self_returns.imag, "o", mfc="none", color=THEORY, label="calibration c_i (q = 0)")
    axes[1].plot(diagonal.real, diagonal.imag, ".", color=MEASURED, label="diagonal of M_0")
    for c, d in zip(self_returns, diagonal):
        axes[1].plot([c.real, d.real], [c.imag, d.imag], color=plot_style.MUTED, lw=0.6)
    axes[1].axhline(0, color=plot_style.GRID, lw=0.6)
    axes[1].axvline(0, color=plot_style.GRID, lw=0.6)
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].set(xlabel="Re", ylabel="Im", title="same-occupation return at q = 0")
    axes[1].legend(fontsize=7)
    plot_style.suptitle(figure, f"Endpoint normalization: identity residual "
                                f"{data.endpoint_normalized_zero_cycle_identity_residual:.3g}, calibration "
                                f"mismatch {data.calibration_diagonal_relative_mismatch:.3g}, "
                                f"cond(M_0) = {data.zero_cycle_condition_number:.3g}")
    return figure


def figure_tomography_spectrum(expt):
    """T5: the eigenfrequencies of the eigenphase and the finite-difference estimates against
    the theory levels, and the radii of the eigenphase eigenvalues."""
    data = expt.data
    eigenphase, fd = data.eigenphase, data.finite_difference
    limit = 0.5 * eigenphase.alias_period_MHz
    theory = theory_hamiltonian(data)
    index = np.arange(len(data.occupations))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True,
                                gridspec_kw=dict(width_ratios=(2, 1)))
    if theory is not None:
        axes[0].plot(index, 1e3 * np.sort(theory[1]), "_", color=THEORY, ms=14, mew=2, label="theory")
        axes[0].plot(index, 1e3 * np.sort(folded(theory[1], limit)), "o", mfc="none", color=THEORY,
                     ms=5, label=f"theory, folded into +-{1e3 * limit:.0f} kHz")
    axes[0].plot(index, 1e3 * np.sort(eigenphase.eigenfrequencies_MHz), ".", color=MEASURED, ms=8,
                 label=f"eigenphase, q = {eigenphase.cycle}")
    if fd is not None:
        axes[0].plot(index, 1e3 * np.sort(fd.eigenfrequencies_MHz), "x", color=plot_style.CATEGORICAL[2],
                     label=f"finite difference, q = {list(map(int, fd.cycles))}")
    axes[0].set(xlabel="level index (sorted)", ylabel="E/h (kHz)", title="eigenfrequencies")
    axes[0].legend(fontsize=7)
    axes[1].plot(index, np.sort(eigenphase.pole_radii), ".", color=MEASURED, ms=8)
    axes[1].axhline(1., color=THEORY, lw=1, label="unitary")
    axes[1].set(xlabel="level index (sorted)", ylabel="|lambda|", title="eigenphase eigenvalue radii")
    axes[1].legend(fontsize=7)
    text = f"Spectrum from the tomography; eigenphase alias period {1e3 * eigenphase.alias_period_MHz:.0f} kHz"
    if fd is not None:
        text += f"; semigroup residual {fd.semigroup_relative_residual:.3g}"
    plot_style.suptitle(figure, text)
    return figure


HAM_TOMO_CAPTIONS = dict(
    readout=r"Cycle count $q_0$ (the first part): " + ORTHOGONALITY_CAPTIONS["readout"],
    matrix=r"Each cycle count $q$: " + ORTHOGONALITY_CAPTIONS["matrix"].replace(
        r" At $q = 0$ the ideal matrix is the identity; the diagonal contrast below 1 is the "
        r"readout and path loss.", r" At $q = 0$ the ideal matrix is the identity."),
    theory=r"$|M_q|$ divided by the diagonal contrast of $M_0$, $\sqrt{|M_{0,ii}||M_{0,jj}|}$, "
           r"against $|e^{-i 2\pi H q T_\mathrm{cycle}}|$ with $H$ the fixed-$N$ Hamiltonian of the "
           r"saved couplings, detunings (0 if not saved) and M1 Kerr. The magnitudes do not depend "
           r"on fixed phases of the encoders and decoders.",
    endpoint=r"The endpoint normalization of the tomography: $M_q/\sqrt{c_i c_j}$ with $c_i$ the "
             r"$q = 0$ self-return of occupation $i$ in the calibration set. Left: $|M_0|$ after it "
             r"(ideal: the identity). Right: $c_i$ against the diagonal of $M_0$ (the same return, "
             r"measured in another batch).",
    spectrum=r"The eigenfrequencies of the tomography: the eigenphase estimate (generalized "
             r"eigenvalues of $M_s$ against $M_0$, folded into half the alias period) and the "
             r"finite difference $H \approx (i/2\pi)(-3M_0 + 4M_s - M_{2s})/(2sT)$ of $[0, s, 2s]$, "
             r"against the levels of the fixed-$N$ Hamiltonian, also folded. Right: the radii "
             r"$|\lambda|$ (1 for unitary evolution without loss).",
    display=r"`display()` of the class: $|M_q|$ of each cycle count"
            r" (endpoint normalized if there is a tomography) and its spectrum.",
)


def ham_tomo_stage_figures(expt):
    """-> [(name, caption, figure)] of a Hamiltonian tomography, in processing order."""
    data, results = expt.data, []
    with plot_style.context():
        if "Pe" in data.readout:
            part = _ham_tomo_part(expt, 0)
            results.append(("readout", HAM_TOMO_CAPTIONS["readout"],
                            _retitle(figure_ortho_readout(part), f"q={part.cycle}: ")))
        for index in range(len(data.cycles)):
            part = _ham_tomo_part(expt, index)
            results.append((f"matrix_q{part.cycle}", HAM_TOMO_CAPTIONS["matrix"], figure_ortho_matrix(part)))
        if 0 in [int(c) for c in data.cycles] and theory_hamiltonian(data) is not None:
            results.append(("theory", HAM_TOMO_CAPTIONS["theory"], figure_ham_tomo_theory(expt)))
        if "eigenphase" in data:
            results.append(("endpoint", HAM_TOMO_CAPTIONS["endpoint"], figure_endpoint(expt)))
            results.append(("spectrum", HAM_TOMO_CAPTIONS["spectrum"], figure_tomography_spectrum(expt)))
        results.append(("display", HAM_TOMO_CAPTIONS["display"], expt.display()))
    return results
