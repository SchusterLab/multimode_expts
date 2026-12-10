"""One figure per stage of a sequential-ensemble AGP scan, raw to AGP (docs/qsim/dataset_stages.md).

``stage_figures(scan)`` -> [(name, title, caption, figure)], in the order of the processing. Each
figure shows what its stage did: the input of the step and its output on the same axes, measured
and closed-system theory together. It reads only ``scan.data`` (``analyze_stages``), so it runs on
a scan loaded from its file. The vault tool (``tools/dataset_notes.py figures``) saves them on the
note of the data set.

Colors and lines have one meaning in every figure:

- measured, the output of the stage: blue line with a band of one standard error (bootstrap draws);
- measured, the input of the stage: gray;
- theory (closed system, the same disorder table): orange; dotted is the input of the stage, solid
  the output (for example with its DC part removed);
- the background fit: red dashed; the gray shade is the time before the fit start.

Populations use the mode colors of ``fitting.plot_style`` instead.
"""
import matplotlib.pyplot as plt
import numpy as np

from fitting import plot_style
from fitting.qsim.agp_stages import draw_error

MEASURED, BEFORE = plot_style.CATEGORICAL[0], plot_style.MUTED
THEORY, FIT = plot_style.CATEGORICAL[1], plot_style.CATEGORICAL[7]
COMPONENTS = [(0, 0, "KK"), (0, 1, "KW"), (1, 1, "WW")]


def mode_name(mode):
    return "M1" if int(mode) == 0 else f"S{int(mode)}"


def direction_name(direction):
    return "Kerr (M1)" if int(direction) == 0 else f"S{int(direction)}"


def _band(axis, x, y, error=None, color=MEASURED, label=None, log=False, **kwargs):
    y = np.asarray(y, dtype=float)
    shown = np.abs(y) if log else y
    axis.plot(x, shown, color=color, label=label, lw=kwargs.pop("lw", 1.1), **kwargs)
    if error is not None and np.isfinite(error).any():
        low, high = shown - np.asarray(error), shown + np.asarray(error)
        if log:
            floor = np.nanmin(shown[shown > 0]) / 10 if np.any(shown > 0) else 1e-30
            low = np.maximum(low, floor)
        axis.fill_between(x, low, high, color=color, alpha=0.25, lw=0)


def _grid(rows, columns, width=1.9, height=1.45, **kwargs):
    figure, axes = plt.subplots(rows, columns, squeeze=False, sharex=True,
                                figsize=(width * columns + 0.8, height * rows + 0.9),
                                constrained_layout=True, **kwargs)
    return figure, axes


def _w_rows(data, count=None):
    strengths = np.asarray(data["disorder_khz"], dtype=float)
    if count is None or len(strengths) <= count:
        return list(range(len(strengths)))
    return sorted({0, len(strengths) // 2, len(strengths) - 1})


def _label_rows(axes, data, rows, unit):
    for axis_row, row in zip(axes, rows):
        axis_row[0].set_ylabel(f"W = {float(data['disorder_khz'][row]):g} kHz\n{unit}")


def _metric_draw_error(data, connected=False):
    """-> (W, t, 2, 2): the draw error of the metric correlator (C_metric_connected_err if connected)."""
    if connected:
        return data.get("C_metric_connected_err")
    if "C_metric_samples" not in data:
        return None
    return np.stack([draw_error(np.asarray(row, dtype=float)) for row in data["C_metric_samples"]])


def _traces(data):
    """-> [(title, getter(name) -> (W, t) array or None)] for the local directions, then KK, KW, WW."""
    columns = []
    for index, direction in enumerate(np.asarray(data["directions"]).astype(int)):
        def local(name, index=index):
            value = data.get(name)
            return None if value is None else np.asarray(value)[:, index]
        columns.append((f"C1, {direction_name(direction)}", local))
    available = np.asarray(data.get("agp_metric_available", np.ones((2, 2), bool)), dtype=bool)
    for first, second, label in COMPONENTS:
        if not available[first, second]:
            continue

        def component(name, first=first, second=second):
            value = data.get(name.replace("C1", "C_metric"))
            if name == "C1_err":
                value = _metric_draw_error(data)
            elif name == "C1_connected_err":
                value = _metric_draw_error(data, connected=True)
            return None if value is None else np.asarray(value)[:, :, first, second]
        columns.append((f"C, {label}", component))
    return columns


def figure_populations(data, analysis):
    """Stage 1: confusion-corrected populations against raw and the closed system."""
    occupations = np.asarray(data["occupations"]).astype(int)
    modes = np.asarray(data["ro_stors"]).astype(int)
    photons = int(occupations[0].sum())
    picks = []
    for target in (np.eye(len(occupations[0]), dtype=int)[0] * photons,
                   np.eye(len(occupations[0]), dtype=int)[min(1, len(occupations[0]) - 1)] * photons):
        matches = np.flatnonzero((occupations == target).all(axis=1))
        if len(matches):
            picks.append(int(matches[0]))
    spread = int(np.argmax((occupations > 0).sum(axis=1)))
    picks = list(dict.fromkeys([*picks, spread]))[:3]
    rows = _w_rows(data, 3)
    times = np.asarray(data["time_us"], dtype=float)
    figure = plt.figure(figsize=(3.0 * len(picks) + 0.8, 1.9 * len(rows) + 2.6), constrained_layout=True)
    spec = figure.add_gridspec(len(rows) + 1, len(picks))
    raw, corrected = data.get("n_mean"), data.get("n_mean_corrected", data.get("n_mean"))
    for axis_row, row in enumerate(rows):
        for column, state in enumerate(picks):
            axis = figure.add_subplot(spec[axis_row, column])
            for mode_index, mode in enumerate(modes):
                color = plot_style.MODE_COLORS.get(mode_name(mode), MEASURED)
                if raw is not None and corrected is not raw:
                    axis.plot(times, raw[row, state, :, mode_index], color=color, alpha=0.3, lw=0.7)
                error = data["n_err"][row, state, :, mode_index] if "n_err" in data else None
                _band(axis, times, corrected[row, state, :, mode_index], error, color=color, lw=0, marker=".",
                      ms=2.2, label=mode_name(mode) if axis_row == column == 0 else None)
                if "n_theory" in data:
                    axis.plot(times, data["n_theory"][row, state, :, mode_index], color=color, lw=1)
            if axis_row == 0:
                axis.set_title(f"from |{','.join(map(str, occupations[state]))}>")
            if column == 0:
                axis.set_ylabel(f"W = {float(data['disorder_khz'][row]):g} kHz\n<n>")
            axis.set_ylim(-0.1, photons + 0.1)
            if axis_row == column == 0:
                axis.legend(fontsize=6, ncol=len(modes), loc="upper right", handletextpad=0.2,
                            columnspacing=0.6)
    axis = figure.add_subplot(spec[len(rows), :])
    if "herald_acceptance" in data:
        acceptance = np.asarray(data["herald_acceptance"], dtype=float).mean(axis=1)
        colors = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(acceptance)))
        for row, (values, color) in enumerate(zip(acceptance, colors)):
            axis.plot(times, values, color=color, lw=1, label=f"{float(data['disorder_khz'][row]):g}")
        axis.legend(title="W (kHz)", fontsize=6, title_fontsize=6, ncol=min(9, len(acceptance)))
    axis.set(xlabel="t (us)", ylabel="herald acceptance\n(mean over states)")
    plot_style.suptitle(figure, "1. Populations: markers = confusion corrected (band: shot error), "
                                "faint = raw, line = closed system")
    return figure


def figure_correlations(data, analysis):
    """Stage 2: C1 per direction and the K/W metric correlators."""
    columns = _traces(data)
    rows = _w_rows(data)
    times = np.asarray(data["time_us"], dtype=float)
    figure, axes = _grid(len(rows), len(columns))
    for column, (title, get) in enumerate(columns):
        raw, value, error, theory = get("C1"), get("C1_corrected"), get("C1_err"), get("C1_theory")
        if value is None:
            value = raw
        for axis_row, row in enumerate(rows):
            axis = axes[axis_row, column]
            if raw is not None and title.startswith("C1") and get("C1_corrected") is not None:
                axis.plot(times, raw[row], color=BEFORE, lw=0.8, label="raw")
            _band(axis, times, value[row], None if error is None else error[row], label="measured")
            if theory is not None:
                axis.plot(times, theory[row], color=THEORY, lw=1, label="closed system")
        axes[0, column].set_title(title)
        axes[-1, column].set_xlabel("t (us)")
    _label_rows(axes, data, rows, "C(t)")
    axes[0, 0].legend(fontsize=6)
    plot_style.suptitle(figure, "2. Correlations: blue = calibrated (band: bootstrap error), "
                                "gray = raw, orange = closed system")
    return figure


def figure_background(data, analysis):
    """Stage 3: the fitted background of each trace, and what is left (the connected part)."""
    start = float(data["bg_start_us"])
    columns = _traces(data)
    rows = _w_rows(data)
    times = np.asarray(data["time_us"], dtype=float)
    figure, axes = _grid(len(rows), len(columns))
    for column, (title, get) in enumerate(columns):
        value = get("C1_corrected") if get("C1_corrected") is not None else get("C1")
        background, connected, error = get("C1_background"), get("C1_connected"), get("C1_connected_err")
        theory, theory_connected = get("C1_theory"), get("C1_theory_connected")
        prefix = "C1" if title.startswith("C1") else "C_metric"
        for axis_row, row in enumerate(rows):
            axis = axes[axis_row, column]
            axis.axvspan(0, start, color=plot_style.GRID, alpha=0.6, lw=0)
            axis.plot(times, value[row], color=BEFORE, lw=0.8, label="before")
            if theory is not None:
                axis.plot(times, theory[row], color=THEORY, lw=0.8, ls=":", label="theory, before")
            if background is not None:
                axis.plot(times, background[row], color=FIT, lw=1, ls="--", label="fit A exp(-rt)")
                _band(axis, times, connected[row], error[row], label="after")
            if theory_connected is not None:
                axis.plot(times, theory_connected[row], color=THEORY, lw=1, label="theory, DC removed")
            if f"{prefix}_bg_rate_per_us" in data:
                rate_value, rate_error = _component_scalar(data, prefix, "rate_per_us", row, title)
                if np.isfinite(rate_value):
                    axis.text(0.98, 0.95, f"1/r = {1 / rate_value:.0f} us\n"
                              f"({rate_error / rate_value:.0%})", transform=axis.transAxes,
                              ha="right", va="top", fontsize=6, color=FIT)
                else:
                    axis.text(0.98, 0.95, "no valid fit", transform=axis.transAxes, ha="right",
                              va="top", fontsize=6, color=FIT)
        axes[0, column].set_title(title)
        axes[-1, column].set_xlabel("t (us)")
    _label_rows(axes, data, rows, "C(t)")
    axes[0, 0].legend(fontsize=5.5)
    plot_style.suptitle(figure, f"3. Background: A exp(-rt) fitted for t >= {start:g} us (red) and "
                                "removed (blue, band: refit of each bootstrap draw); theory: its "
                                "infinite-time average removed")
    return figure


def _component_scalar(data, prefix, key, row, title):
    """-> (value, error) of a background-fit scalar for the trace of ``title``."""
    value, error = data[f"{prefix}_bg_{key}"], data[f"{prefix}_bg_{key}_err"]
    if prefix == "C1":
        directions = [f"C1, {direction_name(d)}" for d in np.asarray(data["directions"]).astype(int)]
        index = directions.index(title)
        return float(value[row, index]), float(error[row, index])
    label = title.split()[-1]
    first, second = {name: (a, b) for a, b, name in COMPONENTS}[label]
    return float(value[row, first, second]), float(error[row, first, second])


def figure_spectrum(data, analysis):
    """Stage 4: |S(f)| of C1 before and after the background, on log axes."""
    directions = np.asarray(data["directions"]).astype(int)
    rows = _w_rows(data)
    frequencies = np.asarray(data["spectrum_f_khz"], dtype=float)
    keep = frequencies > 0
    frequencies = frequencies[keep]
    times = np.asarray(data["time_us"], dtype=float)
    figure, axes = _grid(len(rows), len(directions), width=2.3)
    connected = "S_C1_connected" in data
    for column, direction in enumerate(directions):
        for axis_row, row in enumerate(rows):
            axis = axes[axis_row, column]
            before = np.asarray(data["S_C1"])[row, column, keep]
            if connected:
                axis.plot(frequencies, np.abs(before), color=BEFORE, lw=0.8, label="before")
                _band(axis, frequencies, data["S_C1_connected"][row, column, keep],
                      data["S_C1_connected_err"][row, column, keep], label="after", log=True)
            else:
                _band(axis, frequencies, before, data["S_C1_err"][row, column, keep], label="measured",
                      log=True)
            if "S_C1_theory" in data:
                axis.plot(frequencies, np.abs(data["S_C1_theory"][row, column, keep]), color=THEORY,
                          lw=0.8, ls=":" if connected else "-", label="theory" + (", before" if connected else ""))
            if "S_C1_theory_connected" in data:
                axis.plot(frequencies, np.abs(data["S_C1_theory_connected"][row, column, keep]),
                          color=THEORY, lw=1, label="theory, DC removed")
            axis.axvline(2000 / times[-1], color=plot_style.MUTED, ls=":", lw=0.8)
            axis.set(xscale="log", yscale="log")
        axes[0, column].set_title(f"|S|, {direction_name(direction)}")
        axes[-1, column].set_xlabel("f (kHz)")
    _label_rows(axes, data, rows, "|S| (1/kHz)")
    axes[0, 0].legend(fontsize=6)
    window = analysis.get("stages", {}).get("window", "hann")
    plot_style.suptitle(figure, f"4. Spectrum of C1 ({window} window; dotted line: 2/T): "
                                "gray = before, blue = background removed (band: bootstrap error), "
                                "orange = closed system")
    return figure


def figure_agp_mu(data, analysis):
    """Stage 5: AGP(mu) of each direction, before and after the background."""
    directions = np.asarray(data["directions"]).astype(int)
    rows = _w_rows(data)
    grid = np.asarray(data["mu_grid_khz"], dtype=float)
    figure, axes = _grid(len(rows), len(directions), width=2.3)
    connected = "agp_curve_connected" in data
    for column, direction in enumerate(directions):
        for axis_row, row in enumerate(rows):
            axis = axes[axis_row, column]
            if connected:
                _band(axis, grid, data["agp_curve"][row, column], data["agp_curve_err"][row, column],
                      color=BEFORE, label="before")
                _band(axis, grid, data["agp_curve_connected"][row, column],
                      data["agp_curve_connected_err"][row, column], label="after")
            else:
                _band(axis, grid, data["agp_curve"][row, column], data["agp_curve_err"][row, column],
                      label="measured")
            if "agp_curve_theory" in data:
                axis.plot(grid, data["agp_curve_theory"][row, column], color=THEORY, lw=1.2,
                          label="theory, infinite time")
            if "agp_curve_theory_sampled" in data:
                axis.plot(grid, data["agp_curve_theory_sampled"][row, column], color=THEORY, lw=0.8,
                          ls=":", label="theory, same window")
            if "agp_curve_theory_sampled_connected" in data:
                axis.plot(grid, data["agp_curve_theory_sampled_connected"][row, column], color=THEORY,
                          lw=0.8, ls="--", label="theory, same window, DC removed")
            if "mu_gld_khz" in data:
                axis.axvline(float(np.asarray(data["mu_gld_khz"]).reshape(-1)[min(row, np.size(data["mu_gld_khz"]) - 1)]),
                             color=plot_style.MUTED, ls=":", lw=0.8)
            axis.set(xscale="log", yscale="log")
        axes[0, column].set_title(f"AGP, {direction_name(direction)}")
        axes[-1, column].set_xlabel("mu (kHz)")
    _label_rows(axes, data, rows, "g^2 |A_mu|^2")
    axes[0, 0].legend(fontsize=5.5)
    plot_style.suptitle(figure, "5. AGP(mu): kernel integral of C1 over the measured window "
                                "(band: bootstrap error); dotted line: mu = g L / D")
    return figure


def figure_against_w(data, analysis):
    """Stage 6: AGP and the K/W metric against W at the saved cutoffs."""
    cutoffs = np.asarray(data["agp_mu"], dtype=float)
    picks = sorted({0, len(cutoffs) // 2, len(cutoffs) - 1}) if len(cutoffs) > 3 else list(range(len(cutoffs)))
    directions = np.asarray(data["directions"]).astype(int)
    available = np.asarray(data.get("agp_metric_available", np.ones((2, 2), bool)), dtype=bool)
    components = [component for component in COMPONENTS if available[component[0], component[1]]]
    strengths = np.asarray(data["disorder_khz"], dtype=float)
    squared = (1000 * np.asarray(data["coupling_mhz"], dtype=float).reshape(-1))**2
    figure, axes = plt.subplots(len(picks), len(directions) + len(components), squeeze=False,
                                figsize=(2.0 * (len(directions) + len(components)) + 0.8,
                                         1.8 * len(picks) + 0.9), constrained_layout=True)
    connected = "agp_connected" in data
    for axis_row, cutoff in enumerate(picks):
        for column, direction in enumerate(directions):
            axis = axes[axis_row, column]
            series = [("agp", "agp_err", BEFORE if connected else MEASURED, "before" if connected else "measured")]
            if connected:
                series.append(("agp_connected", "agp_connected_err", MEASURED, "after"))
            for key, error_key, color, label in series:
                axis.errorbar(strengths, data[key][:, column, cutoff], data[error_key][:, column, cutoff],
                              fmt="o-", ms=3, lw=1, capsize=1.5, color=color, label=label)
            if "agp_theory" in data:
                axis.plot(strengths, data["agp_theory"][:, column, cutoff], color=THEORY, lw=1.2,
                          label="theory, infinite time")
                axis.plot(strengths, data["agp_theory_window"][:, column, cutoff], color=THEORY, lw=0.8,
                          ls=":", label="theory, same window")
            axis.set_title(f"AGP, {direction_name(direction)}")
        for offset, (first, second, label) in enumerate(components):
            axis = axes[axis_row, len(directions) + offset]
            series = [("agp_metric_scaled", "agp_metric_scaled_err", BEFORE if connected else MEASURED,
                       "before" if connected else "measured")]
            if connected:
                series.append(("agp_metric_connected_scaled", "agp_metric_connected_scaled_err", MEASURED,
                               "after"))
            for key, error_key, color, name in series:
                axis.errorbar(strengths, data[key][:, cutoff, first, second],
                              data[error_key][:, cutoff, first, second], fmt="o-", ms=3, lw=1,
                              capsize=1.5, color=color, label=name)
            if "agp_metric_theory" in data:
                axis.plot(strengths, squared * data["agp_metric_theory"][:, cutoff, first, second],
                          color=THEORY, lw=1.2, label="theory, infinite time")
                axis.plot(strengths, squared * data["agp_metric_theory_window"][:, cutoff, first, second],
                          color=THEORY, lw=0.8, ls=":", label="theory, same window")
            axis.set_title(f"metric {label} (x g^2)")
        axes[axis_row, 0].set_ylabel(f"mu = {cutoffs[cutoff]:g} kHz")
    for axis in axes[-1]:
        axis.set_xlabel("W (kHz)")
    axes[0, 0].legend(fontsize=6)
    plot_style.suptitle(figure, "6. Against W: AGP and the K/W metric (scaled by g^2) at the saved "
                                "cutoffs; bars: bootstrap error")
    return figure


# Captions are Markdown for the vault note: math in TeX ($...$), no bare < or > (Obsidian reads
# them as HTML tags and stops rendering the rest of the note).
CAPTIONS = dict(
    populations=r"Confusion-corrected $\langle n \rangle$ of each read mode from three initial Fock "
                r"states, at the lowest, middle and highest $W$, against the raw values and the "
                r"closed system averaged over the same disorder table. Bottom: the fraction of "
                r"shots that pass the preparation herald.",
    correlations=r"$C_1(t)$ (the sector-averaged autocorrelation of each direction's probe) and "
                 r"the $K/W$ metric correlators, calibrated, against raw and the closed system.",
    background=r"The slow decay $A e^{-rt}$ of each trace (the DC part damped by loss), fitted "
               r"for $t \ge t_\mathrm{start}$, and the connected part that is left. A fit is "
               r"valid only if $r\, t_\mathrm{start} \le 3$. The fit is done again on each "
               r"bootstrap draw, so its error is in the band. Theory: the infinite-time average "
               r"removed.",
    spectrum=r"$|S(f)|$ of $C_1$ before and after the background, measured and closed system.",
    agp_mu=r"The AGP as a function of the cutoff $\mu$: the kernel integral of $C_1$ over the "
           r"measured window. Theory: infinite time, and the same kernel on the same time grid.",
    against_w=r"AGP and the $K/W$ metric against the disorder strength $W$ at the saved cutoffs.",
)
FIGURES = [("populations", figure_populations), ("correlations", figure_correlations),
           ("background", figure_background), ("spectrum", figure_spectrum),
           ("agp_mu", figure_agp_mu), ("against_w", figure_against_w)]


def stage_figures(scan):
    """-> [(name, caption, figure)] for the stages that have data, in processing order."""
    data, analysis = scan.data, getattr(scan, "analysis", None) or getattr(scan, "attrs", {}).get("analysis", {})
    needs = dict(populations="n_mean", background="bg_start_us", spectrum="S_C1",
                 agp_mu="agp_curve", against_w="agp")
    results = []
    with plot_style.context():
        for name, make in FIGURES:
            if needs.get(name, "C1") not in data:
                continue
            results.append((name, CAPTIONS[name], make(data, analysis)))
    return results
