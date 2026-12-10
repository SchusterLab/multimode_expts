"""The displays of the AGP ensemble classes: the ``main`` displays from before the merge of 2026-12-01.

The ensemble classes (``agp_ensemble``, ``agp_sequential_ensemble``) were written on ``main``
against the one-figure displays of ``CentralBosonAGPExperiment``, ``CentralBosonAGPSequentialExperiment``
and ``CentralBosonAGPSequentialDisorderScan``. On ``theory`` those classes share the stage
displays of ``agp_display`` (a list of figures, other data keys). The ensemble data have other
keys, so the ensemble classes keep these copies of the ``main`` code (commit ``origin/main`` at
the merge, ``experiments/qsim/agp.py`` and ``agp_sequential.py``), unchanged except that they
are functions of the object.
"""

import matplotlib.pyplot as plt
import numpy as np

from experiments.qsim.fock_population import mode_name


def population_display(experiment, raw=False):
    """Top: <i|n_r(t)|i> for every |i>. Bottom: C_1(t), C_2(t) with shot errors, and theory. -> Figure."""
    data = experiment.data
    if "C1" not in data:
        experiment.analyze()
        data = experiment.data
    corrected = "C1_corrected" in data and not raw
    suffix, kind = ("_corrected", "corrected") if corrected else ("", "raw")
    cycles = np.asarray(data["cycles"])
    labels = [str(list(occupation)) for occupation in data["occupations"]]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    mesh = top.pcolormesh(cycles, np.arange(len(labels)), data[f"n_mean{suffix}"], shading="auto")
    top.set_yticks(range(len(labels)), labels, fontsize=7)
    fig.colorbar(mesh, ax=top, label=f"<i|n_{mode_name(data['ro_stor'][0])}|i> ({kind})")
    # The errors belong to the corrected values when there are some.
    with_error = corrected == ("C1_corrected" in data)
    for k in (1, 2):
        if f"C{k}" not in data:
            continue
        values = np.asarray(data[f"C{k}{suffix}"])
        bottom.plot(cycles, values, lw=1, label=f"C_{k}")
        if with_error and f"C{k}_err" in data:
            error = np.asarray(data[f"C{k}_err"])
            bottom.fill_between(cycles, values - error, values + error, alpha=.3, lw=0)
    if "C1_theory" in data:
        bottom.plot(cycles, data["C1_theory"], "k--", lw=1, label="C_1, closed system")
    bottom.set(xlabel="Floquet cycles", ylabel=f"Correlation ({kind})")
    bottom.legend()
    top.set_title(f"{type(experiment).__name__}: N = {int(data['photon_sector_number'])}, "
                  f"direction {mode_name(data['direction'])}, "
                  f"W = {float(data['disorder_khz']):g} kHz")
    return fig


def sequential_population_display(experiment, raw=False):
    """C_1(t) of each direction of one W, with its shot error and the closed system. -> Figure."""
    if "C1" not in experiment.data:
        experiment.analyze()
    data = experiment.data
    key = "C1" if raw or "C1_corrected" not in data else "C1_corrected"
    fig, axes = plt.subplots(len(data["directions"]), 1, squeeze=False,
                             figsize=(9, 3 * len(data["directions"])), constrained_layout=True)
    for index, direction in enumerate(data["directions"]):
        ax = axes[index, 0]
        values, error = data[key][index], data["C1_err"][index]
        ax.plot(data["cycles"], values, label="measured")
        ax.fill_between(data["cycles"], values - error, values + error, alpha=.3)
        if "C1_theory" in data:
            ax.plot(data["cycles"], data["C1_theory"][index], "k--", label="closed system")
        ax.set(title=f"{mode_name(direction)}, W={float(data['disorder_khz']):g} kHz",
               xlabel="Floquet cycles", ylabel="C1")
        ax.legend()
    return fig


def sequential_agp_display(scan, mu=None, theory=True):
    """AGP against W, one panel per direction and cutoff. -> (Figure, axes)."""
    data = scan.data
    cutoffs = data["agp_mu"]
    columns = range(len(cutoffs)) if mu is None else [int(np.argmin(abs(cutoffs - mu)))]
    directions = data["directions"]
    fig, axes = plt.subplots(len(directions), len(columns), squeeze=False,
                             figsize=(4 * len(columns), 3.6 * len(directions)), constrained_layout=True)
    for row, direction in enumerate(directions):
        for column, cutoff in enumerate(columns):
            ax = axes[row, column]
            ax.errorbar(data["disorder_khz"], data["agp"][:, row, cutoff],
                        data["agp_err"][:, row, cutoff], fmt="o-", ms=4, capsize=2, label="measured")
            if theory and "agp_theory" in data:
                ax.plot(data["disorder_khz"], data["agp_theory"][:, row, cutoff],
                        "k--", lw=1, label="closed system, infinite time")
                ax.plot(data["disorder_khz"], data["agp_theory_window"][:, row, cutoff],
                        "x:", color="gray", label="closed system, same window")
            ax.set(title=f"{mode_name(direction)}, cutoff {cutoffs[cutoff]:g} kHz",
                   xlabel="Disorder RMS (kHz)", ylabel="AGP")
            ax.legend(fontsize=7)
    return fig, axes


def sequential_traces_display(scan, raw=False):
    """C_1(t), one panel per W and direction. -> (Figure, axes)."""
    data = scan.data
    key = "C1" if raw or "C1_corrected" not in data else "C1_corrected"
    directions = data["directions"]
    strengths = data["disorder_khz"]
    fig, axes = plt.subplots(len(strengths), len(directions), squeeze=False, sharex=True,
                             figsize=(4 * len(directions), 2.5 * len(strengths)), constrained_layout=True)
    for row, strength in enumerate(strengths):
        for column, direction in enumerate(directions):
            ax = axes[row, column]
            values, error = data[key][row, column], data["C1_err"][row, column]
            ax.plot(data["cycles"], values)
            ax.fill_between(data["cycles"], values - error, values + error, alpha=.3)
            if "C1_theory" in data:
                ax.plot(data["cycles"], data["C1_theory"][row, column], "k--")
            ax.set(title=f"{mode_name(direction)}, W={strength:g} kHz",
                   xlabel="Floquet cycles", ylabel="C1")
    return fig, axes
