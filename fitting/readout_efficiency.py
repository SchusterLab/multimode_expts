"""Readout efficiency and noise: estimators for mmlab/experiments/single_qubit/readout_efficiency.py.

Conventions (stated once, used everywhere here):
  beta      measurement-induced dephasing of the whole readout pulse: |rho_ge| -> |rho_ge| exp(-beta).
  SNR       |mu_e - mu_g| / sigma of the box-integrated single shots along the g-e axis (sigma per state, shared).
  eta       SNR^2 / (8 beta). An ideal homodyne detector gives 1, a quantum-limited phase-preserving amplifier 1/2.
            Both SNR^2 and beta scale as gain^2 in the linear regime, so eta = s^2 / (8 k) with SNR = s * gain and
            beta = k * gain^2.
  n_add     (1/eta - 1) / 2: noise added by the whole chain, photons referred to the device output, phase-preserving
            (quantum limit 1/2). It includes every loss before the first amplifier, the resonator's internal loss
            (kappa_int / kappa) and the box filter's mismatch, unless those are divided out (eta_matched below).
  T_N       n_add * h f / k_B.

Trust rules (labdev ok of MeasDephasingExperiment and ReadoutSNRExperiment; added 2026-12-14). eta needs k and s
from the regime where beta ~ gain^2 and SNR ~ gain, so each rule asks whether its scan measured that coefficient:
  assess_dephasing: the zero-gain fringe stands out (amplitude >= 10 x its error; it normalises C); the decay is
    resolved: at least 3 non-zero gains with 0.1 < C < 0.9, and the scan reaches beta = k gain_max^2 >= 1; k > 0
    with relative error <= 0.2; the Gaussian law holds down to gain 0 (|ln C0| <= 0.2, C0 the fitted intercept).
    (12-12 run c3n6x, gains 0..800: C = 0.06 at the first non-zero gain 67, the fit of the noise rows gave k < 0.)
  assess_snr: at least 3 gains with SNR >= 0.5, and SNR proportional to gain at all of them within 10 % of the
    fitted s gain (else the readout compresses, or the chain is not linear, and s is biased low); s error <= 10 %.
    (12-12 runs cmck9: SNR 2.7 -> 5.4 over gains 200 -> 1720; cy65r: SNR / gain 0.0155 up to gain 200, 0.011 at 400.)
"""
from __future__ import annotations

import numpy as np

H_OVER_KB = 6.62607015e-34 / 1.380649e-23        # K per Hz


def _lsq(A, y):
    p, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    dof = max(len(y) - A.shape[1], 1)
    s2 = float(np.sum((A @ p - y) ** 2) / dof)
    cov = s2 * np.linalg.pinv(A.T @ A)
    return p, cov


def _axis(z):
    """Unit complex direction of the largest spread of complex points z (PCA)."""
    z = np.ravel(z) - np.mean(z)
    w, v = np.linalg.eigh(np.cov(np.vstack([z.real, z.imag])))
    a = v[:, np.argmax(w)]
    return complex(a[0], a[1])


# ---- measurement-induced dephasing ----------------------------------------------------------------------------------
def fit_dephasing(data: dict) -> dict:
    """Per gain row: x(theta) = a + b cos(theta) + c sin(theta) along the IQ axis of the fringes; amplitude
    A = sqrt(b^2 + c^2), phase phi = atan2(-c, b). Coherence C = A / A(gain 0). Fit ln C = -k gain^2 on the rows with
    C > 0.05 (weighted), and phi = phi0 + p gain^2. Returns arrays and scalars (k per DAC^2, beta at the config gain
    is k * gain^2)."""
    g = np.asarray(data["gains"], float)
    th = np.deg2rad(np.asarray(data["phases_deg"], float))
    z = np.asarray(data["avgi"]) + 1j * np.asarray(data["avgq"])
    ax = _axis(z)
    x = (z * np.conj(ax)).real
    A = np.vstack([np.ones_like(th), np.cos(th), np.sin(th)]).T
    amp, amp_err, phi = [], [], []
    for row in x:
        p, cov = _lsq(A, row)
        a = float(np.hypot(p[1], p[2]))
        amp.append(a)
        amp_err.append(float(np.sqrt(max((p[1] ** 2 * cov[1, 1] + p[2] ** 2 * cov[2, 2]) / max(a, 1e-12) ** 2, 0))))
        phi.append(float(np.arctan2(-p[2], p[1])))
    amp, amp_err = np.asarray(amp), np.asarray(amp_err)
    i0 = int(np.argmin(np.abs(g)))
    C = amp / amp[i0]
    C_err = C * np.hypot(amp_err / np.maximum(amp, 1e-12), amp_err[i0] / amp[i0])
    use = (C > 0.05) & (g != 0)
    # ln C = ln C0 - k g^2 (C0 free: the zero-gain row has its own noise)
    y = np.log(C[use])
    w = 1.0 / np.maximum(C_err[use] / C[use], 1e-3)
    M = np.vstack([np.ones(use.sum()), -g[use] ** 2]).T
    p, cov = _lsq(M * w[:, None], y * w)
    k, k_err = float(p[1]), float(np.sqrt(cov[1, 1]))
    ph = np.unwrap(np.asarray(phi))
    ok = C > 0.1
    pp, pcov = _lsq(np.vstack([np.ones(ok.sum()), g[ok] ** 2]).T, ph[ok])
    return dict(fringe_amp=amp, fringe_amp_err=amp_err, coherence=C, coherence_err=C_err, stark_phase=ph - ph[i0],
                beta_per_gain2=k, beta_per_gain2_err=k_err, lnC0=float(p[0]),
                stark_phase_per_gain2=float(pp[1]), stark_phase_per_gain2_err=float(np.sqrt(pcov[1, 1])))


# ---- single-shot SNR ------------------------------------------------------------------------------------------------
def _mixture(xg, xe, wg=None, we=None, iters=200):
    """Two Gaussians with a shared sigma, means mg, me, fitted jointly to the g-prepared shots xg (fraction wg in e)
    and the e-prepared shots xe (fraction we in g), by EM. wg / we fixed when given."""
    mg, me = np.median(xg), np.median(xe)
    s = 0.5 * (np.std(xg) + np.std(xe))
    fg = 0.02 if wg is None else wg
    fe = 0.05 if we is None else we
    for _ in range(iters):
        def resp(x, m_own, m_other, f_other):        # probability each shot belongs to the other Gaussian
            lo = f_other * np.exp(-0.5 * ((x - m_other) / s) ** 2)
            hi = (1 - f_other) * np.exp(-0.5 * ((x - m_own) / s) ** 2)
            return lo / np.maximum(lo + hi, 1e-300)
        rg, re = resp(xg, mg, me, fg), resp(xe, me, mg, fe)       # rg: g-shots in e;  re: e-shots in g
        if wg is None:
            fg = float(np.mean(rg))
        if we is None:
            fe = float(np.mean(re))
        wg_g, we_e = 1 - rg, 1 - re               # weights for the g Gaussian / e Gaussian
        mg = float((np.sum(wg_g * xg) + np.sum(re * xe)) / (np.sum(wg_g) + np.sum(re)))
        me = float((np.sum(rg * xg) + np.sum(we_e * xe)) / (np.sum(rg) + np.sum(we_e)))
        var = (np.sum(wg_g * (xg - mg) ** 2) + np.sum(re * (xe - mg) ** 2) + np.sum(rg * (xg - me) ** 2)
               + np.sum(we_e * (xe - me) ** 2)) / (xg.size + xe.size)
        s = float(np.sqrt(var))
    return mg, me, s, fg, fe


def fit_snr(data: dict) -> dict:
    """Per gain: rotate so the g -> e mean difference is along +I; perpendicular sigma from both states (state mixture
    does not move shots across the axis); along the axis a two-Gaussian mixture with a shared sigma. The mixture
    fractions (g-prepared in e, e-prepared in g) are fitted at the highest gain and fixed at the lower gains, where
    the Gaussians overlap. SNR = |me - mg| / sigma. Fit SNR = s * gain (through 0) on all gains."""
    g = np.asarray(data["gains"], float)
    zg = np.asarray(data["Ig"]) + 1j * np.asarray(data["Qg"])
    ze = np.asarray(data["Ie"]) + 1j * np.asarray(data["Qe"])
    order = np.argsort(g)[::-1]
    out = {k: np.zeros(g.size) for k in ("snr", "sigma", "sigma_perp", "sep", "mu_g_i", "mu_g_q", "mu_e_i", "mu_e_q")}
    wg = we = None
    for n, idx in enumerate(order):
        a, b = zg[idx], ze[idx]
        d = np.median(b) - np.median(a)
        if n > 0:      # direction from the highest gain (low-gain medians are noisy); separation sign kept
            d = out["_dir"]
        u = d / abs(d)
        xa, xb = (a * np.conj(u)).real, (b * np.conj(u)).real
        ya, yb = (a * np.conj(u)).imag, (b * np.conj(u)).imag
        mg, me, s, fg, fe = _mixture(xa, xb, wg, we)
        if n == 0:
            wg, we, out["_dir"] = fg, fe, d
            out["frac_g_in_e"], out["frac_e_in_g"] = fg, fe
        out["snr"][idx] = abs(me - mg) / s
        out["sigma"][idx] = s
        out["sigma_perp"][idx] = float(np.sqrt(0.5 * (np.var(ya) + np.var(yb))))
        out["sep"][idx] = abs(me - mg)
        mgz, mez = mg * u + 1j * np.mean(ya) * u, me * u + 1j * np.mean(yb) * u
        out["mu_g_i"][idx], out["mu_g_q"][idx] = mgz.real, mgz.imag
        out["mu_e_i"][idx], out["mu_e_q"][idx] = mez.real, mez.imag
    out.pop("_dir")
    out.update(snr_line(g, out["snr"]))
    return out


def snr_line(gains, snr) -> dict:
    """SNR = s * gain, least squares through 0 on all gains, error from the scatter: snr_per_gain, snr_per_gain_err."""
    g, snr = np.asarray(gains, float), np.asarray(snr, float)
    s_fit = float(np.sum(g * snr) / np.sum(g * g))
    r = snr - s_fit * g
    s_err = float(np.sqrt(np.sum(r ** 2) / max(g.size - 1, 1) / np.sum(g * g)))
    return dict(snr_per_gain=s_fit, snr_per_gain_err=s_err)


def _verdict(rule, checks, **values):
    reason = next((why for good, why in checks if not good), "")
    return dict(ok=not reason, reason=reason, rule=rule, **{k: float(v) for k, v in values.items()})


def assess_dephasing(gains, fit: dict, *, min_zero_sig=10.0, min_rows=3, band=(0.1, 0.9), min_beta_max=1.0,
                     max_rel_err=0.2, max_abs_lnc0=0.2) -> dict:
    """Trust rule of fit_dephasing (module doc). fit: its output. Returns ok, reason, rule and the numbers it used."""
    g = np.asarray(gains, float)
    C = np.asarray(fit["coherence"], float)
    amp, amp_err = np.asarray(fit["fringe_amp"], float), np.asarray(fit["fringe_amp_err"], float)
    i0 = int(np.argmin(np.abs(g)))
    zsig = amp[i0] / amp_err[i0] if amp_err[i0] > 0 else np.inf
    k, k_err, lnc0 = float(fit["beta_per_gain2"]), float(fit["beta_per_gain2_err"]), float(fit["lnC0"])
    rows = int(np.sum((g != 0) & (C > band[0]) & (C < band[1])))
    beta_max = k * float(np.max(np.abs(g))) ** 2
    rel = k_err / k if k > 0 else np.inf
    return _verdict("measurement-induced dephasing", [
        (np.all(np.isfinite([k, k_err, lnc0])), "fit did not converge"),
        (zsig >= min_zero_sig, f"no zero-gain fringe to normalise: amplitude / error = {zsig:.1f} < {min_zero_sig:g}"),
        (rows >= min_rows, f"decay not resolved: {rows} gains with {band[0]} < C < {band[1]}, need {min_rows} "
                           f"(gain step too coarse or range too small)"),
        (k > 0, f"dephasing rate k = {k:.3g} <= 0"),
        (beta_max >= min_beta_max, f"the scan reaches beta = {beta_max:.2f} < {min_beta_max:g} at the highest gain"),
        (rel <= max_rel_err, f"k error {rel:.0%} of k > {max_rel_err:.0%}"),
        (abs(lnc0) <= max_abs_lnc0, f"C does not follow exp(-k gain^2) down to gain 0: ln C0 = {lnc0:.2f}"),
    ], beta_per_gain2=k, beta_per_gain2_err=k_err, beta_max=beta_max, decay_rows=rows, lnC0=lnc0,
        zero_gain_sig=zsig)


def assess_snr(gains, fit: dict, *, min_snr=0.5, min_points=3, max_dev=0.1, max_rel_err=0.1) -> dict:
    """Trust rule of fit_snr (module doc). fit: its output. Returns ok, reason, rule and the numbers it used."""
    g = np.asarray(gains, float)
    snr = np.asarray(fit["snr"], float)
    s, s_err = float(fit["snr_per_gain"]), float(fit["snr_per_gain_err"])
    use = snr >= min_snr
    dev = (snr[use] - s * g[use]) / (s * g[use]) if s > 0 and use.any() else np.array([np.inf])
    worst = int(np.argmax(np.abs(dev)))
    rel = s_err / s if s > 0 else np.inf
    return _verdict("single-shot SNR per gain", [
        (np.isfinite(s) and np.isfinite(s_err), "fit did not converge"),
        (int(use.sum()) >= min_points, f"{int(use.sum())} gains with SNR >= {min_snr}, need {min_points}"),
        (float(np.max(np.abs(dev))) <= max_dev,
         f"SNR not proportional to gain: {dev[worst]:+.0%} from s x gain at gain {g[use][worst]:.0f} "
         f"(> {max_dev:.0%}; compression or a nonlinear chain)"),
        (rel <= max_rel_err, f"s error {rel:.0%} of s > {max_rel_err:.0%}"),
    ], snr_per_gain=s, snr_per_gain_err=s_err, max_dev=float(np.max(np.abs(dev))), n_resolved=int(use.sum()))


# ---- readout traces -------------------------------------------------------------------------------------------------
def fit_traces(data: dict, cfg) -> dict:
    """Averaged traces of g and e: d(t) = z_e - z_g. The box window of the single-shot readout is
    [trig_offset, trig_offset + readout_length] from the pulse start. For white noise the matched filter improves
    SNR^2 over the box by R = T_box * integral |d|^2 dt / |integral_box d dt|^2 (the matched filter integrates the
    whole trace). Returned: window, R, the fraction of integral |d|^2 inside the window."""
    from mmlab import hw as HW
    t = np.asarray(data["t_us"], float)
    z = np.asarray(data["i"]) + 1j * np.asarray(data["q"])
    d = z[1] - z[0]
    dt = float(t[1] - t[0])
    ro = cfg.device.readout
    t0 = HW.trig_offset_us(ro, 0)
    L = float(ro.readout_length[0] if isinstance(ro.readout_length, (list, tuple)) else ro.readout_length)
    box = (t >= t0) & (t < t0 + L)
    e_all = float(np.sum(np.abs(d) ** 2) * dt)
    e_box = float(np.sum(np.abs(d[box]) ** 2) * dt)
    box_int = np.sum(d[box]) * dt
    R = float(L * e_all / max(abs(box_int) ** 2, 1e-30))
    return dict(window_start_us=t0, window_len_us=L, matched_gain_R=R, energy_frac_in_window=e_box / e_all,
                dt_us=dt)


def efficiency(snr_per_gain, snr_err, beta_per_gain2, beta_err, f_hz, R=1.0):
    """eta = s^2 / (8 k) (box filter), eta_matched = eta * R; n_add and T_N for each."""
    eta = snr_per_gain ** 2 / (8 * beta_per_gain2)
    eta_err = eta * np.hypot(2 * snr_err / snr_per_gain, beta_err / beta_per_gain2)
    out = dict(eta_box=eta, eta_box_err=eta_err)
    for tag, e, ee in (("box", eta, eta_err), ("matched", eta * R, eta_err * R)):
        n = (1 / e - 1) / 2
        out[f"n_add_{tag}"] = n
        out[f"n_add_{tag}_err"] = ee / (2 * e ** 2)
        out[f"T_N_{tag}_K"] = n * H_OVER_KB * f_hz
        out[f"T_N_{tag}_K_err"] = ee / (2 * e ** 2) * H_OVER_KB * f_hz
    out["eta_matched"] = eta * R
    return out


# ---- figures --------------------------------------------------------------------------------------------------------
def display(expt, data):
    import matplotlib.pyplot as plt
    if "phases_deg" in data:
        if "coherence" not in data:
            data.update(fit_dephasing(data))
        g = data["gains"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].errorbar(g, data["coherence"], data["coherence_err"], fmt="o", label="data")
        gg = np.linspace(0, g.max(), 200)
        ax[0].plot(gg, np.exp(data["lnC0"] - data["beta_per_gain2"] * gg ** 2), label="exp(-k G^2)")
        ax[0].set_yscale("log")
        ax[0].set_xlabel("readout tone gain G (DAC units)")
        ax[0].set_ylabel("Ramsey coherence |rho_ge(G)| / |rho_ge(0)| (dimensionless)")
        ax[0].set_title(f"k = {data['beta_per_gain2']:.3g} +- {data['beta_per_gain2_err']:.2g} per DAC^2")
        ax[0].legend()
        ax[1].plot(g, data["stark_phase"], "o")
        ax[1].plot(gg, data["stark_phase_per_gain2"] * gg ** 2)
        ax[1].set_xlabel("readout tone gain G (DAC units)")
        ax[1].set_ylabel("Ramsey phase shift (rad)")
        ax[1].set_title("Stark phase of the readout pulse")
        fig.tight_layout()
        return fig
    if "Ig" in data:
        if "snr" not in data:
            data.update(fit_snr(data))
        g = data["gains"]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        ax[0].plot(g, data["snr"], "o")
        ax[0].plot([0, g.max()], [0, data["snr_per_gain"] * g.max()])
        ax[0].set_xlabel("readout gain G (DAC units)")
        ax[0].set_ylabel("SNR = |mu_e - mu_g| / sigma (dimensionless)")
        ax[1].plot(g, data["sigma"], "o", label="along g-e axis")
        ax[1].plot(g, data["sigma_perp"], "s", label="perpendicular")
        ax[1].set_xlabel("readout gain G (DAC units)")
        ax[1].set_ylabel("single-shot sigma (ADC units per sample)")
        ax[1].legend()
        k = int(np.argmax(g))
        zg = np.asarray(data["Ig"][k]) + 1j * np.asarray(data["Qg"][k])
        ze = np.asarray(data["Ie"][k]) + 1j * np.asarray(data["Qe"][k])
        ax[2].plot(zg.real, zg.imag, ".", ms=1, alpha=0.3, label="g prepared")
        ax[2].plot(ze.real, ze.imag, ".", ms=1, alpha=0.3, label="e prepared")
        ax[2].set_xlabel("I (ADC units per sample)")
        ax[2].set_ylabel("Q (ADC units per sample)")
        ax[2].set_title(f"G = {g[k]:.0f}")
        ax[2].legend(markerscale=10)
        ax[2].set_aspect("equal")
        fig.tight_layout()
        return fig
    if "t_us" in data and "freqs" in data:
        t, g, fr = data["t_us"], data["gains"], data["freqs"]
        z = np.asarray(data["i"]) + 1j * np.asarray(data["q"])
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for j, f in enumerate(fr):
            ax[0].plot(t, np.abs(z[-1, j]), label=f"IF {f:.2f} MHz, G = {g[-1]:.0f}")
            amp = [np.abs(np.mean(z[k, j][len(t) // 3: 2 * len(t) // 3])) for k in range(len(g))]
            ax[1].plot(g, np.asarray(amp) / g, "o-", label=f"IF {f:.2f} MHz")
        ax[0].set_xlabel("time from readout pulse start (us)")
        ax[0].set_ylabel("demodulated amplitude (ADC units)")
        ax[0].legend(fontsize=7)
        ax[1].set_xlabel("readout gain G (DAC units)")
        ax[1].set_ylabel("|mean IQ, middle third of trace| / G (ADC units per DAC unit)")
        ax[1].set_title("flat = linear")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        return fig
    if "t_us" in data:
        t = data["t_us"]
        z = np.asarray(data["i"]) + 1j * np.asarray(data["q"])
        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
        ax.plot(t, np.abs(z[0]), label="|z_g|")
        ax.plot(t, np.abs(z[1]), label="|z_e|")
        ax.plot(t, np.abs(z[1] - z[0]), label="|z_e - z_g|")
        if "window_start_us" in data:
            ax.axvspan(data["window_start_us"], data["window_start_us"] + data["window_len_us"], alpha=0.15,
                       label="integration window")
        ax.set_xlabel("time from readout pulse start (us)")
        ax.set_ylabel("demodulated amplitude (ADC units)")
        ax.legend()
        fig.tight_layout()
        return fig


# ---- resonator in reflection ----------------------------------------------------------------------------------------
def reflection(p, f, sign=1, fc=0.0):
    """S(f) = a (1 + b (f - fc)) exp(i(alpha - 2 pi f tau)) [1 - 2 r e^{i phi} / (1 + 2 i sign (f - f0) / kappa)].
    f, f0, kappa in MHz, tau in us; r = kappa_ext / kappa (1: lossless port), phi: impedance mismatch (asymmetry).
    sign = -1 when the IF axis runs opposite to RF (RF = LO - IF)."""
    a, b, alpha, tau, r, phi, kap, f0 = p
    return a * (1 + b * (f - fc)) * np.exp(1j * (alpha - 2 * np.pi * f * tau)) * \
        (1 - 2 * r * np.exp(1j * phi) / (1 + 2j * sign * (f - f0) / kap))


def fit_reflection(f, z, tau0=0.2, kappa0=0.6):
    """Least-squares fit of `reflection` to one complex trace; tries both signs and a few starting phases. Fit at a
    drive in the linear regime (BF5: readout gain <= ~150). -> dict of values, errors, sign, rms residual."""
    from scipy.optimize import least_squares
    f, z = np.asarray(f, float), np.asarray(z, complex)
    fc = float(np.mean(f))
    best = None
    for s in (1, -1):
        for phi0 in (-0.5, 0.0, 0.5):
            for r0 in (0.6, 0.9):
                zr = z * np.exp(2j * np.pi * f * tau0)
                p0 = [np.abs(z).mean(), 0.0, float(np.angle(zr[0])), tau0, r0, phi0, kappa0,
                      f[np.argmax(np.abs(np.gradient(np.unwrap(np.angle(zr)))))]]

                def res(p):
                    d = reflection(p, f, s, fc) - z
                    return np.r_[d.real, d.imag]
                try:
                    r = least_squares(res, p0, x_scale="jac", max_nfev=20000)
                except Exception:      # noqa: BLE001
                    continue
                if best is None or r.cost < best[0].cost:
                    best = (r, s)
    r, s = best
    dof = max(r.fun.size - len(r.x), 1)
    err = np.sqrt(np.diag(np.linalg.pinv(r.jac.T @ r.jac) * (2 * r.cost / dof)))
    names = ["a", "b", "alpha", "tau_us", "kext_over_k", "phi", "kappa_MHz", "f0"]
    out = {n: float(v) for n, v in zip(names, r.x)}
    out.update({f"{n}_err": float(e) for n, e in zip(names, err)})
    out.update(sign=s, fc=fc, kappa_MHz=abs(out["kappa_MHz"]),
               rms=float(np.sqrt(np.mean(np.abs(reflection(r.x, f, s, fc) - z) ** 2))))
    return out
