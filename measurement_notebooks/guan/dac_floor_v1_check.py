# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # DAC small-level floor: is it on tProc v1 too?
#
# Claim (dac-linearity-20261204.pdf, measured on the tProc v2 firmware): every non-zero arb
# sample on DAC 22 (qubit) and DAC 23 (man2) delivers at least about 70 codes. On the qubit
# line that is a Rabi rate floor of about 60 kHz.
#
# Test on v1: amplitude Rabi on the qubit (gen 2 = DAC 22) with a long gauss arb pulse
# (sigma = 1 us, length 4 us, about 25600 samples). The gain register is swept in the program.
#
# - Linear line: P_e(G) = sin^2(pi G / 2 G_pi). G_pi comes from the coarse scan.
# - Floor (v2 claim): for 0 < G < about 50, P_e is flat at about 0.3. G = 0 gives P_e = 0.

# %% Cell 1: imports and queue
from copy import deepcopy

import h5py
import matplotlib.pyplot as plt
import numpy as np
from qick.helpers import gauss
from scipy.optimize import curve_fit

import experiments as meas
from experiments import CharacterizationRunner, MultimodeStation
from job_server import JobClient
from slab import AttrDict

client = JobClient()
client.print_queue()

# %% Cell 2: station, pinned to the v1 calibration that jonginn made on 2026-12-04
station = MultimodeStation(
    user="guan",
    experiment_name="261204_dac_floor_v1",
    project="dac_linearity",
    hardware_config="CFG-HW-20261204-00036",
    multiphoton_config="CFG-MP-20260121-00001",
    storage_man_file="CFG-M1-20261204-00013",
    floquet_file="CFG-FL-20261204-00031",
    log_measurements=True,
)
pi_ge = station.hardware_cfg.device.qubit.pulses.pi_ge
print("pi_ge gain", pi_ge.gain, "sigma", pi_ge.sigma, "f_ge", station.hardware_cfg.device.qubit.f_ge)

# %% Cell 3: defaults and runner
SIGMA_US = 1.0  # gauss sigma; the envelope is 4 sigma long

floor_defaults = AttrDict(dict(
    start=0,
    step=2,
    expts=51,
    reps=1000,
    rounds=1,
    sigma_test=SIGMA_US,
    qubit=0,
    qubits=[0],
    pulse_type="gauss",
    drag_beta=0.0,
    pulse_ge_init=False,
    pulse_ge_after=False,
    checkZZ=False,
    checkEF=False,
    flat_length=0,
    normalize=False,
    single_shot=False,
    singleshot_reps=10000,
    span=50,
    user_defined_freq=[False, 0.0],
    prepulse=False,
    postpulse=False,
    active_reset=False,
))


def floor_preproc(station, default_expt_cfg, **kwargs):
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update(kwargs)
    return expt_cfg


floor_runner = CharacterizationRunner(
    station=station,
    ExptClass=meas.AmplitudeRabiExperiment,
    default_expt_cfg=floor_defaults,
    preprocessor=floor_preproc,
    postprocessor=None,
    job_client=client,
)

# Two scans of the same pulse: fine (0..100, step 2) and coarse (0..800, step 16, for G_pi)
SCANS = [
    dict(start=0, step=2, expts=51),
    dict(start=0, step=16, expts=51),
]

# %% Cell 4: mock check (board resources, program compiles)
station.use_mock_instruments()
mock_expts = floor_runner.execute(overrides=SCANS, reps=10, relax_delay=2500)
station.use_real_instruments()

# %% Cell 5: submit to the queue (one job at a time; priority 1 puts each short job right after
# the job that is running now)
floor_expts = floor_runner.execute(
    overrides=SCANS, batch_size=1, priority=1, relax_delay=2500, postprocess=False
)
floor_job_ids = list(floor_runner.last_job_ids)
print(floor_job_ids, [e.fname for e in floor_expts])

# %% Cell 6: analysis (model-light: data, linear prediction from the coarse scan)


def load_scan(fname):
    with h5py.File(fname, "r") as f:
        return np.array(f["xpts"]).ravel(), np.array(f["avgi"]).ravel(), np.array(f["avgq"]).ravel()


def gauss_mean_fraction(sigma_us):
    """Mean of the normalized gauss envelope that add_gauss loads (sigma, 4 sigma long)."""
    soccfg = station.soccfg
    gch = station.hardware_cfg.hw.soc.dacs.qubit.ch[0]
    spc = soccfg["gens"][gch]["samps_per_clk"]
    sigma = soccfg.us2cycles(sigma_us, gen_ch=gch) * spc
    env = gauss(mu=2 * sigma, si=sigma, length=4 * sigma, maxv=1.0)
    return env.mean(), len(env)


(xf, If, Qf), (xc, Ic, Qc) = [load_scan(e.fname) for e in floor_expts]

# Signal axis: the IQ direction from G = 0 to the extreme of the coarse scan
z0 = complex(Ic[0], Qc[0])
zc = Ic + 1j * Qc
zmax = zc[np.argmax(np.abs(zc - z0))]
axis = (zmax - z0) / abs(zmax - z0)


def project(I, Q):
    return np.real(((I + 1j * Q) - z0) * np.conj(axis))


pc, pf = project(Ic, Qc), project(If, Qf)


def rabi(G, A, G_pi):
    return A * np.sin(np.pi * G / (2 * G_pi)) ** 2


# Fit only G >= 200 so that the small-level region does not set G_pi
sel = xc >= 200
(A, G_pi), _ = curve_fit(rabi, xc[sel], pc[sel], p0=[pc[sel].max(), 325])
Pc, Pf = pc / A, pf / A
print(f"G_pi = {G_pi:.1f}, contrast A = {A:.4g}")

# Floor (v2 claim), as a number only: every sample delivers about 70 codes
mean_frac, nsamp = gauss_mean_fraction(SIGMA_US)
theta_floor = np.pi * 70 / (G_pi * mean_frac)
print(f"{nsamp} samples; floor claim predicts P_e ~ {np.sin(theta_floor / 2) ** 2:.2f} for small G > 0")

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
G = np.linspace(0, xc.max(), 400)
axs[0].plot(xc, Pc, "o", ms=4, label="coarse")
axs[0].plot(xf, Pf, ".", ms=4, label="fine")
axs[0].plot(G, rabi(G, 1, G_pi), "-", label=f"linear, G_pi = {G_pi:.0f}")
axs[0].set(xlabel="gain register G (codes)", ylabel="P_e (normalized)")
g = np.linspace(0, xf.max(), 200)
axs[1].plot(xf, Pf, "o", ms=4, label="fine scan")
axs[1].plot(g, rabi(g, 1, G_pi), "-", label="linear (from coarse fit)")
axs[1].axhline(np.sin(theta_floor / 2) ** 2, ls="--", c="k", label="floor claim (~70 codes)")
axs[1].set(xlabel="gain register G (codes)", ylabel="P_e (normalized)")
for ax in axs:
    ax.legend()
fig.suptitle(f"Qubit DAC 22, gauss arb sigma = {SIGMA_US} us, tProc v1")
fig.tight_layout()
plt.show()

# %% Cell 7: log the analysis to the vault
entry = station.log_analysis(
    fig,
    title="DAC small-level floor on tProc v1 (qubit line)",
    job_ids=floor_job_ids,
    note="",
    author="Claude",
)
print(entry)

# %% [markdown]
# ## Phase of the delivered drive (Brad's qubit Bloch-rotation probe)
#
# hpi_ge at phase alpha, then the test gauss at phase 0 with the gain swept. The test phase
# relative to the hpi is phi = -alpha. For each gain (eq. 9-10 of the PDF):
# z_phi = -cos(phi + psi) sin(eps), X = (z180 - z0)/2, Y = (z90 - z270)/2, eps e^{i psi}.
# psi has an unknown offset (frame convention), so we compare psi(G) - psi(large G).
# The test gauss is shorter (sigma 0.25 us), so that eps < pi/2 over the whole scan.

# %% Cell 8: phase scan, 4 jobs (one per hpi phase)
SIGMA_PH_US = 0.25
ALPHAS = [0, 90, 180, 270]
hpi = station.hardware_cfg.device.qubit.pulses.hpi_ge
f_ge = station.hardware_cfg.device.qubit.f_ge[0]


def hpi_prepulse(alpha_deg):
    return [[f_ge], [hpi.gain[0]], [0], [alpha_deg], [2], ["gauss"], [hpi.sigma[0]]]


PHASE_SCANS = [
    dict(start=0, step=6, expts=67, sigma_test=SIGMA_PH_US, prepulse=True,
         gate_based=False, pre_sweep_pulse=hpi_prepulse(a))
    for a in ALPHAS
]

station.use_mock_instruments()
_ = floor_runner.execute(overrides=PHASE_SCANS[:1], reps=10, relax_delay=2500)
station.use_real_instruments()

# %% Cell 9: submit the phase scan
phase_expts = floor_runner.execute(
    overrides=PHASE_SCANS, batch_size=1, priority=1, relax_delay=2500, postprocess=False
)
phase_job_ids = list(floor_runner.last_job_ids)
print(phase_job_ids)

# %% Cell 10: phase analysis, against the v2 curve (Table 1 of the PDF, qubit column)


def gauss_env(sigma_us):
    """The normalized envelope that add_gauss loads (sigma, 4 sigma long)."""
    gch = station.hardware_cfg.hw.soc.dacs.qubit.ch[0]
    spc = station.soccfg["gens"][gch]["samps_per_clk"]
    sigma = station.soccfg.us2cycles(sigma_us, gen_ch=gch) * spc
    return gauss(mu=2 * sigma, si=sigma, length=4 * sigma, maxv=1.0)


# v2 qubit transfer curve (PDF Table 1): commanded c, |g|, phase of g (deg)
V2_C = np.array([3, 6, 12, 25, 50, 100, 200, 400, 800, 1600])
V2_G = np.array([25.0, 13.3, 5.16, 2.81, 1.62, 1.02, 1.10, 0.98, 1.03, 1.00])
V2_PH = np.array([75, 69, 68, 57, 33, 20, 5, 3, 3, 1])


def v2_delivered(c):
    """Delivered complex level per sample from the v2 curve, interpolated in log c (model)."""
    lc = np.log(np.clip(np.abs(c), V2_C[0], V2_C[-1]))
    level = np.where(np.abs(c) < V2_C[0], V2_C[0] * V2_G[0],
                     np.where(np.abs(c) > V2_C[-1], np.abs(c),
                              np.abs(c) * np.interp(lc, np.log(V2_C), V2_G)))
    ph = np.radians(np.interp(lc, np.log(V2_C), V2_PH))
    return np.sign(c) * level * np.exp(1j * ph) * (c != 0)


def wrap_deg(d):
    return (d + 180) % 360 - 180


# IQ -> z with the g point and contrast of job 276 (Cell 6)
z_by_phi = {}
for a, e in zip(ALPHAS, phase_expts):
    xg, I, Q = load_scan(e.fname)
    z_by_phi[(-a) % 360] = 1 - 2 * project(I, Q) / A
X = (z_by_phi[180] - z_by_phi[0]) / 2
Y = (z_by_phi[90] - z_by_phi[270]) / 2
eps = np.arcsin(np.clip(np.hypot(X, Y), 0, 1))
psi = np.degrees(np.angle(X + 1j * Y))
zmean = np.mean([z_by_phi[p] for p in (0, 90, 180, 270)], axis=0)
print("mean of the 4 z (should be ~0):", np.round(zmean[[0, 1, 5, 20, -1]], 3))

ref = xg >= 300
psi_ref = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(psi[ref])))))
dpsi = wrap_deg(psi - psi_ref)

# Models: linear, and the v2 curve applied to every sample of this envelope
env1, envp = gauss_env(SIGMA_US), gauss_env(SIGMA_PH_US)
k_rad = np.pi / (G_pi * env1.sum())  # rotation per code-sample, from the sigma = 1 us fit
Gm = np.arange(1, xg.max() + 1)
S = np.array([v2_delivered(G * envp).sum() for G in Gm])
eps_v2 = k_rad * np.abs(S)
ph_v2 = np.degrees(np.angle(S))
ph_v2 = wrap_deg(ph_v2 - np.degrees(np.angle(np.mean(np.exp(1j * np.radians(ph_v2[Gm >= 300]))))))

fig2, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].plot(xg, eps, "o", ms=4, label="v1 measured")
axs[0].plot(Gm, k_rad * Gm * envp.sum(), "-", label="linear")
axs[0].plot(Gm, eps_v2, "--", label="v2 curve (model)")
axs[0].set(xlabel="gain register G (codes)", ylabel="rotation eps (rad)")
axs[1].plot(xg[1:], dpsi[1:], "o", ms=4, label="v1 measured")
axs[1].plot(Gm, ph_v2, "--", label="v2 curve (model)")
axs[1].axhline(0, c="k", lw=0.5)
axs[1].set(xlabel="gain register G (codes)", ylabel="psi(G) - psi(G >= 300) (deg)")
for ax in axs:
    ax.legend()
fig2.suptitle(f"Qubit DAC 22, gauss arb sigma = {SIGMA_PH_US} us, after hpi_ge, tProc v1")
fig2.tight_layout()
plt.show()

# %% [markdown]
# ## 2026-12-05: DAC code toggles (is it the zero crossing?)
#
# DacCodeToggleExperiment (experiments/single_qubit/dac_code_toggle.py) plays the envelope
# memory directly (outsel='input', no DDS), so we set the 14-bit DAC codes. A 1-LSB toggle at
# f_ge commands only a few codes; a linear DAC gives P_e ~ 0. Between toggles, only the bits
# that flip change. g and e references are in the same job.

# %% Cell 11: waveforms, runner, mock check
from experiments.single_qubit.dac_code_toggle import DacCodeToggleExperiment


def tog(label, lo, hi):
    return dict(label=label, kind="toggle", lo=lo, hi=hi)


TOGGLE_WAVEFORMS = [
    dict(label="g ref", kind="zero"),
    dict(label="e ref", kind="pi"),
    tog("T1 0|-1 (14 bits, sign)", -1, 0),
    tog("T8 -1|+1 (13 bits, sign)", -1, 1),
    tog("T2 0|+1 (1 bit)", 0, 1),
    tog("T3 -2|-1 (1 bit)", -2, -1),
    tog("T4 224|225 (1 bit)", 224, 225),
    tog("T5 255|256 (9 bits)", 255, 256),
    tog("T6 -257|-256 (9 bits)", -257, -256),
    tog("T7 2047|2048 (12 bits)", 2047, 2048),
    dict(label="S1 sine +-8 at 0", kind="sine", amp=8, center=0),
    dict(label="S2 sine +-8 at code 228", kind="sine", amp=8, center=914),
    dict(label="B baseline 228", kind="baseline", base=228),
    dict(label="CAL sine 1000, 0.25 us", kind="sine", amp=1000, center=0, t_on_us=0.25),
]
rng = np.random.default_rng(0)
TOGGLE_LIST = [TOGGLE_WAVEFORMS[i] for i in rng.permutation(2 * len(TOGGLE_WAVEFORMS)) % len(TOGGLE_WAVEFORMS)]

toggle_runner = CharacterizationRunner(
    station=station,
    ExptClass=DacCodeToggleExperiment,
    default_expt_cfg=AttrDict(dict(waveforms=TOGGLE_LIST, reps=1000, qubits=[0], qubit=0)),
    preprocessor=floor_preproc,
    postprocessor=None,
    job_client=client,
)
station.use_mock_instruments()
mock_toggle = toggle_runner.execute(reps=10, relax_delay=2500)
station.use_real_instruments()

# %% Cell 12: submit (one job, about 3 min)
toggle_expt = toggle_runner.execute(priority=1, relax_delay=2500, postprocess=False)
toggle_job_ids = list(toggle_runner.last_job_ids)
print(toggle_job_ids, toggle_expt.fname)

# %% Cell 13: toggle analysis
NU_G = 0.5 / (G_pi * gauss_env(SIGMA_US).sum() / station.soccfg["gens"][2]["fs"])  # MHz per gain code (test 1)
with h5py.File(toggle_expt.fname, "r") as f:
    zt = np.array(f["avgi"]) + 1j * np.array(f["avgq"])
labels_t = [w["label"] for w in toggle_expt.cfg.expt.waveforms]
kinds_t = np.array([w["kind"] for w in toggle_expt.cfg.expt.waveforms])
zg_t, ze_t = zt[kinds_t == "zero"].mean(), zt[kinds_t == "pi"].mean()
pe_t = np.real((zt - zg_t) * np.conj(ze_t - zg_t)) / abs(ze_t - zg_t) ** 2
rows = []
for w in TOGGLE_WAVEFORMS:
    sel = [i for i, l in enumerate(labels_t) if l == w["label"]]
    p = pe_t[sel]
    theta = 2 * np.arcsin(np.sqrt(np.clip(p.mean(), 0, 1)))
    t_on = w.get("t_on_us", 3.5)
    level_g = theta / (2 * np.pi * NU_G * t_on) if w["kind"] not in ("zero", "pi") else np.nan
    rows.append((w["label"], p.mean(), abs(p[0] - p[-1]) / 2, theta, level_g))
    print(f"{w['label']:28s} P_e = {p.mean():.3f} +- {abs(p[0] - p[-1]) / 2:.3f}   theta = {theta:.2f} rad"
          f"   level ~ {level_g:6.1f} gain codes")
print(f"NU_G = {NU_G * 1e3:.3f} kHz per gain code")

fig3, ax = plt.subplots(figsize=(10, 4))
for x, (lab, pm, pe_err, th, lv) in enumerate(rows):
    sel = [i for i, l in enumerate(labels_t) if l == lab]
    ax.plot([x] * len(sel), pe_t[sel], "o", c="C0")
ax.set_xticks(range(len(rows)), [r[0] for r in rows], rotation=45, ha="right")
ax.set(ylabel="P_e", title="1-LSB DAC code toggles at f_ge, 3.5 us, outsel='input' (qubit DAC 22)")
ax.axhline(0, c="k", lw=0.5)
fig3.tight_layout()
plt.show()

# %% Cell 14: bit-position scan: toggles 2^k - 1 <-> 2^k (k + 1 bits flip) and the negative mirrors
BITSCAN_WAVEFORMS = [dict(label="g ref", kind="zero"), dict(label="e ref", kind="pi")]
for k in range(1, 14):
    BITSCAN_WAVEFORMS.append(tog(f"+ {2**k - 1}|{2**k} ({k + 1} bits)", 2**k - 1, 2**k))
    BITSCAN_WAVEFORMS.append(tog(f"- {-2**k - 1}|{-2**k} ({k + 1} bits)", -2**k - 1, -2**k))
# 14-bit codes are -8192..8191: drop the toggles outside (+8191|8192 and -8193|-8192)
BITSCAN_WAVEFORMS = [w for w in BITSCAN_WAVEFORMS
                     if w["kind"] != "toggle" or (w["lo"] >= -8192 and w["hi"] <= 8191)]
BITSCAN_LIST = [BITSCAN_WAVEFORMS[i] for i in rng.permutation(2 * len(BITSCAN_WAVEFORMS)) % len(BITSCAN_WAVEFORMS)]
print(len(BITSCAN_WAVEFORMS), "waveforms,", len(BITSCAN_LIST), "programs")

station.use_mock_instruments()
_ = toggle_runner.execute(waveforms=BITSCAN_LIST, reps=10, relax_delay=2500)
station.use_real_instruments()
bitscan_expt = toggle_runner.execute(waveforms=BITSCAN_LIST, priority=1, relax_delay=2500, postprocess=False)
bitscan_job_ids = list(toggle_runner.last_job_ids)
print(bitscan_job_ids, bitscan_expt.fname)

# %% Cell 15: bit-position scan analysis
with h5py.File(bitscan_expt.fname, "r") as f:
    zb = np.array(f["avgi"]) + 1j * np.array(f["avgq"])
wfs_b = list(bitscan_expt.cfg.expt.waveforms)
kinds_b = np.array([w["kind"] for w in wfs_b])
zg_b, ze_b = zb[kinds_b == "zero"].mean(), zb[kinds_b == "pi"].mean()
pe_b = np.real((zb - zg_b) * np.conj(ze_b - zg_b)) / abs(ze_b - zg_b) ** 2
scan = {}  # (sign, k) -> (mean P_e, half difference, drive level in gain codes)
for w in BITSCAN_WAVEFORMS:
    if w["kind"] != "toggle":
        continue
    sel = [i for i, x in enumerate(wfs_b) if x["label"] == w["label"]]
    p = pe_b[sel]
    k = int(np.log2(abs(w["hi"]) if w["hi"] > 0 else abs(w["hi"])))
    sgn = "+" if w["hi"] > 0 else "-"
    theta = 2 * np.arcsin(np.sqrt(np.clip(p.mean(), 0, 1)))
    scan[(sgn, k)] = (p.mean(), abs(p[0] - p[-1]) / 2, theta / (2 * np.pi * NU_G * 3.5))
for key in sorted(scan, key=lambda x: (x[1], x[0])):
    pm, pd, lv = scan[key]
    print(f"{key[0]} k={key[1]:2d} ({key[1] + 1:2d} bits)  P_e = {pm:.3f} +- {pd:.3f}   level ~ {lv:5.1f} gain codes")

fig4, axs = plt.subplots(1, 2, figsize=(11, 4))
for sgn, c in (("+", "C0"), ("-", "C3")):
    ks = sorted(k for s, k in scan if s == sgn)
    axs[0].errorbar([k + 1 for k in ks], [scan[(sgn, k)][0] for k in ks],
                    yerr=[scan[(sgn, k)][1] for k in ks], fmt="o-", c=c,
                    label=f"{sgn}(2^k - 1) | {sgn}2^k" if sgn == "+" else "-2^k - 1 | -2^k")
    axs[1].plot([k + 1 for k in ks], [scan[(sgn, k)][2] for k in ks], "o-", c=c)
axs[0].set(xlabel="bits flipped at the step (k + 1)", ylabel="P_e after 3.5 us")
axs[1].set(xlabel="bits flipped at the step (k + 1)", ylabel="drive at f_ge (gain-code equivalent)")
axs[0].legend()
for ax in axs:
    ax.set_xticks(range(2, 15))
fig4.suptitle("1-LSB toggles across a carry of k + 1 bits, outsel='input', qubit DAC 22, tProc v1")
fig4.tight_layout()
plt.show()

# %% [markdown]
# ## Offset test: does a DC offset make small drives linear?
#
# Sines at f_ge in input mode, amplitude A = 4..256 output codes, centered at 14-bit code 0 or at
# +-1365 (~4096/3 = 0b010101010101: as far from large carries as possible at every scale).
# t_on shrinks for large A (A * t_on <= 112 code us) so the rotation stays below pi.
# Model-free readout: delivered Rabi frequency theta / (2 pi t_on) against A.

# %% Cell 16: offset amplitude scan (one job)
OFFSET_AMPS = [4, 8, 16, 32, 64, 128, 256]
OFFSET_CENTERS = {"0": 0, "+1365": 4 * 1365 + 2, "-1365": 4 * -1365 + 2}


def t_on_for(a):
    return min(3.5, 112 / a)


OFFSET_WAVEFORMS = [dict(label="g ref", kind="zero"), dict(label="e ref", kind="pi")]
for cname, c16 in OFFSET_CENTERS.items():
    if cname != "0":
        OFFSET_WAVEFORMS.append(dict(label=f"base {cname}", kind="baseline", base=int(np.floor(c16 / 4))))
    for a in OFFSET_AMPS:
        OFFSET_WAVEFORMS.append(dict(label=f"A{a} @{cname}", kind="sine", amp=a, center=c16,
                                     t_on_us=t_on_for(a), center_name=cname))
OFFSET_LIST = [OFFSET_WAVEFORMS[i] for i in rng.permutation(2 * len(OFFSET_WAVEFORMS)) % len(OFFSET_WAVEFORMS)]
print(len(OFFSET_WAVEFORMS), "waveforms,", len(OFFSET_LIST), "programs")

station.use_mock_instruments()
_ = toggle_runner.execute(waveforms=OFFSET_LIST, reps=10, relax_delay=2500)
station.use_real_instruments()
offset_expt = toggle_runner.execute(waveforms=OFFSET_LIST, priority=1, relax_delay=2500, postprocess=False)
offset_job_ids = list(toggle_runner.last_job_ids)
print(offset_job_ids, offset_expt.fname)

# %% Cell 17: offset scan analysis (Rabi frequency against commanded amplitude)
with h5py.File(offset_expt.fname, "r") as f:
    zo = np.array(f["avgi"]) + 1j * np.array(f["avgq"])
wfs_o = list(offset_expt.cfg.expt.waveforms)
kinds_o = np.array([w["kind"] for w in wfs_o])
zg_o, ze_o = zo[kinds_o == "zero"].mean(), zo[kinds_o == "pi"].mean()
pe_o = np.real((zo - zg_o) * np.conj(ze_o - zg_o)) / abs(ze_o - zg_o) ** 2


def rabi_khz(label, t_on):
    sel = [i for i, x in enumerate(wfs_o) if x["label"] == label]
    th = 2 * np.arcsin(np.sqrt(np.clip(pe_o[sel], 0, 1)))
    nu = th / (2 * np.pi * t_on) * 1e3
    return nu.mean(), abs(nu[0] - nu[-1]) / 2, pe_o[sel].mean()


res_o = {}
for cname in OFFSET_CENTERS:
    for a in OFFSET_AMPS:
        res_o[(cname, a)] = rabi_khz(f"A{a} @{cname}", t_on_for(a))
for cname in ("+1365", "-1365"):
    print(f"baseline {cname}: P_e = {pe_o[[i for i, x in enumerate(wfs_o) if x['label'] == f'base {cname}']].mean():.3f}")

# slope from the offset points at A >= 64 (floor small there), line through the origin
big = [(a, res_o[(c, a)][0]) for c in ("+1365", "-1365") for a in OFFSET_AMPS if a >= 64]
slope = sum(a * nu for a, nu in big) / sum(a * a for a, _ in big)
print(f"slope = {slope:.3f} kHz per output code")
for a in OFFSET_AMPS:
    row = "   ".join(f"{c:>6s}: {res_o[(c, a)][0]:6.1f} +- {res_o[(c, a)][1]:4.1f} kHz" for c in OFFSET_CENTERS)
    print(f"A = {a:3d} (linear {slope * a:6.1f} kHz)   {row}")

fig5, axs = plt.subplots(1, 2, figsize=(11, 4))
aa = np.array(OFFSET_AMPS)
for cname, col in zip(OFFSET_CENTERS, ("C3", "C0", "C2")):
    nu = np.array([res_o[(cname, a)][0] for a in OFFSET_AMPS])
    err = np.array([res_o[(cname, a)][1] for a in OFFSET_AMPS])
    axs[0].errorbar(aa, nu, yerr=err, fmt="o-", c=col, label=f"center {cname}")
    axs[1].plot(aa, nu / (slope * aa), "o-", c=col, label=f"center {cname}")
axs[0].plot(aa, slope * aa, "k--", label="linear (fit to offset, A >= 64)")
axs[0].set(xscale="log", yscale="log", xlabel="commanded sine amplitude A (output codes)",
           ylabel="delivered Rabi frequency (kHz)")
axs[1].axhline(1, c="k", lw=0.5)
axs[1].set(xscale="log", xlabel="commanded sine amplitude A (output codes)", ylabel="delivered / linear")
for ax in axs:
    ax.legend()
fig5.suptitle("Small sines at f_ge, input mode, with and without a DC offset (qubit DAC 22, tProc v1)")
fig5.tight_layout()
plt.show()

# %% [markdown]
# ## Module gaps
#
# - `load_scan`, the IQ projection and the sin^2 fit: generic; an amplitude-Rabi loader with a
#   fixed-phase fit belongs in `fitting/` (the existing AmplitudeRabiFitting uses a decaying sine).
# - `gauss_mean_fraction`: an envelope helper (`theory/` or a pulse utility).
