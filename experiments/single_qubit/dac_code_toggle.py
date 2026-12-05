"""DAC code-toggle test of the small-level drive floor on the qubit line.

Question: the qubit DAC delivers a drive of about 70-100 gain codes for any non-zero
commanded sample (2026-12-04, tProc v1 and v2). Is this a glitch at the zero crossing of
the DAC code (the transition 0 <-> -1 flips all bits), or does it follow the sign, or is it
made in the generator's DDS path?

Method: the generator plays the envelope memory directly (``outsel='input'``: no DDS, no
envelope x DDS product), so the envelope samples are the DAC codes. Each waveform holds a
pattern for ``t_on_us`` at the qubit frequency; the qubit starts in g and is read out after
it. P_e then measures the drive at f_ge that the DAC actually delivers.

Waveform kinds (``cfg.expt.waveforms``, a list of dicts; ``label`` names each one):

- ``zero``: all samples 0 (g reference).
- ``pi``: the calibrated pi_ge gauss in the normal product mode (e reference).
- ``toggle``: 14-bit DAC code ``hi`` when cos(2 pi f t) >= 0, else ``lo``. A 1-LSB toggle
  commands only a few codes of drive at f; what changes between toggles is which bits flip.
- ``sine``: ``center + amp cos(2 pi f t)`` in 16-bit output units.
- ``baseline``: the code ``base`` held for ``t_on_us``, no tone (checks the offset ramps).

Codes: the generator output in input mode is floor(env * gain / 2^15) (signal_gen.v, the
``round`` stage) and the RF-DAC uses the top 14 of the 16 bits. With gain 32767 the envelope
value 4k + 1 gives the 14-bit code k exactly over the whole 14-bit range, whether the DAC
truncates or rounds the two dropped bits. (Gain 32766 is exact only for |k| < 4096.) Codes away from 0 are reached with linear code ramps of ``ramp_us`` before
and after the pattern, so that the step from 0 is not one large jump.
"""

import numpy as np
from slab import AttrDict, Experiment

from experiments.MM_base import MMAveragerProgram

GAIN_INPUT = 32767  # gain register for outsel='input' (see module docstring)


def code14_to_env(k):
    """14-bit DAC code(s) -> envelope value(s) that give exactly that code (gain 32767)."""
    return 4 * np.asarray(k, dtype=np.int64) + 1


def build_envelope(spec, fs_mhz, f_mhz, samps_per_clk=16):
    """Envelope (int64 array, 16-bit output units) for one waveform spec.

    The length is a multiple of ``samps_per_clk``. Time is counted from the first sample.
    """
    kind = spec["kind"]
    t_on = float(spec.get("t_on_us", 3.5))
    ramp_us = float(spec.get("ramp_us", 0.25))
    n_on = int(round(t_on * fs_mhz))
    n_ramp = int(round(ramp_us * fs_mhz))

    if kind == "toggle":
        lo, hi = int(spec["lo"]), int(spec["hi"])
        start = lo
    elif kind == "baseline":
        start = int(spec["base"])
    elif kind == "sine":
        start = int(np.floor(float(spec.get("center", 0)) / 4))
    elif kind == "zero":
        start = 0
    else:
        raise ValueError(f"no envelope for waveform kind {kind!r}")

    # No ramp for codes next to 0: the ramp would be the pattern itself.
    use_ramp = abs(start) > 2
    n_pre = n_ramp if use_ramp else 0
    n_tot = n_pre + n_on + n_pre
    n_tot += (-n_tot) % samps_per_clk
    env = np.zeros(n_tot, dtype=np.int64)

    i_on = np.arange(n_pre, n_pre + n_on)
    phase = 2 * np.pi * f_mhz * i_on / fs_mhz
    if kind == "toggle":
        env[i_on] = np.where(np.cos(phase) >= 0, code14_to_env(hi), code14_to_env(lo))
    elif kind == "baseline":
        env[i_on] = code14_to_env(start)
    elif kind == "sine":
        env[i_on] = np.round(float(spec.get("center", 0)) + float(spec["amp"]) * np.cos(phase))

    if use_ramp:
        up = np.round(np.linspace(0, start, n_pre + 2)[1:-1]).astype(np.int64)
        env[:n_pre] = code14_to_env(up)
        env[n_pre + n_on:n_pre + n_on + n_pre] = code14_to_env(up[::-1])
    return env


class DacCodeToggleProgram(MMAveragerProgram):
    """One waveform (``cfg.expt.wf``), then readout."""

    def __init__(self, soccfg, cfg):
        self.cfg = AttrDict(cfg)
        self.cfg.update(self.cfg.expt)
        self.cfg.reps = cfg.expt.reps
        super().__init__(soccfg, self.cfg)

    def initialize(self):
        # Not MM_base_initialize: that loads eight other envelopes, and this waveform needs
        # most of the 32768-sample envelope memory of the qubit generator.
        self.parse_config()
        cfg = self.cfg
        q = self.qubits[0]
        qch = self.qubit_chs[q]
        self.declare_gen(ch=self.res_chs[q], nqz=cfg.hw.soc.dacs.readout.nyquist[q])
        self.declare_readout(ch=self.adc_chs[q], length=self.readout_lengths_adc[q],
                             freq=cfg.device.readout.frequency[q], gen_ch=self.res_chs[q])
        self.declare_gen(ch=qch, nqz=cfg.hw.soc.dacs.qubit.nyquist[q])
        self.set_pulse_registers(ch=self.res_chs[q], style="const", freq=self.f_res_reg[q],
                                 phase=self.deg2reg(cfg.device.readout.phase[q]),
                                 gain=cfg.device.readout.gain[q],
                                 length=self.readout_lengths_dac[q])

        wf = cfg.expt.wf
        if wf["kind"] == "pi":
            self.add_gauss(ch=qch, name="pi_ge", sigma=self.pi_ge_sigma, length=self.pi_ge_sigma * 4)
        elif wf["kind"] != "zero":
            gen = self.soccfg["gens"][qch]
            env = build_envelope(wf, fs_mhz=gen["fs"], f_mhz=cfg.device.qubit.f_ge[q],
                                 samps_per_clk=gen["samps_per_clk"])
            self.add_pulse(ch=qch, name="wf", idata=env, qdata=np.zeros_like(env))
        self.sync_all(200)

    def body(self):
        q = self.qubits[0]
        qch = self.qubit_chs[q]
        kind = self.cfg.expt.wf["kind"]
        self.sync_all()
        if kind == "pi":
            self.setup_and_pulse(ch=qch, style="arb", freq=self.f_ge_reg[q], phase=0,
                                 gain=self.cfg.device.qubit.pulses.pi_ge.gain[q], waveform="pi_ge")
        elif kind != "zero":
            self.setup_and_pulse(ch=qch, style="arb", freq=0, phase=0, gain=GAIN_INPUT,
                                 waveform="wf", outsel="input")
        self.measure_wrapper()


class DacCodeToggleExperiment(Experiment):
    """Run each waveform of ``cfg.expt.waveforms`` as its own program.

    expt = dict(
        waveforms: list of waveform specs (see the module docstring); each needs ``label``
        reps: shots per waveform
        qubits: [0]
    )
    data: ``avgi``, ``avgq`` in the order of ``waveforms``; after analyze(), ``p_e`` and
    ``theta`` (rotation, rad) from the ``zero`` and ``pi`` references.
    """

    def __init__(self, soccfg=None, path="", prefix="DacCodeToggle", config_file=None, progress=None):
        super().__init__(soccfg=soccfg, path=path, prefix=prefix, config_file=config_file, progress=progress)

    def acquire(self, progress=False, debug=False):
        n_q = len(self.cfg.device.qubit.f_ge)
        for subcfg in (self.cfg.device.readout, self.cfg.device.qubit, self.cfg.hw.soc):
            for key, value in subcfg.items():
                if isinstance(value, dict):
                    for value2 in value.values():
                        for key3, value3 in value2.items():
                            if not isinstance(value3, list):
                                value2.update({key3: [value3] * n_q})
                elif not isinstance(value, list):
                    subcfg.update({key: [value] * n_q})

        avgi, avgq = [], []
        for wf in self.cfg.expt.waveforms:
            self.cfg.expt.wf = wf
            prog = DacCodeToggleProgram(soccfg=self.soccfg, cfg=self.cfg)
            i, q = prog.acquire(self.im[self.cfg.aliases.soc], threshold=None,
                                load_pulses=True, progress=False)
            avgi.append(i[0][-1])
            avgq.append(q[0][-1])
        self.cfg.expt.pop("wf", None)
        self.data = dict(avgi=np.array(avgi, dtype=float), avgq=np.array(avgq, dtype=float))
        return self.data

    def analyze(self, data=None, **kwargs):
        data = self.data if data is None else data
        kinds = np.array([wf["kind"] for wf in self.cfg.expt.waveforms])
        z = np.asarray(data["avgi"]) + 1j * np.asarray(data["avgq"])
        if not (np.any(kinds == "zero") and np.any(kinds == "pi")):
            return data
        zg, ze = z[kinds == "zero"].mean(), z[kinds == "pi"].mean()
        p_e = np.real((z - zg) * np.conj(ze - zg)) / abs(ze - zg) ** 2
        data["p_e"] = p_e
        data["theta"] = 2 * np.arcsin(np.sqrt(np.clip(p_e, 0, 1)))
        return data

    def display(self, data=None, **kwargs):
        import matplotlib.pyplot as plt

        data = self.data if data is None else data
        if "p_e" not in data:
            self.analyze(data)
        labels = [wf["label"] for wf in self.cfg.expt.waveforms]
        order = list(dict.fromkeys(labels))
        p = np.asarray(data.get("p_e", np.full(len(labels), np.nan)))
        fig, ax = plt.subplots(figsize=(10, 4))
        for x, lab in enumerate(order):
            vals = p[[i for i, l in enumerate(labels) if l == lab]]
            ax.plot([x] * len(vals), vals, "o", c="C0")
        ax.set_xticks(range(len(order)), order, rotation=45, ha="right")
        ax.set(ylabel="P_e", title="DAC code toggles (outsel='input'), qubit DAC")
        ax.axhline(0, c="k", lw=0.5)
        fig.tight_layout()
        return fig
