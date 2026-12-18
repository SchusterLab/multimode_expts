"""TEMPORARY: core Pulses and Readouts from the v1-shaped calibration (AttrDict cfg), until stream B's typed `Device`
lands (`dev.q.ge.pi()` etc.). Delete this module when the qubit experiments switch to `Device`.

The shape mirrors the agreed Device API, so the switch is a change of the object passed in:

    cal = V1Cal.from_cfg(cfg)          # cfg: mmlab.config.pinned() / config.from_values(...)
    cal.q.ge.pi()                      # Pulse on the qubit line, f_ge, pi_ge gain and sigma, 4 sigma long
    cal.q.ef.hpi(phase=90)
    cal.q.readout                      # Readout (frequency, gain, length, time of flight, phase, threshold)
    cal.q.relax                        # device.readout.relax_delay (us)
    cal.wiring                         # the v2 wiring (cfg.hw.soc, from the setup's mm_hw)

Unit conversions (the only ones outside the compiler, and only because the store holds v1 units today):
gains DAC -> fraction of full scale (mmlab.hw.gain: / 32766, exact at the register), the readout trigger offset v1
tProc cycles -> us (mmlab.hw.trig_offset_us; `trig_offset_us` wins when present).
"""
from __future__ import annotations

from dataclasses import dataclass

from mmlab import hw as HW
from mmlab.core.pulse import Envelope, Pulse
from mmlab.core.readout import Readout


@dataclass(frozen=True)
class Transition:
    """One qubit transition: its frequency and its pi and pi/2 pulses (Gaussian, 4 sigma long)."""
    name: str                   # "ge" | "ef"
    freq: float
    pi_gain: float
    pi_sigma: float
    hpi_gain: float
    hpi_sigma: float
    line: str = "qubit"

    def _pulse(self, kind: str, ov: dict) -> Pulse:
        """ov: overrides of any Pulse field, plus `sigma` (the Gaussian's sigma; the length follows as 4 sigma)."""
        reads = (f"q:qubit.f_{self.name}", f"q:qubit.{kind}_{self.name}.gain", f"q:qubit.{kind}_{self.name}.sigma")
        ov = dict(ov)
        sigma = float(ov.pop("sigma", getattr(self, f"{kind}_sigma")))
        p = Pulse(self.line, freq=self.freq, gain=getattr(self, f"{kind}_gain"), length=4 * sigma,
                  envelope=Envelope("gauss", sigma=sigma), name=f"{kind}_{self.name}", reads=reads)
        return p.with_(**ov) if ov else p

    def pi(self, **ov) -> Pulse:
        return self._pulse("pi", ov)

    def hpi(self, **ov) -> Pulse:
        return self._pulse("hpi", ov)


@dataclass(frozen=True)
class Qubit:
    ge: Transition
    ef: Transition
    readout: Readout
    relax: float                # us
    ig: float = 0.0             # device.readout.Ig / Ie: I of the g and e blobs (ADC units, readout frame)
    ie: float = 1.0


@dataclass(frozen=True)
class V1Cal:
    q: Qubit
    wiring: dict
    coupler_A: float | None = None   # hw.yoko_coupler.current: the bias point of this calibration

    @classmethod
    def from_cfg(cls, cfg, q: int = 0) -> V1Cal:
        dev = cfg.device
        p = dev.qubit.pulses

        def tr(name, f):
            pi, hpi = p[f"pi_{name}"], p[f"hpi_{name}"]
            for k, pp in ((f"pi_{name}", pi), (f"hpi_{name}", hpi)):
                if str(pp.type[q]).lower() != "gauss":
                    raise NotImplementedError(f"{k}.type = {pp.type[q]!r}: only Gaussian qubit pulses are built here")
            return Transition(name, float(f), HW.gain(pi.gain[q]), float(pi.sigma[q]), HW.gain(hpi.gain[q]),
                              float(hpi.sigma[q]))

        ro = dev.readout
        readout = Readout(freq=float(ro.frequency[q]), gain=HW.gain(ro.gain[q]), length=float(ro.readout_length[q]),
                          trig_offset=HW.trig_offset_us(ro, q), phase=float(ro.phase[q]),
                          threshold=float(ro.threshold[q]),
                          reads=("q:readout.freq", "q:readout.gain", "q:readout.length", "q:readout.trig_offset",
                                 "q:readout.phase", "q:readout.threshold"))
        wiring = {"dacs": dict(cfg.hw.soc.dacs), "adcs": dict(cfg.hw.soc.adcs)}
        iq = {k: float(ro[k][q]) for k in ("Ig", "Ie") if k in ro}
        coupler = (cfg.get("hw") or {}).get("yoko_coupler", {}).get("current")
        return cls(Qubit(tr("ge", dev.qubit.f_ge[q]), tr("ef", dev.qubit.f_ef[q]), readout, float(ro.relax_delay[q]),
                         ig=iq.get("Ig", 0.0), ie=iq.get("Ie", 1.0)), wiring,
                   None if coupler is None else float(coupler))

    @classmethod
    def from_ctx(cls, ctx) -> V1Cal:
        """From a labdev job's values (`mm.*`) and the setup's wiring (`mm_hw`)."""
        import tempfile
        from pathlib import Path

        from mmlab import config
        dev = ctx.device()
        cfg = config.from_values(dev, dev.get("mm_hw"), Path(tempfile.mkdtemp(prefix="mmlab-v1cal-")))
        return cls.from_cfg(cfg)
