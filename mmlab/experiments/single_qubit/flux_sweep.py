"""Flux sweep and the resonator power / current sweeps on tProc v2. v1: experiments/single_qubit/flux_sweep.py
(analyze and display inherited).

None of the three v1 Experiments runs as written: FluxSweepExperiment loops over an undefined `vpts` and sets an
undefined `qdac`; the power and current sweeps call ResonatorSpectroscopyProgram, which flux_sweep.py never imports
(the same two classes, intact, are in experiments/single_qubit/resonator_spectroscopy.py). Ported where the intent is
clear:

* FluxSweepProgram: the readout alone at expt.frequency (resonator gain, phase 0, readout length + 1 readout cycle),
  relax_delay. Ported as it is; nothing in v1 can run it.
* FluxSweepExperiment: STUB. v1 sets a QDevil QDAC voltage (`qdac.ch17.dc_constant_V(v)`) over an undefined list; the
  station has no QDAC (its flux sources are the current-mode Yokogawas), so acquire() raises NotImplementedError.
* ResonatorPowerSweepSpectroscopyExperiment: readout gain start_gain + step_gain * j (outer) x readout frequency
  start_f + step_f * k (inner), one v2 ResonatorSpectroscopyProgram (mmlab resonator_spectroscopy port) per point, as
  v1 intended; data avgi/avgq/amps/phases (gains, freqs), xpts, gainpts.
* ResonatorVoltSweepSpectroscopyExperiment: the coupler current (A, despite the "volt" names) start_volt +
  step_volt * j (outer) x frequency (inner). The current source is the station's `yoko_coupler` (labdev's GS200 driver:
  the setup's 1.95 mA limit and 0.2 mA/s ramp apply), never an instrument constructed here; the experiment also
  refuses any point with |I| > 1.95 mA before it writes anything. As v1: current mode, output on, each point set then
  0.5 s (expt.settle_s, default 0.5) before and after the frequency sweep, and the source is left at 0 A at the end
  (v1 set_current(0)); not reset on an error, as v1.

Kept from v1 although it looks wrong: the volt sweep writes the frequency to device.readout.frequency, but the program
plays expt.frequency, so the readout frequency does not sweep (and the run fails without expt.frequency).
expt.sweep_readout_frequency=True also sets expt.frequency (the evident intent); default False (v1).
Deviations: v1 set_current_limit(5 x the largest |I|) has no station equivalent (the limit is the setup's; the 1.95 mA
check above stands in for it); writes go through ramp_current (labdev's driver ramps every write at the setup's slew;
v1 set_current stepped). The constructor's dc_instr is not used: the source comes from the station (the `station`
argument or the active slab station).
"""
from __future__ import annotations

import time

import numpy as np
from tqdm import tqdm

from experiments.single_qubit import flux_sweep as _v1
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit.resonator_spectroscopy import ResonatorSpectroscopyProgram

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 synci(200)
COUPLER_LIMIT_A = 1.95e-3


def _at(v, q=0):
    return v[q] if isinstance(v, (list, tuple)) else v


def _reduce_to_qubit(cfg, q_ind):
    """v1 acquire(): the per-qubit lists of device.readout / device.qubit / hw.soc become the scalars of q_ind."""
    for subcfg in (cfg.device.readout, cfg.device.qubit, cfg.hw.soc):
        for key, value in subcfg.items():
            if isinstance(value, list):
                subcfg.update({key: value[q_ind]})
            elif isinstance(value, dict):
                for key2, value2 in value.items():
                    for key3, value3 in value2.items():
                        if isinstance(value3, list):
                            value2.update({key3: value3[q_ind]})


class FluxSweepProgram(MMProgramV2):
    def _initialize(self, cfg):
        e, soc, dev = cfg.expt, cfg.hw.soc, cfg.device
        self.res_ch, self.adc_ch, self.qubit_ch = _at(soc.dacs.readout.ch), _at(soc.adcs.readout.ch), _at(soc.dacs.qubit.ch)
        f, length = float(e.frequency), float(_at(dev.readout.readout_length))
        self.readout_lengths_adc = [self.us2cycles(length, ro_ch=self.adc_ch)]
        self.declare_gen(ch=self.res_ch, nqz=_at(soc.dacs.readout.nyquist))
        self.declare_gen(ch=self.qubit_ch, nqz=_at(soc.dacs.qubit.nyquist))
        self.declare_readout(ch=self.adc_ch, length=length + self.cycles2us(1, ro_ch=self.adc_ch))
        self.add_readoutconfig(ch=self.adc_ch, name="res_cfg", freq=f, gen_ch=self.res_ch)
        self.add_pulse(ch=self.res_ch, name="readout", ro_ch=self.adc_ch, style="const", freq=f, phase=0,
                       gain=self.g(_at(dev.readout.gain), self.res_ch), length=length)
        self.send_readoutconfig(ch=self.adc_ch, name="res_cfg", t=0)
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        ro = cfg.device.readout
        self.pulse(ch=self.res_ch, name="readout", t=0)
        self.trigger(ros=[self.adc_ch], t=HW.trig_offset_us(ro, 0))
        self.wait_auto()
        self.delay_auto(float(_at(ro.relax_delay)))


class FluxSweepExperiment(_v1.FluxSweepExperiment):
    def acquire(self, progress=False):
        raise NotImplementedError("FluxSweepExperiment sets a QDevil QDAC voltage (qdac.ch17.dc_constant_V) over an "
                                  "undefined list (v1 cannot run); the station has no QDAC. For a coupler current "
                                  "sweep use ResonatorVoltSweepSpectroscopyExperiment (station.yoko_coupler).")


def _spec_point(self, f):
    self.cfg.expt.frequency = f
    prog = ResonatorSpectroscopyProgram(soccfg=self.soccfg, cfg=self.cfg)
    self.prog = prog
    avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
    avgi, avgq = avgi[0][0], avgq[0][0]
    return avgi, avgq, np.abs(avgi + 1j * avgq), np.angle(avgi + 1j * avgq)


class ResonatorPowerSweepSpectroscopyExperiment(_v1.ResonatorPowerSweepSpectroscopyExperiment):
    def acquire(self, progress=False):
        e = self.cfg.expt
        xpts = e["start_f"] + e["step_f"] * np.arange(e["expts_f"])
        gainpts = e["start_gain"] + e["step_gain"] * np.arange(e["expts_gain"])
        _reduce_to_qubit(self.cfg, e.qubit)
        data = {"xpts": [], "gainpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        for gain in tqdm(gainpts, disable=not progress):
            self.cfg.device.readout.gain = gain
            for k in ("avgi", "avgq", "amps", "phases"):
                data[k].append([])
            for f in xpts:
                for k, v in zip(("avgi", "avgq", "amps", "phases"), _spec_point(self, f)):
                    data[k][-1].append(v)
        data["xpts"], data["gainpts"] = xpts, gainpts
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data


class ResonatorVoltSweepSpectroscopyExperiment(_v1.ResonatorVoltSweepSpectroscopyExperiment):
    def __init__(self, *args, station=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.station = station

    def _source(self):
        station = getattr(self, "station", None)
        if station is None:
            from slab.experiment import Experiment
            station = getattr(Experiment, "_active_station", None)
        if station is None:
            raise RuntimeError("no station: the coupler current source is the station's yoko_coupler")
        return station.yoko_coupler

    def acquire(self, progress=False):
        e = self.cfg.expt
        xpts = e["start_f"] + e["step_f"] * np.arange(e["expts_f"])
        voltpts = e["start_volt"] + e["step_volt"] * np.arange(e["expts_volt"])
        if np.any(np.abs(voltpts) > COUPLER_LIMIT_A):
            raise ValueError(f"coupler current up to {np.max(np.abs(voltpts)) * 1e3:g} mA: over the "
                             f"{COUPLER_LIMIT_A * 1e3:g} mA limit (start_volt / step_volt are amperes)")
        settle = float(e.get("settle_s", 0.5))
        sweep_freq = bool(e.get("sweep_readout_frequency", False))
        _reduce_to_qubit(self.cfg, e.qubit)
        src = self._source()
        for call, arg in (("set_mode", "CURR"), ("set_output", True)):
            if hasattr(src, call):           # experiments.mock_hardware.MockYokogawa has neither
                getattr(src, call)(arg)
        data = {"xpts": [], "voltpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        for volt in tqdm(voltpts, disable=not progress):
            src.ramp_current(float(volt))
            if hasattr(src, "get_current"):
                print(f"current set to {src.get_current() * 1e6} uA")
            time.sleep(settle)
            for k in ("avgi", "avgq", "amps", "phases"):
                data[k].append([])
            for f in xpts:
                self.cfg.device.readout.frequency = f
                if not sweep_freq:
                    f = e.frequency                  # v1: the program plays expt.frequency
                for k, v in zip(("avgi", "avgq", "amps", "phases"), _spec_point(self, f)):
                    data[k][-1].append(v)
            time.sleep(settle)
        src.ramp_current(0.0)
        data["xpts"], data["voltpts"] = xpts, voltpts
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data
