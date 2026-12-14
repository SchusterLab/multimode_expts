"""Real-run pins of the trust rules: the verdict and the key value of each estimator on the stored bf5 runs in
tests/data/trust_rules/runs.json (tools/trust_fixture.py, from labdev read only), through the same call as the
replay (tools/trust_replay.estimate, which is what each Experiment's analyze() calls). The verdicts were checked by
eye on the figures in docs/log/2026-12-13_trust-rules/ (docs/log/2026-12-13_trust-rules.md says why each not-ok run
is not ok).
"""
import json
from pathlib import Path

import numpy as np
import pytest

from tools.trust_replay import estimate

FIXTURE = Path(__file__).parent / "data" / "trust_rules" / "runs.json"
RUNS = {r["code"]: r for r in json.loads(FIXTURE.read_text())["runs"]}

# run code: (ok, key, value)
PINS = {
    "c9nqv": (True, "fidelity", 0.861333),  # Histogram
    "cx2tv": (False, "f0", 750.066),  # ResonatorSpectroscopy: only the dip is in the scan, the peak beyond its end
    "c4ye3": (True, "f0", 3563.02),  # PulseProbeSpectroscopy
    "c8pvf": (True, "pi_gain", 6871.21),  # AmplitudeRabi
    "c5g5v": (False, "T1", 214.944),  # T1: T1 error 106 us > 25% of T1
    "c9nxs": (True, "freq", 0.103796),  # Ramsey
    "cexy2": (True, "f0", 750.358),  # ResonatorSpectroscopy
    "c657v": (True, "f0", 750.279),  # ResonatorSpectroscopy
    "cqfg6": (True, "f0", 750.255),  # ResonatorSpectroscopy
    "cnn9p": (False, "f0", 750.558),  # ResonatorSpectroscopy: width 0.0953 outside [0.5 step, 0.5 x scan] = [0.1, 5.8]
    "c8ea8": (True, "freq", 0.415692),  # Ramsey
    "ch7b2": (True, "pi_gain", 6852.08),  # AmplitudeRabi
    "cbk6d": (True, "pi_gain", 2854.87),  # AmplitudeRabi
    "cw4cb": (True, "fidelity", 0.957),  # Histogram
    "crra8": (True, "freq", 0.815175),  # Ramsey
    "cyww8": (True, "freq", 0.500195),  # Ramsey
    "cx6tw": (True, "T1", 742.104),  # CavityModeT1
    "ckj74": (False, "freq", 0.0198876),  # CavityModeRamsey: fringe frequency 0.01989 MHz outside 0.25-1.75 x ramsey_freq 0.01 MHz
    "c2bdf": (True, "freq", 0.0204647),  # CavityModeRamsey
    "ckq8p": (True, "T1", 1007.4),  # CavityModeT1
    "cqt7e": (True, "freq", 0.0150066),  # CavityModeRamsey
    "c5myv": (True, "T1", 1232.91),  # CavityModeT1
    "cnh5j": (False, "freq", 0.046125),  # CavityModeRamsey: fringe frequency 0.04612 MHz outside 0.25-1.75 x ramsey_freq 0.02 MHz
    "c29ec": (True, "T1", 391.998),  # CavityModeT1
    "c6ab3": (True, "freq", 0.0317206),  # CavityModeRamsey
    "cw7w7": (True, "freq", 1.1018),  # CavityDisplacementRamsey
    "crb4d": (True, "freq", 0.999805),  # CavityDisplacementRamsey
    "crac7": (True, "freq", 1.00276),  # CavityDisplacementRamsey
    "cytx8": (True, "freq", 1.00208),  # CavityDisplacementRamsey
    "c54g6": (True, "freq", 1.01159),  # CavityDisplacementRamsey
    "c62yj": (True, "freq", 1.02715),  # CavityDisplacementRamsey
    "c87nz": (True, "freq", 1.05029),  # CavityDisplacementRamsey
    "c8rt6": (True, "freq", 0.750149),  # CavityDisplacementRamsey
    "cvq4v": (True, "freq", 1.1031),  # CavityDisplacementRamsey
    "cc9dh": (True, "freq", 1.00312),  # CavityDisplacementRamsey
    "c93zn": (True, "freq", 1.00109),  # CavityDisplacementRamsey
    "c5aat": (True, "freq", 1.00168),  # CavityDisplacementRamsey
    "crgg9": (True, "freq", 1.00383),  # CavityDisplacementRamsey
    "c35gp": (True, "freq", 1.0048),  # CavityDisplacementRamsey
    "c42e8": (True, "freq", 1.00626),  # CavityDisplacementRamsey
    "ccy4h": (True, "f0", 750.398),  # ResonatorSpectroscopy
    "c4ryg": (True, "freq", 1.12499),  # CavityDisplacementRamsey
    "c6z2d": (True, "freq", 1.02368),  # CavityDisplacementRamsey
    "c8dt2": (True, "freq", 1.02168),  # CavityDisplacementRamsey
    "c2g2g": (True, "freq", 1.02426),  # CavityDisplacementRamsey
    "c25kw": (True, "freq", 1.02728),  # CavityDisplacementRamsey
    "cnz5d": (True, "freq", 1.02683),  # CavityDisplacementRamsey
    "c4eb2": (True, "freq", 1.02873),  # CavityDisplacementRamsey
    "c3n6x": (False, "beta_max", -0.727395),  # MeasDephasing: gains 0..800, coherence gone at the first gain
    "cg8vc": (True, "beta_per_gain2", 0.00113829),  # MeasDephasing: gains 0..48, decay resolved
    "cmck9": (False, "snr_per_gain", 0.00421647),  # ReadoutSNR: SNR 2.7 -> 5.4 over gains 200 -> 1720
    "cy65r": (False, "snr_per_gain", 0.0124724),  # ReadoutSNR: SNR / gain 0.0155 to gain 200, 0.011 at 400
    "c63xy": (False, "shift_max", -0.0810545),  # ACStarkShiftPulseProbe: rows at snr 4.8-4.9 < 5
    "cgc8r": (False, "shift_max", -0.0779501),  # ACStarkShiftPulseProbe: all rows at snr 3.9-4.7 < 5 (0.0759 from the
    # unrounded arrays: the fit is flat to 0.1 sigma; this pin is on the fixture)
}


def arrays(run):
    a = dict(run["arrays"])
    shape = a.pop("_shape", {})
    return {k: np.asarray(v).reshape(shape.get(k, (-1,))) for k, v in a.items()}


def test_every_fixture_run_is_pinned():
    assert set(PINS) == set(RUNS)


@pytest.mark.parametrize("code", sorted(PINS))
def test_real_run_verdict(code):
    run = RUNS[code]
    ok, key, value = PINS[code]
    r = estimate(run["experiment"], arrays(run), run["expt"])
    assert r["ok"] is ok, r["reason"]
    assert r[key] == pytest.approx(value, rel=1e-3)


def test_reasons_of_the_not_ok_runs():
    """Each not-ok run fails for the reason a physicist sees in its figure."""
    why = {code: estimate(RUNS[code]["experiment"], arrays(RUNS[code]), RUNS[code]["expt"])["reason"]
           for code, (ok, _, _) in PINS.items() if not ok}
    assert "T1 error" in why["c5g5v"]                       # noisy qubit T1, the scan hardly reaches T1
    assert "width" in why["cnn9p"]                          # one glitch point, the fit takes it for the line
    assert "outside" in why["ckj74"] and "outside" in why["cnh5j"]     # fringe 2 x ramsey_freq: sign ambiguous
    assert "part of the line is outside the scan" in why["cx2tv"]       # hanger dip in the scan, its peak beyond
    assert "decay not resolved" in why["c3n6x"]                         # gain step 67 > the whole decay
    assert "not proportional" in why["cmck9"] and "not proportional" in why["cy65r"]   # readout compresses
    assert "low signal-to-noise" in why["c63xy"] and "low signal-to-noise" in why["cgc8r"]
