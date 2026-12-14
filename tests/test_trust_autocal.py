"""Real-run pins from the autocal cross-check (docs/log/2026-12-13_trust-rules.md, section 2026-12-14): the trust-rule
estimators on stored autocal runs (tests/data/trust_rules/autocal_runs.json, tools/trust_fixture.py autocal, from
labdev read only), through tools/trust_replay.estimate. Each pin keeps autocal's own verdict (runs.ok) next to the
estimator's, so a change on either side of a disagreement shows here. The note says why each pair differs.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from tools.trust_replay import estimate

FIXTURE = Path(__file__).parent / "data" / "trust_rules" / "autocal_runs.json"
RUNS = {r["code"]: r for r in json.loads(FIXTURE.read_text())["runs"]}

# run code: (autocal ok, estimator ok, key, value)
PINS = {
    "cy5qj.4": (True, False, "T1", 22.4114),     # qubit.t1_ef: not an exponential (fast drop, then a drift up);
                                                 # autocal's 4-parameter fit gave 120 us, other days 174-196 us
    "c6azd.2": (True, True, "freq", 0.194543),   # ladder.g0-e0.ramsey: 0.72 periods, turning point in the scan
    "c4cxy": (True, True, "f0", 1236.13),        # storage.M1-S6.spec: line narrower than the step, 3 points deep:
                                                 # ok with width not resolved (round 3, guan)
    "cmfj3": (True, True, "f0", 1236.13),        # storage.M1-S6.spec: the same line, next day
    "cv4th": (True, False, "f0", None),          # storage.M1-S6.spec: no line in the fine scan; autocal: width 1e-4
    "c7xwr": (False, True, "f0", 879.876),       # storage.M1-S4.spec: several lines narrower than a step
    "c7xwr.2": (True, False, "f0", 880.301),     # storage.M1-S4.spec: the same, 3x reps; deepest smoothed at 881.17
    "cty3y.2": (True, True, "f0", 524.325),      # storage.M1-S2.spec: a glitch point took the old single start
    "cgr6j": (True, True, "f0", 523.266),        # storage.M1-S2.spec: the same
    "ch9vv.2": (False, True, "f0", 1448.82),     # storage.M1-S7.spec: autocal refused the 21.9 MHz jump only
    "c9ced": (True, True, "f0", 879.03),         # storage.M1-S4.spec: a line two points wide
    "c4894": (False, True, "f0", 878.669),       # storage.M1-S4.spec: autocal's fit missed the line (snr 4.7)
    "c6azd.13": (True, True, "pi_length", 0.492213),   # ladder.f0-g1.lenrabi: autocal's pi 0.4922
    "c3tf8.8": (True, True, "pi_length", 0.373089),    # ladder.f1-g2.lenrabi_final: autocal's pi 0.3731
    # 0.40 mA runs judged by eye in the device session (12-14). Eye good:
    "c4894.2": (True, True, "f0", 878.66),             # storage.M1-S4.spec retry (autocal snr 13.6)
    "c4894.4": (True, True, "pi_length", 1.68715),     # storage.M1-S4.len_rabi at that line
    "ckt6s": (True, True, "pi_length", 1.63613),       # storage_rabi S2, full swap, eye pi 1.636
    "ccc63": (True, True, "pi_length", 1.11148),       # storage_rabi S3, eye pi 1.111
    "c554t": (True, True, "pi_length", 2.26956),       # storage_rabi S5 at 1055.097, slow full swap, eye pi 2.270
    "cf5hb": (True, True, "f0", 1055.09),              # storage.M1-S5.spec: the line c554t then swapped on; the
                                                       # bad cf5hb run (R^2 0.14) is the EA scan cf5hb.4, no rule here
    # Eye bad:
    "cc75h": (True, False, "pi_length", 0.123193),     # storage_rabi S6: aliased fast oscillation, refused (3.9 pts)
    "cr9wd": (True, False, "pi_length", 1.08564),      # storage_rabi S1: clean but half depth (a detuned swap):
    "c8bht": (True, False, "pi_length", 1.16697),      # storage_rabi S4: depth 0.48 / 0.45 of the readout g-e span
    "cbj9d": (True, False, "pi_length", 1.11141),      # storage_rabi S1 (earlier, not judged by eye): depth 0.35
}
REASONS = {"cc75h": "too fast for the scan step", "cr9wd": "swap too shallow", "c8bht": "swap too shallow",
           "cbj9d": "swap too shallow", "cy5qj.4": "too short for the scan", "cv4th": "low signal-to-noise",   # on the unrounded arrays: "glitch"
           "c7xwr.2": "not on the visible feature"}


def _estimate(code):
    r = RUNS[code]
    return estimate(r["experiment"], {k: np.asarray(v) for k, v in r["arrays"].items()}, r["expt"], r.get("levels"))


def test_fixture_holds_every_pinned_run():
    assert set(RUNS) == set(PINS)


@pytest.mark.parametrize("code", sorted(PINS))
def test_autocal_run_verdict(code):
    autocal_ok, ok, key, value = PINS[code]
    assert RUNS[code]["autocal_ok"] is autocal_ok
    e = _estimate(code)
    assert bool(e["ok"]) is ok, e["reason"]
    if value is not None:
        assert e[key] == pytest.approx(value, rel=1e-3)
    if code in REASONS:
        assert REASONS[code] in e["reason"]
    if code in ("c4cxy", "cmfj3"):
        assert e["width_resolved"] is False and e["width"] == pytest.approx(0.5 * e["step"])
        assert "width not resolved" in e["note"]
