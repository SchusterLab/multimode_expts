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
}
REASONS = {"cy5qj.4": "too short for the scan", "cv4th": "low signal-to-noise",   # on the unrounded arrays: "glitch"
           "c7xwr.2": "not on the visible feature"}


def _estimate(code):
    r = RUNS[code]
    return estimate(r["experiment"], {k: np.asarray(v) for k, v in r["arrays"].items()}, r["expt"])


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
