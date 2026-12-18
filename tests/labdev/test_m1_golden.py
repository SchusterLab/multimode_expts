"""The compiled pulse lists of the M1 timelines equal tests/data/m1_golden.json (a "no change" pin; regenerate with
tests/labdev/m1_golden.py and review the diff)."""
import json

import pytest

from tests.labdev import m1_golden as G

GOLDEN = json.loads(G.GOLDEN.read_text())


@pytest.fixture(scope="module")
def built():
    return G.build()


def test_same_cases(built):
    assert sorted(built) == sorted(GOLDEN)


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_golden(built, name):
    assert built[name] == GOLDEN[name], f"{name}: the compiled program changed (regenerate and review the diff)"
