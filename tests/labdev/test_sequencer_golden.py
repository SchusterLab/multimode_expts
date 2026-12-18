"""The compiled pulse lists of the qubit timelines equal tests/data/sequencer_golden.json (a "no change" pin; regenerate
with tests/labdev/sequencer_golden.py and review the diff)."""
import json

import pytest

from tests.labdev import sequencer_golden as G

GOLDEN = json.loads(G.GOLDEN.read_text())


@pytest.fixture(scope="module")
def built():
    return G.build()


def test_same_cases(built):
    assert sorted(built) == sorted(GOLDEN)


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_golden(built, name):
    assert built[name] == GOLDEN[name], f"{name}: the compiled program changed (regenerate and review the diff)"
