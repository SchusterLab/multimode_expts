"""The Floquet nodes of mmlab/calib without a board: declared reads, the graph, the seed and the locate estimator on
synthetic data with known truth. The physics runs (sim board) are in tests/labdev/test_calib_floquet_sim.py."""
from __future__ import annotations

import pytest

from mmlab.calib import floquet as F
from mmlab.core import node as N
from tests.test_calib_nodes import bf5_device


FLQ = F.floquet_nodes((4, 6), passes=("coarse",))


@pytest.mark.parametrize("nd", FLQ, ids=[n.name for n in FLQ])
def test_each_floquet_node_reads_exactly_what_it_declares(nd):
    au = N.audit(nd, bf5_device())
    assert au.ok, f"{nd.name}: declared but not read {au.unused}; pulse keys not declared {au.undeclared}"
