"""mm-infra must not start the v1 worker unless the board and C:/python/qick are both on v1.

No board, ssh or psmux is touched: the board query, the qick checkout and the start functions are
replaced with fakes.
"""

import pytest

from job_server import infra


@pytest.fixture
def board(monkeypatch):
    state = {"service": ("active", "FW=v1"), "qick": "v1", "started": []}
    monkeypatch.setattr(infra, "board_service_state", lambda: state["service"])
    monkeypatch.setattr(infra, "qick_fw", lambda: state["qick"])
    monkeypatch.setattr(infra, "require_main_checkout", lambda: None)
    monkeypatch.setattr(infra, "wait_up", lambda piece: None)
    monkeypatch.setattr(infra, "start_local", lambda piece: state["started"].append(piece))
    monkeypatch.setattr(infra, "start_board", lambda: state["started"].append("board"))
    up_now = {"nameserver": True, "board": True, "server": True, "worker": False}
    monkeypatch.setattr(infra, "CHECKS", {p: (lambda p=p: (up_now[p], "")) for p in infra.PIECES})
    state["up_now"] = up_now
    return state


@pytest.mark.parametrize("service, qick, blocked", [
    (("active", "FW=v1"), "v1", False),
    (("active", "FW=v2l"), "v1", True),     # labdev's firmware, PC still on v1 (2026-12-11)
    (("active", "FW=v2"), "v2", True),
    (("active", "FW=v1"), "v2", True),      # board back on v1 but the qick checkout is not
    (("ssh failed", ""), "v1", True),
])
def test_worker_blocked(board, service, qick, blocked):
    board["service"], board["qick"] = service, qick
    assert (infra.worker_blocked() is not None) == blocked


def test_up_skips_worker_off_v1_but_starts_the_rest(board):
    board["service"] = ("active", "FW=v2l")
    board["up_now"].update(nameserver=False, server=False)
    infra.up()
    assert board["started"] == ["nameserver", "server"]


def test_up_starts_worker_on_v1(board):
    infra.up()
    assert board["started"] == ["worker"]
