"""mmlab.jobs.board_info and soccfg_diff against the v2 snapshot."""
import copy

from mmlab import hw as HW
from mmlab.jobs import board_info, soccfg_diff


class _Box:
    def __init__(self, cfg):
        from qick import QickConfig
        self.cfg = QickConfig(cfg)

    def board(self):
        return self

    def connect(self):
        return None, self.cfg


class _Ctx:
    def __init__(self, cfg):
        self.box, self.saved = _Box(cfg), None
        self.instruments = self

    def role(self, name):
        return [self.box] if name == "qick_box" else []

    def save(self, name, arrays, result, **kw):
        self.saved = (name, arrays, result, kw)


def test_snapshot_matches_itself():
    snap = HW.load_soccfg(HW.V2_SNAPSHOT)
    assert soccfg_diff(snap, copy.deepcopy(snap)) == []
    ctx = _Ctx(snap)
    r = board_info(ctx)
    assert r["ok"] and r["tproc"] == "qick_processor" and r["differences"] == []
    assert ctx.saved[0] == "BoardInfo" and ctx.saved[3]["cfg"]["soccfg"]["tprocs"][0]["revision"] == 27


def test_differences_are_named():
    snap = HW.load_soccfg(HW.V2_SNAPSHOT)
    live = copy.deepcopy(snap)
    live["tprocs"][0]["revision"] = 28
    live["gens"][5]["dac"] = "00"
    d = soccfg_diff(live, snap)
    assert "tproc.revision: board 28, snapshot 27" in d
    assert any(x.startswith("gens[5].dac") for x in d)
