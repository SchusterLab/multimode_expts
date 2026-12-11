"""mmlab.sequential.jpa_flux_spec on the offline station: a row per current, live rows, data saved, flux back at the end."""
import numpy as np

from mmlab.sequential import jpa_flux_spec
from mmlab.station import LabdevStation


class _Ctx:
    def __init__(self):
        self.rows, self.saved, self.meta = {}, [], {}

    def live(self, name, kind="1d", **meta):
        ctx = self
        self.meta[name] = dict(meta, kind=kind)

        class S:
            def row(self, k, z, x=None):
                ctx.rows.setdefault(name, []).append((k, len(z)))
        return S()

    def save(self, name, data, result, cfg=None, title="", figure=None):
        self.saved.append((name, data, result))
        return "c0000"


def test_flux_map():
    st = LabdevStation.offline()
    ctx = _Ctx()
    out = jpa_flux_spec(ctx, 0, 1, 0.5, dict(start=749.0, step=0.5, expts=4, reps=2, relax_delay=5, qubit=0,
                                              pulse_e=False, pulse_f=False, frequency=750.0, pulse_cavity=False, avoid_yoko=True,
                                              cavity_pulse=[4984.37, 800, 2, 0]), station=st)
    assert out["n_currents"] == 3
    assert ctx.rows["JPA flux map: phase"] == [(0, 4), (1, 4), (2, 4)]
    assert ctx.meta["JPA flux map: amplitude"]["yvals"] == [0.0, 0.5, 1.0]
    name, data, result = ctx.saved[0]
    assert name == "JpaFluxSpec" and data["avgi"].shape == (3, 4) and result["n_planned"] == 3
    assert abs(st.yoko_jpa._current) < 1e-12
