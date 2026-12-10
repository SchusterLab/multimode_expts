"""MultimodeStation.refresh_soc_proxy: follow a board daemon restart (new Pyro URI).

No hardware: the nameserver, the proxies and QickConfig are fakes.
"""
import Pyro4
import pytest

import experiments.station as station_mod
from experiments.station import MultimodeStation


class FakeProxy:
    def __init__(self, uri):
        self._pyroUri = uri
        self.released = False

    def _pyroRelease(self):
        self.released = True

    def get_cfg(self):
        return {"uri": str(self._pyroUri)}


class FakeNS:
    def __init__(self, names):
        self.names = names

    def lookup(self, name):
        if name not in self.names:
            raise Pyro4.errors.NamingError(f"unknown name: {name}")
        return self.names[name]


class FakeIM(dict):
    ns_address = "192.168.137.26"
    ns_port = None


@pytest.fixture
def setup(monkeypatch):
    ns = FakeNS({"Qick101": "PYRO:obj_a@192.168.137.101:1000"})
    monkeypatch.setattr(station_mod.Pyro4, "locateNS", lambda host, port: ns)
    monkeypatch.setattr(station_mod.Pyro4, "Proxy", FakeProxy)
    monkeypatch.setattr(station_mod, "QickConfig", lambda cfg: ("soccfg", cfg["uri"]))
    st = MultimodeStation.__new__(MultimodeStation)
    st._is_mock = False
    st.hardware_cfg = {"aliases": {"soc": "Qick101"}}
    st.im = FakeIM(Qick101=FakeProxy("PYRO:obj_a@192.168.137.101:1000"))
    st.soccfg = ("soccfg", "PYRO:obj_a@192.168.137.101:1000")
    return st, ns


def test_same_uri_keeps_proxy(setup):
    st, _ = setup
    proxy = st.im["Qick101"]
    assert st.refresh_soc_proxy() is False
    assert st.im["Qick101"] is proxy and not proxy.released


def test_new_uri_replaces_proxy_and_soccfg(setup):
    st, ns = setup
    old = st.im["Qick101"]
    ns.names["Qick101"] = "PYRO:obj_b@192.168.137.101:2000"
    assert st.refresh_soc_proxy() is True
    assert old.released
    assert str(st.im["Qick101"]._pyroUri) == "PYRO:obj_b@192.168.137.101:2000"
    assert st.soccfg == ("soccfg", "PYRO:obj_b@192.168.137.101:2000")


def test_missing_name_raises_clear_error(setup):
    st, ns = setup
    del ns.names["Qick101"]
    with pytest.raises(RuntimeError, match="board daemon is not running"):
        st.refresh_soc_proxy()


def test_mock_station_is_noop(setup):
    st, ns = setup
    st._is_mock = True
    ns.names.clear()
    assert st.refresh_soc_proxy() is False
