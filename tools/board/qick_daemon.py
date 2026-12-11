#!/usr/bin/env python3
"""QICK Pyro daemon for the BF5 RFSoC board (proxy name Qick101).

Runs on the board, started by qick-daemon.service (see README.md in this folder), in place of
the launch cell of the board notebook QickInstrumentServer_SLAC_Bf5.ipynb. It runs with the
PYNQ venv Python (3.8), so keep it compatible with Python 3.8 and with the standard library,
qick and Pyro4 only.

    run.sh --fw v1          (run.sh sets the PYNQ environment, then runs this file)

1. Selects the qick library for the firmware: v1 = the installed library, v2 = the checkout
   in /home/xilinx/qick-v2, v2l = the same v2 image with the lab's qick 0.2.450 in
   /home/xilinx/qick-450 (labdev). One process imports one qick, so a firmware change is a service
   restart.
2. Starts a watcher thread, then calls qick.pyro.start_server, which loads the bitstream,
   registers Qick101 on the nameserver on pippin and serves until the process stops.
3. The watcher registers Qick101 again when the name is gone from the nameserver (the
   nameserver on pippin was restarted). It does not overwrite a different registration of the
   same name (for example a daemon started from the notebook); it prints a warning instead.

If the nameserver is not up, start_server fails before the bitstream loads and the process
exits; systemd starts it again after RestartSec.
"""
import argparse
import sys
import threading
import time

FWDIR = "/home/xilinx/jupyter_notebooks/firmware"
FIRMWARE = {
    "v1": dict(lib=None, version="0.2.291", bit=FWDIR + "/qick_216_double_mem_goodDDs.bit"),
    "v2": dict(lib="/home/xilinx/qick-v2/qick_lib", version="0.2.418", bit=FWDIR + "/qick_216_rfbv2.bit"),
    # labdev (mmlab, branch labdev): the same v2 image with the lab's patched qick slab-0.2.450.1, a checkout beside
    # qick-v2 (`git clone --branch slab-0.2.450.1 https://github.com/SchusterLab/qick /home/xilinx/qick-450`), so v1 and
    # v2 stay as they are. Taken with `sudo /opt/qick-daemon/set_fw.sh v2l`, given back with `set_fw.sh v1`.
    # keep_avtt: qick 0.2.450 raises DAC_AVTT to 3.0 V for this image (its DACs are not in 20 mA mode), through
    # /dev/gpiochip2, which this PYNQ 2.7 board does not have (crash, 2026-12-11). 0.2.418 (v2) and 0.2.291 (v1) never
    # touch DAC_AVTT, so the board has always run at 2.5 V, this image included. Raising it would be the risk: v1's
    # qick would then run its image at 3.0 V without lowering it, and AMD warns 3.0 V in 20 mA mode can damage the
    # device. So v2l keeps 2.5 V as v2 does: raises are skipped (logged), lowering is still allowed.
    "v2l": dict(lib="/home/xilinx/qick-450/qick_lib", version="0.2.450.1", bit=FWDIR + "/qick_216_rfbv2.bit",
                keep_avtt=True),
}
WATCH_PERIOD_S = 30
NS_TIMEOUT_S = 10


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def watch_registration(Pyro4, name, ns_host, ns_port):
    """Keep `name` registered on the nameserver with the URI that start_server registered."""
    uri = None
    ns = None
    while True:
        time.sleep(WATCH_PERIOD_S)
        try:
            # A proxy with a time limit, not locateNS: without one, a call to a nameserver that
            # went away can wait forever, and the watcher stops (2026-12-09).
            ns = Pyro4.Proxy("PYRO:Pyro.NameServer@{}:{}".format(ns_host, ns_port))
            ns._pyroTimeout = NS_TIMEOUT_S
            try:
                now = ns.lookup(name)
            except Pyro4.errors.NamingError:
                now = None
            if uri is None:
                # First successful look: this is our own registration (start_server made it).
                if now is not None:
                    uri = now
                    log("watcher: registration is {}".format(uri))
                continue
            if now is None:
                ns.register(name, uri)
                log("watcher: {} was not on the nameserver; registered again as {}".format(name, uri))
            elif str(now) != str(uri):
                log("watcher: WARNING {} on the nameserver is {}, not this daemon ({}). "
                    "Is a second daemon running (the board notebook)?".format(name, now, uri))
        except Exception as exc:  # nameserver down: try again next period
            log("watcher: nameserver not reachable ({}: {})".format(type(exc).__name__, exc))
        finally:
            if ns is not None:
                ns._pyroRelease()
                ns = None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fw", choices=sorted(FIRMWARE), required=True)
    parser.add_argument("--name", default="Qick101")
    parser.add_argument("--ns-host", default="192.168.137.26")
    parser.add_argument("--ns-port", type=int, default=9090)
    args = parser.parse_args()

    fw = FIRMWARE[args.fw]
    if fw["lib"]:
        sys.path.insert(0, fw["lib"])
    import Pyro4
    import qick
    from qick.pyro import start_server

    log("firmware {} | qick {} from {} | bitfile {}".format(args.fw, qick.__version__, qick.__file__, fw["bit"]))
    if qick.__version__ != fw["version"]:
        sys.exit("qick {} is not the library for firmware {} (needs {})".format(
            qick.__version__, args.fw, fw["version"]))

    if fw.get("keep_avtt"):
        keep_dac_avtt()

    threading.Thread(target=watch_registration, args=(Pyro4, args.name, args.ns_host, args.ns_port),
                     daemon=True).start()
    start_server(ns_host=args.ns_host, ns_port=args.ns_port, proxy_name=args.name, bitfile=fw["bit"])


def keep_dac_avtt():
    """Never raise DAC_AVTT (see FIRMWARE["v2l"]): qick.qick's set_dac_avtt only lowers it, or does nothing."""
    import importlib
    qq = importlib.import_module("qick.qick")
    set_avtt, read_avtt = qq.set_dac_avtt, qq.read_dac_avtt

    def guarded(val):
        now = read_avtt()
        if val > now + 0.1:
            log("DAC_AVTT: keeping {:.2f} V; not raising it to {} V (keep_avtt, as the v1 and v2 libraries)".format(now, val))
            return
        set_avtt(val)

    qq.set_dac_avtt = guarded


if __name__ == "__main__":
    main()
