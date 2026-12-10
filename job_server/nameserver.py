"""Pyro4 nameserver on all interfaces, port 9090. The board daemon registers Qick101 here.

    uv run mm-nameserver
"""
import Pyro4
import Pyro4.naming

NS_PORT = 9090


def start_nameserver(ns_port=NS_PORT):
    """Start a Pyro4 nameserver that listens on all network interfaces (blocks)."""
    Pyro4.config.SERIALIZERS_ACCEPTED = {"pickle"}
    Pyro4.config.PICKLE_PROTOCOL_VERSION = 4
    Pyro4.naming.startNSloop(host="0.0.0.0", port=ns_port)


def main():
    start_nameserver()


if __name__ == "__main__":
    main()
