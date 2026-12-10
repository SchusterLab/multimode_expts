#!/bin/bash
# Select the firmware of the QICK daemon and restart it: sudo /opt/qick-daemon/set_fw.sh v1|v2
# (sudoers allows exactly these two calls for xilinx, without a password).
set -eu
case "${1:-}" in
    v1|v2) ;;
    *) echo "usage: $0 v1|v2" >&2; exit 2 ;;
esac
echo "FW=$1" > /etc/default/qick-daemon
systemctl restart qick-daemon
echo "qick-daemon restarted with FW=$1"
