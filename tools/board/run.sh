#!/bin/bash
# Start the QICK daemon with the same environment as PYNQ's Jupyter (/usr/local/bin/start_jupyter.sh):
# /etc/environment and /etc/profile.d/*.sh give the PYNQ venv, BOARD and XILINX_XRT. Without them
# `import qick` fails with "Could not import QickSoc: 'BOARD'". Run as root (PYNQ loads the bitstream).
set -a
. /etc/environment
set +a
for f in /etc/profile.d/*.sh; do . "$f"; done
exec /usr/local/share/pynq-venv/bin/python3 -u /opt/qick-daemon/qick_daemon.py \
    --fw "${FW:?set FW=v1, v2 or v2l in /etc/default/qick-daemon}" "$@"
