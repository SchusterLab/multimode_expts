#!/bin/bash
# Install the QICK daemon service on the board. Run on the board from this folder, as root:
#   sudo bash install.sh [v1|v2|v2l]
# Copies the files, keeps a dated backup of any file it replaces, checks the sudoers file before it
# installs it, and enables the service at boot. It does not start the service (see README.md:
# stop the notebook daemon first).
set -eu
cd "$(dirname "$0")"
FW="${1:-v1}"
STAMP="$(date +%Y%m%d-%H%M%S)"

backup() { [ -e "$1" ] && cp -a "$1" "$1.bak-$STAMP" && echo "backup: $1.bak-$STAMP" || true; }

visudo -cf sudoers-qick-daemon

install -d -m 755 /opt/qick-daemon
for f in qick_daemon.py run.sh set_fw.sh; do
    backup "/opt/qick-daemon/$f"
    install -m 755 -o root -g root "$f" "/opt/qick-daemon/$f"
done
backup /etc/systemd/system/qick-daemon.service
install -m 644 -o root -g root qick-daemon.service /etc/systemd/system/qick-daemon.service
if [ ! -e /etc/default/qick-daemon ]; then
    echo "FW=$FW" > /etc/default/qick-daemon
fi
backup /etc/sudoers.d/qick-daemon
install -m 440 -o root -g root sudoers-qick-daemon /etc/sudoers.d/qick-daemon
visudo -c

systemctl daemon-reload
systemctl enable qick-daemon
echo "installed; $(cat /etc/default/qick-daemon); start with: sudo systemctl start qick-daemon"
