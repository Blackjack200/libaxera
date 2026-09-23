#!/bin/bash
# Share this Mac's uplink with the AX650 board on the USB Ethernet dock.
#
#   Mac en10 172.31.77.1/24  <-- cable -->  AX enx00e04c432d70 172.31.77.2/24 (gw .1)
#
# NAT goes out of whichever interface currently carries the default route
# (the proxy's utun when it's on, otherwise the physical uplink), so the board
# sees the same network the Mac does. Not persistent across Mac reboots.
#
# Usage: sudo scripts/mac-share-net.sh [up|down]
set -euo pipefail

SUBNET=172.31.77.0/24
ANCHOR=com.apple/libaxera

if [[ $EUID -ne 0 ]]; then
    echo "run with sudo" >&2
    exit 1
fi

case "${1:-up}" in
up)
    rules=""
    # Every interface that holds a default route gets a NAT rule, so traffic
    # keeps working if the proxy is toggled off (falls back to en0).
    for ifc in $(netstat -rn -f inet | awk '$1 == "default" {print $NF}' | sort -u); do
        rules+="nat on ${ifc} inet from ${SUBNET} to any -> (${ifc})"$'\n'
    done
    sysctl -w net.inet.ip.forwarding=1 >/dev/null
    printf '%s' "$rules" | pfctl -q -a "$ANCHOR" -f -
    pfctl -q -E 2>/dev/null || true
    echo "forwarding on; NAT rules in anchor ${ANCHOR}:"
    pfctl -a "$ANCHOR" -s nat 2>/dev/null
    ;;
down)
    pfctl -q -a "$ANCHOR" -F all 2>/dev/null || true
    sysctl -w net.inet.ip.forwarding=0 >/dev/null
    echo "NAT removed, forwarding off"
    ;;
*)
    echo "usage: $0 [up|down]" >&2
    exit 1
    ;;
esac
