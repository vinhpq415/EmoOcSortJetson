#!/usr/bin/env bash
# Emulate a bad network on the RECEIVE side of the Jetson (RTSP from the publisher PC).
# netem only shapes egress traffic, so incoming packets are redirected to an ifb device and
# shaped there. Needs sudo and the ifb + sch_netem kernel modules (present on JetPack 6).
#
#   sudo bash tools/netem_ingress.sh <iface> <profile>
#   sudo bash tools/netem_ingress.sh <iface> clear
#   sudo bash tools/netem_ingress.sh <iface> show
#
# <iface>: the link to the publisher, e.g. eth0 (onboard) or enx001122334455 (USB adapter)
# Profiles (also usable as NET_PROFILE in tools/jetson_phase11_stage3_lan_rtsp.sh):
#   clean        remove shaping
#   delay20      20 ms +/- 5 ms delay (normal distribution)
#   delay100     100 ms +/- 20 ms delay
#   loss05       0.5 % random packet loss
#   loss2        2 % random packet loss
#   burst        1 % loss in bursts (Gilbert-Elliott-like, correlation 25 %)
#   rate20       20 Mbit/s bandwidth limit + 5 ms delay
#   wifi         30 ms +/- 15 ms delay, 1 % loss, 50 Mbit/s (rough Wi-Fi like link)
# Custom: NETEM_ARGS="delay 50ms 10ms loss 1%" sudo -E bash tools/netem_ingress.sh eth0 custom
set -euo pipefail

IFACE="${1:?usage: netem_ingress.sh <iface> <profile|clear|show>}"
PROFILE="${2:-show}"
IFB="${IFB_DEV:-ifb0}"

netem_args() {
  case "$1" in
    delay20)  echo "delay 20ms 5ms distribution normal" ;;
    delay100) echo "delay 100ms 20ms distribution normal" ;;
    loss05)   echo "loss 0.5%" ;;
    loss2)    echo "loss 2%" ;;
    burst)    echo "loss 1% 25%" ;;
    rate20)   echo "delay 5ms rate 20mbit" ;;
    wifi)     echo "delay 30ms 15ms distribution normal loss 1% rate 50mbit" ;;
    custom)   echo "${NETEM_ARGS:?set NETEM_ARGS for the custom profile}" ;;
    *) echo "unknown profile: $1" >&2; exit 2 ;;
  esac
}

clear_all() {
  tc qdisc del dev "$IFACE" ingress 2>/dev/null || true
  if ip link show "$IFB" >/dev/null 2>&1; then
    tc qdisc del dev "$IFB" root 2>/dev/null || true
    ip link set dev "$IFB" down || true
  fi
}

show() {
  echo "== $IFACE ingress"; tc qdisc show dev "$IFACE" || true
  if ip link show "$IFB" >/dev/null 2>&1; then echo "== $IFB"; tc qdisc show dev "$IFB" || true; fi
}

case "$PROFILE" in
  show) show; exit 0 ;;
  clear|clean) clear_all; echo "[netem] cleared shaping on $IFACE"; show; exit 0 ;;
esac

ARGS="$(netem_args "$PROFILE")"
modprobe ifb numifbs=1 2>/dev/null || true
modprobe sch_netem 2>/dev/null || true
ip link show "$IFB" >/dev/null 2>&1 || ip link add "$IFB" type ifb
ip link set dev "$IFB" up

clear_all
ip link set dev "$IFB" up
tc qdisc add dev "$IFACE" handle ffff: ingress
tc filter add dev "$IFACE" parent ffff: protocol all u32 match u32 0 0 action mirred egress redirect dev "$IFB"
# shellcheck disable=SC2086
tc qdisc add dev "$IFB" root netem $ARGS
echo "[netem] $IFACE ingress -> $IFB : netem $ARGS  (profile=$PROFILE)"
show
