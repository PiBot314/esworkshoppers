#!/usr/bin/env bash
# USB fallback route from the QIDK to the campus API (19 Nov). The live loop (loop.ts) tries the API directly over
# Wi-Fi first, then http://127.0.0.1:19999 on the board. This script makes that second address work:
#   board 127.0.0.1:19999 --adb reverse (USB)--> laptop 127.0.0.1:19999 --socat--> campus API
# The laptop opens the connection to the API itself, so Docker's FORWARD=DROP (SYSTEM_DESIGN.md §9.2) doesn't apply.
# 27 Nov: also relays Open-Meteo for the weather recorder (weather.ts), which has no other way out over USB:
#   board 127.0.0.1:19443 -> api.open-meteo.com:443, 127.0.0.1:19444 -> previous-runs-api.open-meteo.com:443
# Plain TCP relays: TLS runs end to end between the board and Open-Meteo (the board sends the real hostname as SNI
# and checks the certificate against it), so the laptop sees only encrypted bytes.
# Runs as the systemd user service nz-usb-uplink.service (see README.md here); re-adds the reverse after a replug.
set -u
SERIAL=${SERIAL:-d42f06b}
PORT=${PORT:-19999}
API=${API:-10.2.203.214:9999}
# extra relays "port:host:port" (board port = laptop port)
EXTRA=${EXTRA:-"19443:api.open-meteo.com:443 19444:previous-runs-api.open-meteo.com:443"}
log() { echo "$(date -Is) $*"; }

socat TCP-LISTEN:"$PORT",bind=127.0.0.1,reuseaddr,fork TCP:"$API",connect-timeout=10 &
RELAY=$!
PIDS="$RELAY"
PORTS="$PORT"
for r in $EXTRA; do
	p=${r%%:*}
	socat TCP-LISTEN:"$p",bind=127.0.0.1,reuseaddr,fork TCP:"${r#*:}",connect-timeout=10 &
	PIDS="$PIDS $!"; PORTS="$PORTS $p"
	log "relay 127.0.0.1:$p -> ${r#*:} (pid $!)"
done
trap 'kill $PIDS 2>/dev/null' EXIT
trap 'exit 0' TERM INT
log "relay 127.0.0.1:$PORT -> $API (pid $RELAY)"

was=""
while kill -0 "$RELAY" 2>/dev/null; do
	state=$(adb -s "$SERIAL" get-state 2>/dev/null || true)
	if [ "$state" = device ]; then
		list=$(adb -s "$SERIAL" reverse --list 2>/dev/null)
		for p in $PORTS; do
			if ! grep -q "tcp:$p " <<<"$list "; then
				adb -s "$SERIAL" reverse "tcp:$p" "tcp:$p" >/dev/null && log "board connected: reverse tcp:$p set"
			fi
		done
	elif [ "$was" = device ]; then
		log "board disconnected from USB"
	fi
	was=$state
	sleep 10
done
log "relay exited"
exit 1
