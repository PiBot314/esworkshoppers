#!/usr/bin/env bash
# Resource profile of the live loop on the board around one 15-min check (27 Nov; nz_live/runs/cycle_profile_27nov/).
# Every ~0.7 s on the board: /proc/<pid>/stat of nz_dashboard, the Bun dashboard, llama-server and every nz_runner,
# the whole-CPU line of /proc/stat, MemAvailable, the hottest cpu* thermal zone; every 6th sample `top` (6 busiest).
# Read-only on the board (writes only /data/local/tmp/nz_live/tmp/). Runs as the shell user; no adb root needed.
#
#   nz_live/scripts/cycle_profile.sh [samples=700] [out=cycle_profile.txt]   # start ~2 min before a check (hh:02/17/32/47)
#   python3 nz_live/scripts/cycle_profile.py cycle_profile.txt                # summary
set -euo pipefail
N=${1:-700}; OUT=${2:-cycle_profile.txt}; D=/data/local/tmp/nz_live/tmp
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/prof.sh" <<'EOF'
#!/system/bin/sh
N=$1; OUT=$2; shift 2; PIDS="$*"; : > $OUT
TZ=""; for z in /sys/class/thermal/thermal_zone*; do case "$(cat $z/type)" in cpu*) TZ="$TZ $z/temp";; esac; done
i=0
while [ $i -lt $N ]; do
  { echo "T $(date +%s.%N)"
    for p in $PIDS $(pidof nz_runner); do echo "P $(cat /proc/$p/stat)"; done
    echo "S $(head -1 /proc/stat)"
    echo "M $(grep MemAvailable /proc/meminfo)"
    echo "C $(cat $TZ | sort -n | tail -1)"
    [ $((i % 6)) -eq 0 ] && top -b -n 2 -d 1 -q -o PID,%CPU,RES,NAME -s 2 | sed -n '/^$/,$p' | grep -v '^$' | head -6 | sed 's/^/Q /'
  } >> $OUT 2>/dev/null
  sleep 0.5; i=$((i+1))
done
EOF
adb push "$TMP/prof.sh" $D/cycle_prof.sh >/dev/null
adb shell chmod 755 $D/cycle_prof.sh
# (pidof's argument names the process, not this script, so it can't match the adb shell running it)
PIDS=$(adb shell 'echo $(pidof nz_dashboard) $(pidof ld-musl-aarch64.so.1) $(pidof llama-server)' | tr -d '\r')
echo "pids: nz_dashboard bun llama-server = $PIDS; $N samples (~$((N * 8 / 10 / 60)) min)"
adb shell "cd $D && rm -f cycle_profile.txt && $D/cycle_prof.sh $N cycle_profile.txt $PIDS"
adb pull $D/cycle_profile.txt "$OUT" >/dev/null
echo "saved $OUT"
