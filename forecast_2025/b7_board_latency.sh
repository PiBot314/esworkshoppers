#!/usr/bin/env bash
# B7 (21 Nov): on-device latency of a package already pushed by a run_on_board.sh (fused/*_board, trees_npu/*_board).
# Same method as aimet_quantization/scripts/11_benchmark_latency.sh: N inferences of the first test window, burst,
# basic profiling, qnn-profile-viewer on the device. The live loop's runners share the HTP, so expect some noise.
#
#   forecast_2025/b7_board_latency.sh STEM [N=300]     (device dir /data/local/tmp/nz_aimet/STEM, lib STEM/libSTEM.so)
# -> forecast_2025/board_latency/STEM.txt (full viewer output) and a one-line summary on stdout
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SERIAL="${SERIAL:-d42f06b}"; D=/data/local/tmp/nz_aimet
S=$1; N=${2:-300}
mkdir -p "$HERE/board_latency"
OUT="$HERE/board_latency/$S.txt"
adb -s "$SERIAL" shell "cd $D && head -1 $S/test_list.txt > $S/one.txt && rm -rf $S/lat && \
  export LD_LIBRARY_PATH=$D/lib ADSP_LIBRARY_PATH=$D/lib && \
  ./bin/qnn-net-run --backend lib/libQnnHtp.so --model $S/lib$S.so --input_list $S/one.txt --num_inferences $N \
    --keep_num_outputs 1 --perf_profile burst --profiling_level basic --output_dir $S/lat > /dev/null 2>&1 && \
  ./bin/qnn-profile-viewer --input_log $S/lat/qnn-profiling-data_0.log" > "$OUT" 2>&1
python3 - "$OUT" "$S" <<'EOF'
import re, sys
t = open(sys.argv[1]).read()
avg = t.split("Execute Stats (Average):")[-1]
def us(label):
    m = re.search(label + r"[^\n]*\n(?:[^\n]*\n)*?\s*NetRun: (\d+) us", avg)
    return int(m.group(1)) if m else None
ips = re.search(r"IPS \(includes IO and misc. time\): ([\d.]+)", t)
acc = re.search(r"Accelerator \(execute( excluding wait)?\) time: (\d+) us", avg) or \
      re.search(r"Accelerator[^\n]*?(\d+) us", avg)
tot = us("Total Inference Time:")
print(f"{sys.argv[2]}: total {tot/1000 if tot else '?'} ms/inference (NetRun), "
      f"{ips.group(1) if ips else '?'} inf/s incl. IO" + (f", accelerator {int(acc.groups()[-1])/1000} ms" if acc else ""))
EOF
