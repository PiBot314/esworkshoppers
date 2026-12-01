#!/usr/bin/env bash
# Push libsolar_24h_alone.so + test windows to the QIDK, run on the HTP, pull outputs (needs the QAIRT 2.47 runtime in $D/{bin,lib},
# as for aimet_quantization/scripts/09_run_on_qidk.sh).
set -euo pipefail
SERIAL="${SERIAL:-d42f06b}"; D=/data/local/tmp/nz_aimet
HERE="$(cd "$(dirname "$0")" && pwd)"
adb -s $SERIAL shell "mkdir -p $D/solar_24h_alone"
adb -s $SERIAL push "$HERE/test" "$D/solar_24h_alone/" | tail -1
adb -s $SERIAL push "$HERE/test_list.txt" "$HERE/libsolar_24h_alone.so" "$D/solar_24h_alone/" > /dev/null
adb -s $SERIAL shell "cd $D && rm -rf solar_24h_alone/out && export LD_LIBRARY_PATH=$D/lib ADSP_LIBRARY_PATH=$D/lib && \
  ./bin/qnn-net-run --backend lib/libQnnHtp.so --model solar_24h_alone/libsolar_24h_alone.so --input_list solar_24h_alone/test_list.txt \
    --output_dir solar_24h_alone/out --perf_profile burst --profiling_level basic > solar_24h_alone/run.log 2>&1"
rm -rf "$HERE/device_out"
adb -s $SERIAL pull "$D/solar_24h_alone/out" "$HERE/device_out" > /dev/null
adb -s $SERIAL pull "$D/solar_24h_alone/run.log" "$HERE/" > /dev/null
echo "pulled -> $HERE/device_out; score: python3 forecast_2025/b5_score_board.py solar_24h_alone"
