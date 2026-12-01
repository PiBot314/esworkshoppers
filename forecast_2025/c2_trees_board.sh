#!/usr/bin/env bash
# C2 on the board (21 Nov): build a tree graph from c2_trees_npu.py for the QIDK (aarch64-android), push it with the
# emulator's test rows, run on the HTP, pull, score. Same converter flags as the emulator variant, so the board is
# compared like for like (as b5_board_package.sh does for the LSTMs).
#
#   forecast_2025/c2_trees_board.sh H MODE VARIANT      e.g. 1h lgb fp16  |  1h lgb w8a16_pertensor
#   (after: python3 forecast_2025/c2_trees_npu.py H 0 500 MODE)
# -> forecast_2025/trees_npu/grid_<H>_<MODE>_<VARIANT>_board/  lib<STEM>.so, test_list.txt, device_out/, run.log
#    score merged into trees_npu/grid_<H>_<MODE>.npu.json ("board"); latency: b7_board_latency.sh <STEM>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
FINAL="$(cd "$HERE/.." && pwd)"
IMAGE="${IMAGE:-qairt-fixed:2.47}"
SERIAL="${SERIAL:-d42f06b}"; D=/data/local/tmp/nz_aimet
H=$1; MODE=$2; V=$3
W="$HERE/trees_npu/grid_${H}_${MODE}"
S="grid_${H}_${MODE}_${V}"
B="$HERE/trees_npu/${S}_board"
[ -f "$W/raw_test.txt" ] || { echo "run c2_trees_npu.py $H 0 500 $MODE first"; exit 1; }
F=$(python3 -c "import onnx,sys; m=onnx.load(sys.argv[1]); print(m.graph.input[0].type.tensor_type.shape.dim[1].dim_value)" "$W/grid_${H}_lgbm_gemm.onnx")
case $V in
  w8a16_pertensor) FL="--input_list /local/${W#$FINAL/}/raw_cal.txt --act_bitwidth 16 --weights_bitwidth 8 --bias_bitwidth 32" ;;
  fp16) FL="--float_bitwidth 16" ;;
  *) echo "variant $V not supported on the board (w8a16_perrow fails to build)"; exit 1 ;;
esac
mkdir -p "$B"
REL=${B#$FINAL/}
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$FINAL:/local:z" "$IMAGE" bash -c "
  source /usr/venv/bin/activate; source \$QAIRT_SDK_ROOT/bin/envsetup.sh >/dev/null
  set -eo pipefail
  export PATH=\$ANDROID_NDK_ROOT:\$PATH
  cd /local/$REL
  qnn-onnx-converter --input_network /local/${W#$FINAL/}/grid_${H}_lgbm_gemm.onnx --input_dim x 1,$F --input_dim m 1,$F \
     --no_simplification --preserve_io layout $FL --output_path $S.cpp > conv.log 2>&1
  qnn-model-lib-generator -c $S.cpp -b $S.bin -o lib -t aarch64-android > libgen.log 2>&1
  cp lib/aarch64-android/lib$S.so .
  echo built lib$S.so
"
# test rows: the emulator's files, device paths relative to $D
sed "s#/local/${W#$FINAL/}/raw_test/#$S/test/#g" "$W/raw_test.txt" > "$B/test_list.txt"
adb -s "$SERIAL" shell "rm -rf $D/$S && mkdir -p $D/$S"
adb -s "$SERIAL" push "$W/raw_test" "$D/$S/" | tail -1
adb -s "$SERIAL" shell "mv $D/$S/raw_test $D/$S/test"
adb -s "$SERIAL" push "$B/test_list.txt" "$B/lib$S.so" "$D/$S/" > /dev/null
adb -s "$SERIAL" shell "cd $D && export LD_LIBRARY_PATH=$D/lib ADSP_LIBRARY_PATH=$D/lib && \
  ./bin/qnn-net-run --backend lib/libQnnHtp.so --model $S/lib$S.so --input_list $S/test_list.txt \
    --output_dir $S/out --perf_profile burst > $S/run.log 2>&1; echo exit \$?; tail -2 $S/run.log"
rm -rf "$B/device_out"
adb -s "$SERIAL" pull "$D/$S/out" "$B/device_out" > /dev/null
adb -s "$SERIAL" pull "$D/$S/run.log" "$B/" > /dev/null
cd "$FINAL" && python3 forecast_2025/c2_trees_npu.py --board "$H" "$MODE" "$V"
