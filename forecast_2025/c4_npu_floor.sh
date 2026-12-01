#!/usr/bin/env bash
# C4 (28 Nov): the HTP's per-call floor. Is there any network small enough to beat the grid trees on the CPU (3.5 us)?
# Builds dummy networks with random weights (only latency matters), one [1, 96] float32 input as the live server uses:
#   floor_gemm   96 -> 1                    (a single matmul: the cheapest useful graph)
#   floor_mlp64  96 -> 64 -> 64 -> 1, ReLU  (the size a network distilled from LightGBM would plausibly be)
#   floor_mlp256 96 -> 256 -> 256 -> 1, ReLU
# each as FP16 and W8A16 (calibrated on random rows), pushes them, times them with b7_board_latency.sh.
#
#   forecast_2025/c4_npu_floor.sh [N=1000]
# -> forecast_2025/npu_floor/<stem>/ (onnx, lib<stem>.so), forecast_2025/board_latency/<stem>.txt, summary on stdout
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
FINAL="$(cd "$HERE/.." && pwd)"
IMAGE="${IMAGE:-qairt-fixed:2.47}"
SERIAL="${SERIAL:-d42f06b}"; D=/data/local/tmp/nz_aimet
N=${1:-1000}
W="$HERE/npu_floor"; mkdir -p "$W"

python3 - "$W" <<'EOF'
import sys
from pathlib import Path
import numpy as np, onnx
from onnx import TensorProto, helper, numpy_helper
W = Path(sys.argv[1]); rng = np.random.default_rng(0)
def build(name, sizes):
    nodes, inits, x = [], [], "p"
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        w = numpy_helper.from_array((rng.standard_normal((a, b)) / np.sqrt(a)).astype(np.float32), f"w{i}")
        c = numpy_helper.from_array((0.1 * rng.standard_normal(b)).astype(np.float32), f"b{i}")
        inits += [w, c]
        y = "pred" if i == len(sizes) - 2 else f"h{i}"
        nodes.append(helper.make_node("Gemm", [x, f"w{i}", f"b{i}"], [y + ("" if y == "pred" else "_lin")]))
        if y != "pred":
            nodes.append(helper.make_node("Relu", [y + "_lin"], [y]))
        x = y
    g = helper.make_graph(nodes, name, [helper.make_tensor_value_info("p", TensorProto.FLOAT, [1, 96])],
                          [helper.make_tensor_value_info("pred", TensorProto.FLOAT, [1, 1])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
    onnx.checker.check_model(m); onnx.save(m, W / f"{name}.onnx")
for name, sizes in [("floor_gemm", [96, 1]), ("floor_mlp64", [96, 64, 64, 1]), ("floor_mlp256", [96, 256, 256, 1])]:
    build(name, sizes)
(W / "raw").mkdir(exist_ok=True)
for i in range(50):
    rng.standard_normal((1, 96)).astype(np.float32).tofile(W / "raw" / f"r{i}.raw")
(W / "cal.txt").write_text("".join(f"/local/forecast_2025/npu_floor/raw/r{i}.raw\n" for i in range(50)))
print("onnx + 50 random rows written")
EOF

STEMS=()
for M in floor_gemm floor_mlp64 floor_mlp256; do
  for V in fp16 w8a16; do
    S="${M}_${V}"; STEMS+=("$S")
    case $V in
      fp16)  FL="--float_bitwidth 16" ;;
      w8a16) FL="--input_list /local/forecast_2025/npu_floor/cal.txt --act_bitwidth 16 --weights_bitwidth 8 --bias_bitwidth 32" ;;
    esac
    mkdir -p "$W/$S"
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$FINAL:/local:z" "$IMAGE" bash -c "
      source /usr/venv/bin/activate; source \$QAIRT_SDK_ROOT/bin/envsetup.sh >/dev/null
      set -eo pipefail
      export PATH=\$ANDROID_NDK_ROOT:\$PATH
      cd /local/forecast_2025/npu_floor/$S
      qnn-onnx-converter --input_network ../$M.onnx --input_dim p 1,96 --no_simplification --preserve_io layout \
         $FL --output_path $S.cpp > conv.log 2>&1
      qnn-model-lib-generator -c $S.cpp -b $S.bin -o lib -t aarch64-android > libgen.log 2>&1
      cp lib/aarch64-android/lib$S.so .
      echo built lib$S.so
    "
    adb -s "$SERIAL" shell "rm -rf $D/$S && mkdir -p $D/$S"
    adb -s "$SERIAL" push "$W/raw/r0.raw" "$W/$S/lib$S.so" "$D/$S/" > /dev/null
    adb -s "$SERIAL" shell "echo $S/r0.raw > $D/$S/test_list.txt"
  done
done

echo "--- latency, $N inferences each (burst; the live loop shares the HTP, so expect some noise)"
for S in "${STEMS[@]}"; do "$HERE/b7_board_latency.sh" "$S" "$N"; done
