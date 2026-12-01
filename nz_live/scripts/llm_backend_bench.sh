#!/usr/bin/env bash
# Phase 1 of archive/plan_21112026.md: the assistant's model (same Qwen3-4B Q4_0 GGUF) on each backend of the QIDK,
# with llama-bench from the Snapdragon build (nz_live/scripts/build_llama_snapdragon.sh --push).
#   nz_live/scripts/llm_backend_bench.sh TAG [P=512] [N=64] [R=2]
# -> nz_live/runs/llm_bench_<TAG>.txt (llama-bench tables + CPU/NPU temperatures before and after each config)
# The live llama-server stays up (idle unless someone chats); run when nobody is using the assistant.
set -euo pipefail
TAG=$1; P=${2:-512}; N=${3:-64}; R=${4:-2}
D=/data/local/tmp/llama-snapdragon
M=/data/local/tmp/nz_live/models/Qwen3-4B-Instruct-2507-Q4_0-requant.gguf
OUT="$(cd "$(dirname "$0")/.." && pwd)/runs/llm_bench_$TAG.txt"
temps() { adb shell 'for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type); case $t in cpu-1-0-0|cpu-1-1-0|cpu-2-0-0|nsphvx-0|nsphmx-0|gpuss-0) printf "%s=%s " $t $(( $(cat $z/temp)/1000 ));; esac; done'; }
run() {  # name, llama-bench args
  local name=$1; shift
  { echo "== $name  ($*)"; echo "temps before: $(temps)"; } >> "$OUT"
  adb shell "cd $D && LD_LIBRARY_PATH=$D/lib ADSP_LIBRARY_PATH=$D/lib ./bin/llama-bench -m $M -p $P -n $N -r $R $* 2>&1" \
    | grep -E '^\|' >> "$OUT" || echo "FAILED" >> "$OUT"
  echo "temps after: $(temps)" >> "$OUT"; echo >> "$OUT"
  tail -4 "$OUT"
  sleep 20   # cool down between configs
}
: > "$OUT"
run cpu_t6 -dev none -ngl 0 -t 6
run cpu_t4 -dev none -ngl 0 -t 4
run gpu    -dev GPUOpenCL -ngl 99 -t 4
run npu    -dev HTP0 -ngl 99 -t 4
echo "-> $OUT"
