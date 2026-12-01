#!/usr/bin/env bash
# Phase 1 of archive/plan_21112026.md: build the vendored llama.cpp for the QIDK with all three Snapdragon backends
# (CPU, Adreno GPU via OpenCL, Hexagon NPU), in Qualcomm's public toolchain image, as
# nz_live/third_party/llama.cpp/docs/backend/snapdragon/README.md describes. Same settings as its
# "arm64-android-snapdragon-release" preset, passed on the command line so the source tree stays untouched
# (no preset file copied in, build directory outside the tree). No source changes. The server's own web UI is not
# embedded (its prebuilt assets are downloaded at build time and failed to verify on 21 Nov; the dashboard only uses the API).
#
#   nz_live/scripts/build_llama_snapdragon.sh            -> nz_live/build/llama-snapdragon/pkg/{bin,lib}
#   nz_live/scripts/build_llama_snapdragon.sh --push     also push to /data/local/tmp/llama-snapdragon/ on the board
#
# The board's working assistant (nz_live/build/llama, CPU only, started by start.sh) is NOT touched.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NZ="$(cd "$HERE/.." && pwd)"
SRC="$NZ/third_party/llama.cpp"
OUT="$NZ/build/llama-snapdragon"
IMAGE="${IMAGE:-ghcr.io/snapdragon-toolchain/arm64-android:v0.8}"
mkdir -p "$OUT"
docker run --rm -u "$(id -u):$(id -g)" -e JOBS="${JOBS:-8}" -v "$SRC:/src:ro" -v "$OUT:/out" --platform linux/amd64 "$IMAGE" bash -c '
  set -euo pipefail
  : "${ANDROID_NDK_ROOT:?}" "${HEXAGON_SDK_ROOT:?}"
  FLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -flto -D_GNU_SOURCE"
  cmake -S /src -B /out/build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 \
    -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake \
    -DCMAKE_C_FLAGS="$FLAGS" -DCMAKE_CXX_FLAGS="$FLAGS" \
    -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG" -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" \
    -DCMAKE_PREFIX_PATH="${OPENCL_SDK_ROOT:-}" -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" \
    -DHEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-}" -DPREBUILT_LIB_DIR=android_aarch64 \
    -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_OPENCL=ON -DGGML_HEXAGON=ON -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF > /out/configure.log 2>&1
  cmake --build /out/build -j"${JOBS:-8}" > /out/build.log 2>&1
  rm -rf /out/pkg && cmake --install /out/build --prefix /out/pkg > /out/install.log 2>&1
  echo built: $(ls /out/pkg/lib | tr "\n" " ")
'
if [ "${1:-}" = --push ]; then
  adb shell "mkdir -p /data/local/tmp/llama-snapdragon"
  adb push "$OUT/pkg/bin" "$OUT/pkg/lib" /data/local/tmp/llama-snapdragon/ | tail -1
fi
