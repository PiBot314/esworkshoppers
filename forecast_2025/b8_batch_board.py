"""B8 (STATUS item 4b, 21 Nov): one NPU call for several plants. The fused graphs take a dynamic batch (ONNX Runtime:
batch 6 == six single calls, exactly), so this only needs a batch-B conversion: the emulator's windows grouped B at a
time, the same per-row W8A16 settings as b5_board_package.sh (calibration = the same windows, grouped, so the same
ranges), built for aarch64-android, run on the board, scored vs FP32, then timed with b7_board_latency.sh.

  python3 forecast_2025/b8_batch_board.py STEM [B=6]      (needs fused/<STEM>_emu/raw_{cal,test}: see b5's message)
-> fused/<STEM>_b<B>_board/  (lib, test lists, device_out, board.json); latency: board_latency/<STEM>_b<B>.txt
"""
import json, os, subprocess, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent
IMAGE = os.environ.get("IMAGE", "qairt-fixed:2.47")
SERIAL = os.environ.get("SERIAL", "d42f06b")
D = "/data/local/tmp/nz_aimet"


def sqnr(ref, x):
    return float(10 * np.log10(np.sum(ref ** 2) / max(np.sum((ref - x) ** 2), 1e-30)))


def parse_list(path):
    """input-list lines 'name:=/local/…raw …' -> list of {name: local Path}"""
    rows = []
    for l in Path(path).read_text().splitlines():
        if l.strip():
            rows.append({k: FINAL / v.replace("/local/", "", 1) for k, v in (p.split(":=") for p in l.split())})
    return rows


def main(stem, B=6):
    onnx_path = HERE / "fused" / f"{stem}.onnx"
    emu = HERE / "fused" / f"{stem}_emu"
    S = f"{stem}_b{B}"
    out = HERE / "fused" / f"{S}_board"
    if not (emu / "raw_cal").is_dir():
        raise SystemExit(f"move archive/forecast_2025_emulator_work/{stem}_emu/raw_{{cal,test}} back to {emu} first")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    shapes = {i.name: [d for d in i.shape[1:]] for i in sess.get_inputs()}
    for sub in ("cal", "test"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for f in (out / sub).glob("*.raw"):
            f.unlink()
    feeds_test = []
    for sub in ("cal", "test"):
        rows = parse_list(emu / f"raw_{sub}.txt")
        lines = []
        for g in range(len(rows) // B):
            grp = rows[g * B:(g + 1) * B]
            parts, feed = [], {}
            for name in shapes:
                arr = np.concatenate([np.fromfile(r[name], np.float32).reshape([1] + shapes[name]) for r in grp])
                p = out / sub / f"{name}_{g:04d}.raw"
                arr.tofile(p)
                feed[name] = arr
                parts.append(f"{name}:=" + (f"/local/{p.relative_to(FINAL)}" if sub == "cal" else f"{S}/{sub}/{p.name}"))
            lines.append(" ".join(parts))
            if sub == "test":
                feeds_test.append(feed)
        (out / f"{sub}_list.txt").write_text("\n".join(lines) + "\n")
    dims = " ".join(f"--input_dim {n} {B},{','.join(str(d) for d in s)}" for n, s in shapes.items())
    rel = out.relative_to(FINAL)
    script = f"""
source /usr/venv/bin/activate; source $QAIRT_SDK_ROOT/bin/envsetup.sh >/dev/null
set -eo pipefail
export PATH=$ANDROID_NDK_ROOT:$PATH
cd /local/{rel}
qnn-onnx-converter --input_network /local/{onnx_path.relative_to(FINAL)} --no_simplification --expand_lstm_op_structure \\
   --preserve_io layout {dims} --input_list /local/{rel}/cal_list.txt --act_bitwidth 16 --weights_bitwidth 8 \\
   --bias_bitwidth 32 --use_per_row_quantization --enable_per_row_quantized_bias --output_path {S}.cpp > conv.log 2>&1
qnn-model-lib-generator -c {S}.cpp -b {S}.bin -o lib -t aarch64-android > libgen.log 2>&1
cp lib/aarch64-android/lib{S}.so .
echo built lib{S}.so
"""
    r = subprocess.run(["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                        "-v", f"{FINAL}:/local:z", IMAGE, "bash", "-c", script], capture_output=True, text=True)
    print(r.stdout[-500:], r.stderr[-1500:], flush=True)
    if r.returncode:
        raise SystemExit(f"build failed; see {out}/conv.log, libgen.log")
    adb = lambda *a: subprocess.run(["adb", "-s", SERIAL, *a], capture_output=True, text=True, check=True).stdout
    adb("shell", f"rm -rf {D}/{S} && mkdir -p {D}/{S}")
    adb("push", str(out / "test"), f"{D}/{S}/")
    adb("push", str(out / "test_list.txt"), str(out / f"lib{S}.so"), f"{D}/{S}/")
    adb("shell", f"cd {D} && export LD_LIBRARY_PATH={D}/lib ADSP_LIBRARY_PATH={D}/lib && ./bin/qnn-net-run "
                 f"--backend lib/libQnnHtp.so --model {S}/lib{S}.so --input_list {S}/test_list.txt "
                 f"--output_dir {S}/out --perf_profile burst > {S}/run.log 2>&1")
    subprocess.run(["rm", "-rf", str(out / "device_out")])
    adb("pull", f"{D}/{S}/out", str(out / "device_out"))
    outs = [o.name for o in sess.get_outputs()]
    res = {"stem": stem, "batch": B, "calls": len(feeds_test), "windows": len(feeds_test) * B, "sqnr_vs_fp32_db": []}
    for k, name in enumerate(outs):
        ref = np.concatenate([sess.run(None, f)[k] for f in feeds_test])
        got = np.concatenate([np.fromfile(out / "device_out" / f"Result_{i}" / f"{name}.raw", np.float32)
                              .reshape((B,) + ref.shape[1:]) for i in range(len(feeds_test))])
        res["sqnr_vs_fp32_db"].append(round(sqnr(ref, got), 2))
    res["pass_44dB"] = all(v >= 44 for v in res["sqnr_vs_fp32_db"])
    json.dump(res, open(out / "board.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
