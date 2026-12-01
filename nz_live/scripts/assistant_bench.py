"""Assistant benchmark (plan_21112026.md Phase 0/1): A7's questions plus page switches, timed, with the prompt tokens
the model actually had to read for each answer (from llama-server's log on the board).

  python3 nz_live/scripts/assistant_bench.py TAG [BASE=http://127.0.0.1:15173]
  (default BASE goes through `adb forward tcp:15173 tcp:5173`, set up here; works without the hotspot)
-> nz_live/runs/assistant_bench_<TAG>.jsonl (one line per question) and a summary on stdout

Per question: right first tool (A7's rule), time to the first tool call, to the first answer text, total; and the
llama-server completions it caused: prompt tokens read and the time spent reading them, tokens written.
The order is fixed so runs compare: Live-page questions, then Net zero, Map, Results, back to Live.
"""
import json, re, subprocess, sys, time, urllib.request
from pathlib import Path

LOG = "/data/local/tmp/nz_live/logs/llama-server.log"
Q = [  # (page, question, first tool A7 accepts)
    ("/", "Is anything unusual right now?", "live_status|recent_anomalies"),
    ("/", "What is the campus grid draw right now, and what is forecast for the next hour?", "live_status"),
    ("/", "How much is the Palash solar plant producing right now?", "live_status"),
    ("/", "Were there any anomalies in the last few hours?", "recent_anomalies"),
    ("/", "Explain the most recent anomaly.", "explain_anomaly|recent_anomalies"),
    ("/", "Is the latest flag a real fault?", "recent_anomalies|explain_anomaly"),
    ("/", "Are the forecasts running on the NPU?", "live_status"),
    ("/", "Can you forecast campus solar for the next hour?", "live_status"),
    ("/whatif", "Is the campus net zero?", "net_zero"),
    ("/map", "When does the campus use the most power?", "get_stats|search_nodes|data_overview|compare_nodes"),
    ("/results", "Is the forecast better than persistence?", "model_results"),
    ("/", "Is anything unusual right now?", "live_status|recent_anomalies"),
]
PE = re.compile(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens")
EV = re.compile(r"\beval time =\s*([\d.]+) ms /\s*(\d+) tokens")


def adb(*a):
    return subprocess.run(["adb", *a], capture_output=True, text=True).stdout


def log_lines():
    return int(adb("shell", f"wc -l < {LOG}").strip() or 0)


def completions_since(n):
    out = []
    for l in adb("shell", f"tail -n +{n + 1} {LOG}").splitlines():
        if m := PE.search(l):
            out.append({"prompt_tokens": int(m.group(2)), "prompt_ms": float(m.group(1))})
        elif (m := EV.search(l)) and out and "prompt" not in l:
            out[-1].update({"gen_tokens": int(m.group(2)), "gen_ms": float(m.group(1))})
    return out


def ask(base, page, q):
    t0 = time.time()
    req = urllib.request.Request(f"{base}/api/chat", json.dumps({"messages": [{"role": "user", "content": q}],
                                 "context": {"page": page}}).encode(), {"content-type": "application/json"})
    tools, text, err, t_tool, t_text = [], "", None, None, None
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                if not line.strip():
                    continue
                o = json.loads(line)
                if o["type"] == "tool":
                    tools.append(o["name"]); t_tool = t_tool or time.time() - t0
                elif o["type"] == "text":
                    text += o["text"]; t_text = t_text or (time.time() - t0 if o["text"].strip() else None)
                elif o["type"] == "error":
                    err = o["message"]
    except Exception as e:
        err = str(e)
    return tools, text.strip(), err, t_tool, t_text, time.time() - t0


def main(tag, base):
    if base.endswith(":15173"):
        adb("forward", "tcp:15173", "tcp:5173")
    out = Path(__file__).resolve().parent.parent / "runs" / f"assistant_bench_{tag}.jsonl"
    rows = []
    with open(out, "w") as f:
        for i, (page, q, want) in enumerate(Q):
            n = log_lines()
            tools, text, err, t_tool, t_text, tot = ask(base, page, q)
            time.sleep(0.5)
            comps = completions_since(n)
            row = {"i": i, "page": page, "q": q, "tools": tools, "right_tool": bool(tools) and tools[0] in want.split("|"),
                   "t_first_tool_s": round(t_tool, 1) if t_tool else None, "t_first_text_s": round(t_text, 1) if t_text else None,
                   "total_s": round(tot, 1), "completions": comps,
                   "prompt_tokens_read": sum(c["prompt_tokens"] for c in comps),
                   "prompt_read_s": round(sum(c["prompt_ms"] for c in comps) / 1000, 1),
                   "gen_tokens": sum(c.get("gen_tokens", 0) for c in comps),
                   "gen_s": round(sum(c.get("gen_ms", 0) for c in comps) / 1000, 1), "answer": text, "error": err}
            rows.append(row)
            f.write(json.dumps(row) + "\n"); f.flush()
            print(f"{i:2d} {page:9s} tool {'OK ' if row['right_tool'] else 'BAD'} first-tool {row['t_first_tool_s']}s "
                  f"total {row['total_s']}s | read {row['prompt_tokens_read']} tok in {row['prompt_read_s']}s, "
                  f"wrote {row['gen_tokens']} in {row['gen_s']}s | {q[:45]}", flush=True)
    ok = sum(r["right_tool"] for r in rows)
    tot = [r["total_s"] for r in rows]
    print(f"right tool {ok}/{len(rows)}; total s median {sorted(tot)[len(tot)//2]}, max {max(tot)}; "
          f"prompt tokens read {sum(r['prompt_tokens_read'] for r in rows)} in {sum(r['prompt_read_s'] for r in rows):.0f}s; "
          f"written {sum(r['gen_tokens'] for r in rows)} in {sum(r['gen_s'] for r in rows):.0f}s -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:15173")
