"""Where a decode forward's time goes, from an xprof trace (run_dir/xprof, --xprof_at).

usage: .cache/xprof_venv/bin/python analysis/xprof_decode.py <run_dir>/xprof [top_n]
Needs the `xprof` package (local venv; not on the runtime). Converts the newest .xplane.pb to
trace-viewer events and prints:
  - TPU busy fraction over the trace window, and the gaps between XLA module executions (the chip
    idle while the host prepares/dispatches the next call)
  - per XLA module (jit name): count, total, mean
  - top XLA ops on the TPU by total time, and by op family (fusion, convolution/dot, custom-call
    = Pallas kernels such as paged attention, copy/transfer, sampling ops ...)
  - top host-thread events (Python / dispatch / scheduler) by total time
"""
import collections
import glob
import json
import os
import re
import sys

from xprof.convert import raw_to_tool_data

root = sys.argv[1]; top = int(sys.argv[2]) if len(sys.argv) > 2 else 25
paths = sorted(glob.glob(os.path.join(root, "**", "*.xplane.pb"), recursive=True), key=os.path.getmtime)
if not paths:
  sys.exit(f"no .xplane.pb under {root}")
path = paths[-1]
data, _ = raw_to_tool_data.xspace_to_tool_data([path], "trace_viewer", {})
if isinstance(data, bytes):
  data = data.decode()
tr = json.loads(data)
ev = tr["traceEvents"] if isinstance(tr, dict) else tr
pname, tname = {}, {}
for e in ev:
  if e.get("ph") == "M" and e.get("name") == "process_name":
    pname[e["pid"]] = e["args"]["name"]
  if e.get("ph") == "M" and e.get("name") == "thread_name":
    tname[(e["pid"], e["tid"])] = e["args"]["name"]
X = [e for e in ev if e.get("ph") == "X" and "dur" in e]
tpu = [p for p, n in pname.items() if "TPU:0" in n or n.startswith("/device:TPU")]
print("trace", path, "| processes:", sorted(set(pname.values()))[:12])
if not tpu:
  sys.exit("no TPU process in trace")
tpid = tpu[0]
threads = {t: n for (p, t), n in tname.items() if p == tpid}
print("TPU threads:", sorted(set(threads.values())))
def on(thread_pat):
  ts = {t for t, n in threads.items() if re.search(thread_pat, n)}
  return sorted((e for e in X if e["pid"] == tpid and e["tid"] in ts), key=lambda e: e["ts"])
mods = on(r"XLA Modules")
ops = on(r"XLA Ops")
if mods:
  t0, t1 = mods[0]["ts"], max(e["ts"] + e["dur"] for e in mods)
  busy = sum(e["dur"] for e in mods)
  gaps = [b["ts"] - (a["ts"] + a["dur"]) for a, b in zip(mods, mods[1:])]
  gaps = sorted(g for g in gaps if g > 0)
  q = lambda p: gaps[min(len(gaps) - 1, int(p * len(gaps)))] if gaps else 0
  print(f"\nwindow {(t1 - t0) / 1e3:.1f} ms, {len(mods)} module runs, TPU busy {busy / (t1 - t0):.1%}; "
        f"gaps between runs: n={len(gaps)} sum={sum(gaps) / 1e3:.1f} ms p50={q(.5) / 1e3:.2f} ms "
        f"p90={q(.9) / 1e3:.2f} ms max={q(1) / 1e3:.2f} ms")
  by = collections.defaultdict(list)
  for e in mods:
    by[e["name"]].append(e["dur"])
  print("\nXLA modules (count, total ms, mean ms):")
  for n, d in sorted(by.items(), key=lambda kv: -sum(kv[1]))[:top]:
    print(f"  {len(d):5d} {sum(d) / 1e3:9.1f} {sum(d) / len(d) / 1e3:8.3f}  {n[:110]}")
if ops:
  tot = sum(e["dur"] for e in ops)
  by = collections.defaultdict(float); fam = collections.defaultdict(float)
  for e in ops:
    by[e["name"]] += e["dur"]
    n = e["name"].lower()
    f = ("custom-call/pallas" if "custom" in n or "pallas" in n or "ragged" in n or "paged" in n
         else "dot/conv" if "convolution" in n or "dot" in n or "einsum" in n
         else "copy/transfer" if "copy" in n or "transfer" in n or "dynamic-update" in n
         else "fusion" if "fusion" in n else re.sub(r"[.\d]+$", "", n.split(".")[0])[:30])
    fam[f] += e["dur"]
  print(f"\nXLA ops: {tot / 1e3:.1f} ms total. By family:")
  for f, d in sorted(fam.items(), key=lambda kv: -kv[1])[:12]:
    print(f"  {d / 1e3:9.1f} ms {d / tot:6.1%}  {f}")
  print("Top ops:")
  for n, d in sorted(by.items(), key=lambda kv: -kv[1])[:top]:
    print(f"  {d / 1e3:9.1f} ms {d / tot:6.1%}  {n[:100]}")
host = collections.defaultdict(float)
for e in X:
  if e["pid"] != tpid and "host" in pname.get(e["pid"], "").lower():
    host[(tname.get((e["pid"], e["tid"]), "?")[:24], e["name"][:70])] += e["dur"]
print("\nTop host events (thread, name, total ms):")
for (t, n), d in sorted(host.items(), key=lambda kv: -kv[1])[:top]:
  print(f"  {d / 1e3:9.1f}  {t:24s} {n}")
