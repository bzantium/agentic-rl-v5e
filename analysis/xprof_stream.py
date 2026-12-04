"""xprof_decode.py's summary, stream-parsed from a trace.json.gz (no xplane, bounded memory).

usage: python analysis/xprof_stream.py <run_dir>/xprof [top_n]
Reads the newest *.trace.json.gz one event at a time (json raw_decode over a sliding buffer), keeps
only aggregates plus (ts, dur, name) of TPU module runs, and prints the same sections as
xprof_decode.py: TPU busy fraction and gaps between module runs, XLA modules, op families, top ops,
top host events. For local use where the unzipped trace (1 GB+) does not fit in memory.
"""
import collections
import glob
import gzip
import json
import os
import re
import sys

root = sys.argv[1]; top = int(sys.argv[2]) if len(sys.argv) > 2 else 25
paths = sorted(glob.glob(os.path.join(root, "**", "*.trace.json.gz"), recursive=True), key=os.path.getmtime)
if not paths:
  sys.exit(f"no .trace.json.gz under {root}")
path = paths[-1]


def events(f, chunk=1 << 20):
  dec = json.JSONDecoder(); buf = ""
  while '"traceEvents":[' not in buf:
    s = f.read(chunk)
    if not s:
      return
    buf += s
  buf = buf[buf.index('"traceEvents":[') + len('"traceEvents":['):]
  eof = False
  while True:
    buf = buf.lstrip(" \n\r\t,")
    if buf.startswith("]"):
      return
    try:
      obj, end = dec.raw_decode(buf)
    except json.JSONDecodeError:
      if eof:
        return
      s = f.read(chunk); eof = not s; buf += s
      continue
    yield obj
    buf = buf[end:]
    if len(buf) < chunk and not eof:
      s = f.read(chunk); eof = not s; buf += s


pname, tname = {}, {}
mods = []                                   # (ts, dur, name) on the TPU "XLA Modules" thread
ops_by = collections.defaultdict(float)
host_by = collections.defaultdict(float)
pending_host = collections.defaultdict(float)  # (pid, tid, name) -> dur, resolved at the end
n_ev = 0
with gzip.open(path, "rt") as f:
  for e in events(f):
    n_ev += 1
    ph = e.get("ph")
    if ph == "M":
      if e.get("name") == "process_name":
        pname[e["pid"]] = e["args"]["name"]
      elif e.get("name") == "thread_name":
        tname[(e["pid"], e["tid"])] = e["args"]["name"]
      continue
    if ph != "X" or "dur" not in e:
      continue
    pid, tid = e["pid"], e.get("tid")
    pn = pname.get(pid, ""); tn = tname.get((pid, tid), "")
    if pn.startswith("/device:TPU") or "TPU:0" in pn:
      if "XLA Modules" in tn:
        mods.append((e["ts"], e["dur"], e["name"]))
      elif re.search(r"^XLA Ops", tn):
        ops_by[e["name"]] += e["dur"]
    else:
      pending_host[(pid, tid, e["name"][:70])] += e["dur"]

print("trace", path, f"| {n_ev} events | processes:", sorted(set(pname.values()))[:12])
mods.sort()
if mods:
  t0, t1 = mods[0][0], max(ts + d for ts, d, _ in mods)
  busy = sum(d for _, d, _ in mods)
  gaps = sorted(g for g in (b[0] - (a[0] + a[1]) for a, b in zip(mods, mods[1:])) if g > 0)
  q = lambda p: gaps[min(len(gaps) - 1, int(p * len(gaps)))] if gaps else 0
  print(f"\nwindow {(t1 - t0) / 1e3:.1f} ms, {len(mods)} module runs, TPU busy {busy / (t1 - t0):.1%}; "
        f"gaps between runs: n={len(gaps)} sum={sum(gaps) / 1e3:.1f} ms p50={q(.5) / 1e3:.2f} ms "
        f"p90={q(.9) / 1e3:.2f} ms max={q(1) / 1e3:.2f} ms")
  by = collections.defaultdict(list)
  for _, d, n in mods:
    by[n].append(d)
  print("\nXLA modules (count, total ms, mean ms):")
  for n, d in sorted(by.items(), key=lambda kv: -sum(kv[1]))[:top]:
    print(f"  {len(d):5d} {sum(d) / 1e3:9.1f} {sum(d) / len(d) / 1e3:8.3f}  {n[:110]}")
else:
  print("no TPU module runs in trace")
if ops_by:
  tot = sum(ops_by.values()); fam = collections.defaultdict(float)
  for name, d in ops_by.items():
    n = name.lower()
    f = ("custom-call/pallas" if "custom" in n or "pallas" in n or "ragged" in n or "paged" in n
         else "dot/conv" if "convolution" in n or "dot" in n or "einsum" in n
         else "copy/transfer" if "copy" in n or "transfer" in n or "dynamic-update" in n
         else "fusion" if "fusion" in n else re.sub(r"[.\d]+$", "", n.split(".")[0])[:30])
    fam[f] += d
  print(f"\nXLA ops: {tot / 1e3:.1f} ms total. By family:")
  for f, d in sorted(fam.items(), key=lambda kv: -kv[1])[:12]:
    print(f"  {d / 1e3:9.1f} ms {d / tot:6.1%}  {f}")
  print("Top ops:")
  for n, d in sorted(ops_by.items(), key=lambda kv: -kv[1])[:top]:
    print(f"  {d / 1e3:9.1f} ms {d / tot:6.1%}  {n[:100]}")
for (pid, tid, n), d in pending_host.items():
  if "host" in pname.get(pid, "").lower():
    host_by[(tname.get((pid, tid), "?")[:24], n)] += d
print("\nTop host events (thread, name, total ms):")
for (t, n), d in sorted(host_by.items(), key=lambda kv: -kv[1])[:top]:
  print(f"  {d / 1e3:9.1f}  {t:24s} {n}")
