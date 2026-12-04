"""Why a vanilla_v2 decode forward costs 11-17 ms on one v5e chip: the numbers behind
analysis/decode_overhead.md, from local files only (no chip).

usage:
  python3 analysis/decode_overhead.py calls RUN_DIR [RUN_DIR ...]
      per-call fit  wall = latency + ms_per_token * gen_tokens  by calls-in-flight band (warm steps)
  python3 analysis/decode_overhead.py floor
      HBM floor per forward with all 35 attention layers counted (KV-shared layers re-read the
      lender's cache) and the RPA kernel's 512-token block granularity
  python3 analysis/decode_overhead.py hlo CACHE_ENTRY [CACHE_ENTRY ...]
      op census of a compiled executable from the persistent JAX cache (zlib-compressed TPU
      executable; the optimized HloModuleProto inside is walked in protobuf wire format, no deps)
"""
import collections
import json
import re
import statistics as st
import sys
import zlib

HBM_BW = 819e9
W_DEC = 3.764e9 + 0.805e9 + 0.028e9  # decoder layers + tied embedding (LM head) + PLE projection, bytes
# Gemma 4 E2B: 35 layers, every 5th global. Layers 15-34 share KV with a lender but run attention
# over it, so 7 global (1 KV head x 512) and 28 sliding (1 KV head x 256, window 512) attention reads.
GLOBAL_LAYERS, SLIDING_LAYERS, OWN_GLOBAL, OWN_SLIDING = 7, 28, 3, 12
B_GLOBAL, B_SLIDING = 2 * 512 * 2, 2 * 256 * 2  # K+V bytes per token per layer
WINDOW, BKV = 512, 512


def kv_bytes(ctx, layers_g=GLOBAL_LAYERS, layers_s=SLIDING_LAYERS, blocks=True):
  """KV bytes one sequence's decode step reads."""
  if blocks:  # global rounds up to a 512 block; sliding starts at the block holding p-511
    g = layers_g * (ctx + BKV // 2) * B_GLOBAL
    s = layers_s * (WINDOW + BKV // 2) * B_SLIDING
  else:
    g = layers_g * ctx * B_GLOBAL
    s = layers_s * min(ctx, WINDOW) * B_SLIDING
  return g + s


def floor():
  print("| case | seqs | ctx | KV GB (15 layers, as step_breakdown) | KV GB (35 layers, exact) |"
        " KV GB (35 layers, 512 blocks) | floor ms (weights + KV, 35 layers, blocks) |")
  print("|---|---|---|---|---|---|---|")
  for name, n, ctx in [("E3a >= 28 in flight", 30, 3316), ("E3a <= 8 in flight", 5, 5745),
                       ("P6 c24 (EOS ignored)", 24, 1500), ("P6 c64", 64, 1500)]:
    a = n * kv_bytes(ctx, OWN_GLOBAL, OWN_SLIDING, blocks=False)
    b = n * kv_bytes(ctx, blocks=False)
    c = n * kv_bytes(ctx)
    print(f"| {name} | {n} | {ctx} | {a / 1e9:.2f} | {b / 1e9:.2f} | {c / 1e9:.2f} |"
          f" {(W_DEC + c) / HBM_BW * 1e3:.1f} (weights {W_DEC / HBM_BW * 1e3:.2f}) |")


def fit(pts):
  if len(pts) < 30:
    return None
  mx = st.mean(x for x, _ in pts); my = st.mean(y for _, y in pts)
  b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
  return my - b * mx, b


def calls(run_dirs):
  print("| run | band (calls in flight) | n calls | ms per token (slope) | latency per turn s (intercept) |")
  print("|---|---|---|---|---|")
  for d in run_dirs:
    cs = [json.loads(l) for l in open(f"{d}/gen_calls.jsonl")]
    ends = [json.loads(l)["s"] for l in open(f"{d}/events.jsonl") if '"step_end"' in l]
    if len(ends) < 2:
      continue
    warm = [c for c in cs if ends[0] <= c["t0"] < ends[-1] and c["gen_tokens"] >= 8]
    for lo, hi in [(40, 56), (28, 40), (16, 28), (9, 16), (1, 9)]:
      pts = [(c["gen_tokens"], c["t1"] - c["t0"]) for c in warm
             if lo <= min(c["inflight0"], c["inflight1"]) and max(c["inflight0"], c["inflight1"]) < hi]
      r = fit(pts)
      if r:
        print(f"| {d.rstrip('/').split('/')[-1]} | {lo}-{hi - 1} | {len(pts)} | {r[1] * 1e3:.1f} | {r[0]:.2f} |")


# ---- HLO census ----
def _varint(b, i):
  r = s = 0
  while True:
    c = b[i]; i += 1; r |= (c & 0x7F) << s; s += 7
    if c < 0x80:
      return r, i


def _fields(b, s, e):
  i = s
  while i < e:
    key, i = _varint(b, i); fn, wt = key >> 3, key & 7
    if wt == 0:
      v, i = _varint(b, i)
    elif wt == 2:
      ln, i = _varint(b, i); v = (i, i + ln); i += ln
    elif wt == 1:
      v = b[i:i + 8]; i += 8
    elif wt == 5:
      v = b[i:i + 4]; i += 4
    else:
      raise ValueError(wt)
    yield fn, wt, v


_DT = {1: "pred", 4: "s32", 8: "u32", 11: "f32", 16: "bf16"}


def _shape(b, r):
  et, dims, tup = None, [], []
  for fn, wt, v in _fields(b, *r):
    if fn == 2 and wt == 0:
      et = v
    elif fn == 3 and wt == 2:
      j = v[0]
      while j < v[1]:
        x, j = _varint(b, j); dims.append(x)
    elif fn == 4 and wt == 2:
      tup.append(_shape(b, v))
  return "(" + ", ".join(tup) + ")" if tup else f"{_DT.get(et, et)}[{','.join(map(str, dims))}]"


def _module(b, name):
  """The first (optimized) HloModuleProto named `name`: HloModuleProto{name=1, computations=3}."""
  m = re.search(b"\n" + bytes([len(name)]) + name.encode() + b"\x12", b)
  start = m.start()
  for back in range(2, 12):  # the enclosing length-delimited field ends right before `start`
    try:
      key, i = _varint(b, start - back)
      ln, i = _varint(b, i)
      if key & 7 == 2 and i == start:
        break
    except IndexError:
      continue
  comps = []
  for fn, wt, v in _fields(b, start, start + ln):
    if fn != 3 or wt != 2:
      continue
    c = {"ins": []}
    for f2, w2, v2 in _fields(b, *v):
      if f2 == 1 and w2 == 2:
        c["name"] = b[v2[0]:v2[1]].decode()
      elif f2 == 5 and w2 == 0:
        c["id"] = v2
      elif f2 == 2 and w2 == 2:
        d = {"called": []}
        for f3, w3, v3 in _fields(b, *v2):
          if f3 == 1 and w3 == 2:
            d["name"] = b[v3[0]:v3[1]].decode()
          elif f3 == 2 and w3 == 2:
            d["op"] = b[v3[0]:v3[1]].decode()
          elif f3 == 3 and w3 == 2:
            d["shape"] = _shape(b, v3)
          elif f3 == 38:
            if w3 == 2:
              j = v3[0]
              while j < v3[1]:
                x, j = _varint(b, j); d["called"].append(x)
            else:
              d["called"].append(v3)
        c["ins"].append(d)
    comps.append(c)
  return comps


def hlo(paths):
  trivial = {"parameter", "get-tuple-element", "bitcast", "constant", "tuple", "copy-done", "async-done"}
  for p in paths:
    b = zlib.decompress(open(p, "rb").read())
    name = "jit__decode_loop_fn" if "decode_loop" in p else "jit__model_step_fn"
    comps = _module(b, name)
    byid = {c.get("id"): c for c in comps}
    body = max(comps, key=lambda c: len(c["ins"]))  # the scan body (decode loop) or main (model step)
    ops = collections.Counter(i["op"] for i in body["ins"] if i["op"] not in trivial)
    cc = collections.Counter(i["name"].rsplit(".", 1)[0] for i in body["ins"] if i["op"] == "custom-call")
    dots = sum(1 for i in body["ins"] if i["op"] == "fusion" and i["called"] and
               any(x["op"] == "convolution" for x in byid.get(i["called"][0], {"ins": []})["ins"]))
    kv = sorted({i["shape"] for i in body["ins"] if i["op"] == "custom-call" and "RPA" in i["name"]})
    kv_copies = [i["name"] for i in body["ins"] if i["op"] in ("copy", "fusion")
                 and re.search(r"\[\d{5},16,", i.get("shape", ""))]
    vocab = collections.Counter((i["op"], i["shape"]) for i in body["ins"]
                                if re.search(r"262144\]|1024,256\]", i.get("shape", "")))
    print(f"== {p.split('/')[-1][:60]} ({body['name'][:40]}, {len(body['ins'])} instructions)")
    print("  ops:", dict(ops.most_common(12)))
    print("  custom calls:", dict(cc))
    print(f"  fusions containing a dot: {dots}; RPA outputs: {kv}")
    print(f"  copies/fusions producing a KV-pool-sized array: {len(kv_copies)}")
    print("  vocab-sized results:", dict(vocab))


if __name__ == "__main__":
  cmd, rest = sys.argv[1], sys.argv[2:]
  {"calls": calls, "floor": lambda _: floor(), "hlo": hlo}[cmd](rest)
