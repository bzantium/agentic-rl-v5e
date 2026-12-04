"""M3: Tokamax ragged paged attention alone, at Gemma 4 E2B decode shapes (analysis/decode_overhead.md
section 8). Called through Tunix's `paged_attention.paged_attention`, the same entry the model uses.

Layers: sliding (head_dim 256, window 512) and global (head_dim 512); 8 query heads, 1 KV head.
For page size 16 / 64 / 128 (page table width = ceil(12,304 / page): 769 / 193 / 97) and table rows
64 / 32 (= max_num_seqs), three cases:
  decode   32 sequences decoding 1 token at a KV length of 3,300 (distribution [32, 32, 32])
  one      1 sequence, 1 token, a 1-page KV length (prices the fixed per-call cost)
  empty    no active sequence (distribution [0, 0, 0]): the empty MIXED call of every decode
           forward (fix 3)
Each case runs N calls inside one jitted fori_loop (KV pool carried and donated, as in the decode
loop); time per call = (t(N_hi) - t(N_lo)) / (N_hi - N_lo), best of REPS. One JSON line per case.

usage: python m3_rpa_bench.py [--cpu]      (--cpu: tiny shapes through the pure-JAX path, a test)
env: PAGES (16,64,128), ROWS (64,32), CTX (3300), NSEQ (32), REPS (3), NLO (10), NHI (60)
"""
import functools, json, math, os, sys, time
import numpy as np
import jax, jax.numpy as jnp
from tunix.models import paged_attention as pa

CPU = "--cpu" in sys.argv
MAX_LEN = 12304  # kv_cache_size of the runs: 12,304 tokens = 769 pages of 16
CACHE = "c"
envl = lambda k, d: [int(x) for x in os.environ.get(k, d).split(",")]
PAGES, ROWS = envl("PAGES", "16,64,128"), envl("ROWS", "64,32")
CTX, NSEQ = int(os.environ.get("CTX", 3300)), int(os.environ.get("NSEQ", 32))
REPS, NLO, NHI = int(os.environ.get("REPS", 3)), int(os.environ.get("NLO", 10)), int(os.environ.get("NHI", 60))
if CPU:
  PAGES, ROWS, CTX, NSEQ, REPS, NLO, NHI, MAX_LEN = [16, 64], [4], 100, 2, 1, 1, 3, 256
LAYERS = {"sliding": dict(head_dim=256, window=512), "global": dict(head_dim=512, window=None)}
mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("tp",))


def inputs(rows, page, kv_lens, head_dim, seed=0):
  """Decode-only batch: kv_lens[i] > 0 rows are active (1 query token each), the rest padding."""
  pps = math.ceil(MAX_LEN / page)
  need = [math.ceil(n / page) for n in kv_lens]
  pool = sum(need) + 8
  rng = np.random.default_rng(seed)
  free = rng.permutation(pool)
  table = np.full((rows, pps), -1, np.int32)
  for r, n in enumerate(need):
    table[r, :n], free = free[:n], free[n:]
  active = sum(1 for n in kv_lens if n > 0)
  lens = np.zeros(rows, np.int32); lens[:len(kv_lens)] = kv_lens
  qlens = (lens > 0).astype(np.int32)
  rnd = lambda *s: jnp.asarray(rng.normal(size=s) * 0.1, jnp.bfloat16)
  md = pa.PagedAttnMetadata(
      page_indices={CACHE: jnp.asarray(table)}, kv_lens=jnp.asarray(lens),
      query_lens=jnp.asarray(qlens), distribution=jnp.asarray([[active, active, active]], jnp.int32),
      decode_only=True)
  q, k, v = rnd(rows, 8, head_dim), rnd(rows, 1, head_dim), rnd(rows, 1, head_dim)
  cache = rnd(pool, page, 1, 2, head_dim)  # [pages, page, 2*kv_heads // packing, packing, hd]
  return q, k, v, cache, md, pool, pps


def bench(layer, page, rows, case):
  hd, win = LAYERS[layer]["head_dim"], LAYERS[layer]["window"]
  kv_lens = {"decode": [CTX] * NSEQ, "one": [page], "empty": []}[case]
  q, k, v, cache, md, pool, pps = inputs(rows, page, kv_lens, hd)

  def body(_, carry):
    c, acc = carry
    out, c = pa.paged_attention(q, k, v, c, md, cache_name=CACHE, mesh=mesh, decode_only=True,
                                sm_scale=1.0, sliding_window=win)
    return c, acc + out[0, 0, 0].astype(jnp.float32)

  @functools.partial(jax.jit, donate_argnums=0)
  def run_lo(c):
    return jax.lax.fori_loop(0, NLO, body, (c, jnp.float32(0)))

  @functools.partial(jax.jit, donate_argnums=0)
  def run_hi(c):
    return jax.lax.fori_loop(0, NHI, body, (c, jnp.float32(0)))

  def timed(fn, c):
    best = 1e9
    for _ in range(2):  # compile, and a second trace if the carried cache's layout changed
      c, a = fn(c); a.block_until_ready()
    for _ in range(REPS):
      t = time.perf_counter(); c, a = fn(c); a.block_until_ready(); best = min(best, time.perf_counter() - t)
    return best, c

  t_lo, cache = timed(run_lo, cache)
  t_hi, cache = timed(run_hi, cache)
  per_call_us = (t_hi - t_lo) / (NHI - NLO) * 1e6
  rec = {"layer": layer, "head_dim": hd, "window": win, "page": page, "rows": rows, "pages_per_seq": pps,
         "case": case, "active": len(kv_lens), "ctx": kv_lens[0] if kv_lens else 0, "pool_pages": pool,
         "per_call_us": round(per_call_us, 2), "t_lo_s": round(t_lo, 5), "t_hi_s": round(t_hi, 5),
         "n_lo": NLO, "n_hi": NHI, "backend": jax.default_backend()}
  if case == "decode":  # bytes the kernel must read: KV of the active sequences (512-token blocks)
    blk = 512
    toks = [min(n, (win or n) + blk - 1) if win else n for n in kv_lens]
    toks = [math.ceil(t / blk) * blk for t in toks]
    rec["kv_bytes"] = int(sum(toks) * 2 * hd * 2)
    rec["GBps"] = round(rec["kv_bytes"] / (per_call_us * 1e-6) / 1e9, 1) if per_call_us > 0 else None
  print("M3", json.dumps(rec), flush=True)
  return rec


if __name__ == "__main__":
  print("M3 env", json.dumps({"jax": jax.__version__, "devices": str(jax.devices()), "cpu_test": CPU}), flush=True)
  for layer in LAYERS:
    for page in PAGES:
      for rows in ROWS:
        for case in ("decode", "one", "empty"):
          try:
            bench(layer, page, rows, case)
          except Exception as e:  # pylint: disable=broad-except
            print("M3", json.dumps({"layer": layer, "page": page, "rows": rows, "case": case,
                                    "error": f"{type(e).__name__}: {e}"[:400]}), flush=True)
  print("M3 done", flush=True)
