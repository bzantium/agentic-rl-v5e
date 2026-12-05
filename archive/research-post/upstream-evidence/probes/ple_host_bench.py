"""PLE on host: what a per-layer-embedding lookup costs when the table is not on the chip.

Gemma 4 E2B's per-layer embedding table is [262144, 35 * 256] bf16 = 4.38 GiB and is only read
by row (one row per token). Three ways to get n rows onto the chip, timed for n tokens:
  device   table on the chip, x = table[idx] inside jit (today's layout; the baseline)
  inject   table in pinned host memory, rows copied inside jit: a loop of dynamic_slice on the
           host array + a transfer of each row to device memory (works inside the engine's
           fused decode loop, where the next tokens exist only on the chip)
  host_gather  table in pinned host memory, one gather run on the host inside jit
           (compute_on("device_host")) and the rows moved to device memory: one host op and one
           transfer per call instead of one per row
  numpy    table in host RAM as numpy, rows gathered by numpy and sent with device_put (needs the
           token ids on the host first: prefill and training, not the fused decode loop)
Prints one JSON line per (method, n) with the median of 20 calls, and writes them to argv[1].
"""
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

V, D = 262144, 35 * 256
OUT = sys.argv[1] if len(sys.argv) > 1 else "/content/rl/runs/ple_host_bench.jsonl"
NS = (8, 64, 512, 2048, 12544)
dev = jax.devices()[0]
mesh = jax.sharding.Mesh(np.array([dev]), ("x",))
rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
host_sh = rep.with_memory_kind("pinned_host")
res = []


def timeit(fn, *a):
  out = fn(*a); jax.block_until_ready(out)
  ts = []
  for _ in range(20):
    t = time.perf_counter(); jax.block_until_ready(fn(*a)); ts.append(time.perf_counter() - t)
  return float(np.median(ts)), out


def log(**k):
  print(json.dumps(k), flush=True); res.append(k)


rng = np.random.default_rng(0)
# random finite bf16 values (bit patterns of numbers in [2^-7, 2^5)), built without a float32 copy
table_np = rng.integers(0x3C00, 0x4200, size=(V, D), dtype=np.uint16).view(jnp.bfloat16)  # 4.38 GiB
log(event="table_ready", gib=round(table_np.nbytes / 2**30, 2), jax=jax.__version__)

# device baseline
table_dev = jax.device_put(table_np, rep)
gather_dev = jax.jit(lambda t, i: t[i])
ref = {}
for n in NS:
  idx = jnp.asarray(rng.integers(0, V, n), jnp.int32)
  s, out = timeit(gather_dev, table_dev, idx)
  ref[n] = (np.asarray(idx), np.asarray(out))
  log(method="device", n=n, ms=round(s * 1e3, 3))
table_dev.delete()

# inject: pinned host table, per-row dynamic_slice + transfer inside jit. A single bf16 row cannot
# be sliced on the TPU host side ("sublane slicing size must be multiple of element packing
# factor"), so the table is viewed as uint32 pairs and the rows are bitcast back on the device.
table_u32 = table_np.view(np.uint32)  # [V, D/2]
table_host = jax.device_put(table_u32, host_sh)


def gather_inject(t, idx):
  n = idx.shape[0]

  def body(k, acc):
    row = jax.lax.dynamic_slice_in_dim(t, idx[k], 1, axis=0)
    row = jax.device_put(row, rep.with_memory_kind("device"))
    return jax.lax.dynamic_update_slice_in_dim(acc, row, k, axis=0)
  out = jax.lax.fori_loop(0, n, body, jnp.zeros((n, D // 2), t.dtype))
  return jax.lax.bitcast_convert_type(out, jnp.bfloat16).reshape(n, D)


try:
  f = jax.jit(gather_inject, in_shardings=(host_sh, rep), out_shardings=rep)
  for n in NS:
    idx_np, want = ref[n]
    s, out = timeit(f, table_host, jnp.asarray(idx_np))
    ok = bool(np.array_equal(np.asarray(out), want))
    log(method="inject", n=n, ms=round(s * 1e3, 3), exact=ok)
except Exception as e:  # pylint: disable=broad-except
  log(method="inject", error=f"{type(e).__name__}: {str(e)[:600]}")

# host_gather: one gather on the host inside jit, then one transfer of all rows. jax 0.11 takes
# compute_on as a function wrapper with the output memory space spelled out.
try:
  from jax.experimental.compute_on import compute_on

  def host_take(t, idx):
    return jnp.take(t, idx, axis=0)

  def gather_host(t, idx):
    rows = compute_on(host_take, compute_type="device_host",
                      out_memory_spaces=jax.memory.Space.Host)(t, idx)
    rows = jax.device_put(rows, rep.with_memory_kind("device"))
    return jax.lax.bitcast_convert_type(rows, jnp.bfloat16).reshape(idx.shape[0], D)

  f = jax.jit(gather_host, in_shardings=(host_sh, rep.with_memory_kind("pinned_host")),
              out_shardings=rep)
  for n in NS:
    idx_np, want = ref[n]
    idx_h = jax.device_put(jnp.asarray(idx_np), rep.with_memory_kind("pinned_host"))
    s, out = timeit(f, table_host, idx_h)
    ok = bool(np.array_equal(np.asarray(out), want))
    log(method="host_gather", n=n, ms=round(s * 1e3, 3), exact=ok)
  # the same with the token ids on the device (as in the decode loop)
  f2 = jax.jit(lambda t, i: gather_host(t, jax.device_put(i, rep.with_memory_kind("pinned_host"))),
               in_shardings=(host_sh, rep), out_shardings=rep)
  for n in NS:
    idx_np, want = ref[n]
    s, out = timeit(f2, table_host, jnp.asarray(idx_np))
    ok = bool(np.array_equal(np.asarray(out), want))
    log(method="host_gather_dev_ids", n=n, ms=round(s * 1e3, 3), exact=ok)
except Exception as e:  # pylint: disable=broad-except
  log(method="host_gather", error=f"{type(e).__name__}: {str(e)[:600]}")
del table_host

# numpy gather on host + device_put of the rows
for n in NS:
  idx_np, want = ref[n]
  fn = lambda i: jax.device_put(np.take(table_np, i, axis=0), rep)
  s, out = timeit(fn, idx_np)
  log(method="numpy", n=n, ms=round(s * 1e3, 3), exact=bool(np.array_equal(np.asarray(out), want)))

with open(OUT, "w") as fh:
  for r in res:
    fh.write(json.dumps(r) + "\n")
