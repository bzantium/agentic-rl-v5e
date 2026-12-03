"""U9 repro (TPU): Tokamax ragged_paged_attention raises on an autotuning cache miss when
`out_dtype` is a numpy dtype. Tunix's vanilla_v2 engine passed `out_dtype=queries.dtype`, so every
Gemma 4 step on TPU v5e failed (U8). Shapes are Gemma 4 E2B's (8 q heads, 1 kv head, head_dim 256).
usage: python tokamax_rpa_out_dtype_cache_miss.py      (on a TPU host)"""
import jax, jax.numpy as jnp, numpy as np
from tokamax import ops

T, S, P, PS = 64, 4, 16, 16  # tokens, seqs, pages per seq, page size
q = jnp.zeros((T, 8, 256), jnp.bfloat16)
k = v = jnp.zeros((T, 1, 256), jnp.bfloat16)
cache = jnp.zeros((S * P + 1, PS, 1, 2, 256), jnp.bfloat16)
kv_lens = jnp.full((S,), T // S, jnp.int32)
page_indices = jnp.arange(S * P, dtype=jnp.int32)
cu_q_lens = jnp.arange(0, T + 1, T // S, dtype=jnp.int32)
distribution = jnp.array([0, 0, S], jnp.int32)
args = (q, k, v, cache, kv_lens, page_indices, cu_q_lens, distribution)
kw = dict(use_causal_mask=True, sm_scale=1.0, implementation="mosaic_tpu")
print("device:", jax.devices()[0].device_kind)
out, _ = ops.ragged_paged_attention(*args, out_dtype=None, **kw)
print("out_dtype=None: ok", out.dtype)
try:
  ops.ragged_paged_attention(*args, out_dtype=q.dtype, **kw)
  print("out_dtype=q.dtype: ok (cache hit, or fixed)")
except Exception as e:  # PydanticSerializationError on a cache miss
  print("out_dtype=q.dtype:", type(e).__name__, str(e)[:120])
