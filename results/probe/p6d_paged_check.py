"""P6d: is vanilla_v2's paged forward right for Gemma 4 E2B on TPU? Greedy (top_k 1) first tokens
for one chat prompt from (ref) Tunix's legacy sampler, (v2) vanilla_v2 with the Tokamax kernel,
(v2jax) vanilla_v2 with Tunix's pure-JAX paged attention instead of the kernel.
usage: python p6d_paged_check.py {ref|v2|v2jax}
env: TOPK (1), TEMP (1.0), LONG (0: the P6 Plane Strike prompt instead), MAXLEN (1024), N (1 prompt),
     SEQS (4), BATCHED (512), CHUNK (256), UTIL (0.75)"""
import functools, json, os, sys, time
import jax, jax.numpy as jnp, huggingface_hub, transformers
from tunix.models.gemma4 import model as model_lib, params_safetensors as params_lib
from tunix.rl.rollout import base_rollout

mode = sys.argv[1]
mid = "google/gemma-4-E2B-it"
mesh = jax.make_mesh((1, 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)
cfg = model_lib.ModelConfig.gemma4_e2b()
cfg.use_flash_attention = mode == "ref"; cfg.flash_attention_block_size = 256
cfg.use_sliding_window_kv_cache = False; cfg.dtype = jnp.bfloat16
model = params_lib.create_model_from_safe_tensors(huggingface_hub.snapshot_download(mid), cfg, mesh, dtype=jnp.bfloat16)
tok = transformers.AutoTokenizer.from_pretrained(mid)
text = ("Name three colors of the rainbow, then explain why the sky is blue in two sentences." if not int(os.environ.get("LONG", 0))
        else "You are playing Plane Strike on a 6x6 board (A1..F6). " * 12 + "Think, then name one cell to strike.")
msgs = [{"role": "user", "content": text}]
L = int(os.environ.get("MAXLEN", 1024))
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
rc = base_rollout.RolloutConfig(max_prompt_length=512, max_tokens_to_generate=24, kv_cache_size=L,
                                temperature=float(os.environ.get("TEMP", 1.0)), top_p=1.0, top_k=int(os.environ.get("TOPK", 1)), eos_tokens=[tok.eos_token_id],
                                rollout_vanilla_v2_hbm_utilization=float(os.environ.get("UTIL", 0.75)),
                                rollout_vanilla_v2_max_num_seqs=int(os.environ.get("SEQS", 4)),
                                rollout_vanilla_v2_max_num_batched_tokens=int(os.environ.get("BATCHED", 512)),
                                rollout_vanilla_v2_chunked_prefill_length=int(os.environ.get("CHUNK", 256)))
N = int(os.environ.get("N", 1))
t = time.time()
with mesh:
  if mode == "ref":
    from tunix.rl.rollout import vanilla_rollout
    ro = vanilla_rollout.VanillaRollout(model, tok, cache_config_or_size=base_rollout.CacheConfig(
        cache_size=L, num_layers=cfg.num_layers, num_kv_heads=cfg.num_kv_heads, head_dim=cfg.head_dim))
  else:
    if mode == "v2jax":
      from tunix.models import paged_attention as pa
      orig = pa._paged_attention
      pa._paged_attention = functools.partial(lambda *a, backend=None, **k: orig(*a, backend="jax", **k))
    from tunix.experimental.rollout import vanilla_rollout as v2
    ro = v2.VanillaRollout(model, tok, rc, mesh, L)
  res = ro.generate([prompt] * N, rc)
toks = [int(v) for v in res.tokens[0][:24]]
same = sum(1 for x in res.tokens if [int(v) for v in x[:24]] == toks)
print("RESULT", json.dumps({"mode": mode, "env": {k: os.environ.get(k) for k in ("TOPK", "TEMP", "LONG", "MAXLEN", "N", "SEQS", "BATCHED", "CHUNK", "UTIL")}, "s": round(time.time() - t, 1), "n": N, "rows_equal_row0": same,
                            "lens": [len(x) for x in res.tokens][:8], "tokens": toks,
                            "text": tok.decode(toks)}), flush=True)
os._exit(0)
