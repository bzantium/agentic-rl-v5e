"""M2: vanilla_v2 engine alone (Gemma 4 E2B bf16 + LoRA r16 applied, as in the runs), decode time per
forward for KV page size x max_num_seqs, without RL noise (analysis/decode_overhead.md section 8).

One engine per process (page size and max_num_seqs are compile-time). Fixed 5 GiB KV pool and a
12,544-token kv_cache_size as in E3a'. Each request: a distinct random ~3,300-token prompt (no
prefix-cache hits), EOS hidden, so every request decodes exactly G tokens. For each number of
concurrent requests (SEQS), G = 256 and G = 1,024 are timed (REPS each, best kept), and
  ms per forward = (t(1024) - t(256)) / 768
which cancels the prefill and the request start/finish costs. One JSON line per (seqs, G, rep).

usage: python m2_engine_bench.py <page_size> <max_num_seqs>
env: SEQS (4,16,32), CTX (3300), GLO (256), GHI (1024), REPS (2), NSTEPS (8), BATCHED (4096),
     KV_GIB (5.0)
"""
import dataclasses, json, os, sys, time
import numpy as np
import jax, jax.numpy as jnp, huggingface_hub, transformers
from flax import nnx
from tunix.models.gemma4 import model as model_lib, params_safetensors as params_lib
from tunix.rl.rollout import base_rollout
from tunix.experimental.rollout import vanilla_rollout as v2
from tunix.generate import tokenizer_adapter

GiB = 2**30
page, max_num_seqs = int(sys.argv[1]), int(sys.argv[2])
env = os.environ.get
SEQS = [int(x) for x in env("SEQS", "4,16,32").split(",")]
CTX, GLO, GHI, REPS = int(env("CTX", 3300)), int(env("GLO", 256)), int(env("GHI", 1024)), int(env("REPS", 2))
out = {"bench": "M2", "page": page, "max_num_seqs": max_num_seqs, "ctx": CTX, "g_lo": GLO, "g_hi": GHI,
       "num_scheduler_steps": int(env("NSTEPS", 8)), "batched": int(env("BATCHED", 4096)),
       "kv_gib": float(env("KV_GIB", 5.0))}
mid = "google/gemma-4-E2B-it"
mesh = jax.make_mesh((1, 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)
cfg = model_lib.ModelConfig.gemma4_e2b()
cfg.use_flash_attention = True; cfg.flash_attention_block_size = 256
cfg.use_sliding_window_kv_cache = False; cfg.dtype = jnp.bfloat16
t = time.time()
model = params_lib.create_model_from_safe_tensors(huggingface_hub.snapshot_download(mid), cfg, mesh, dtype=jnp.bfloat16)
import qwix  # pylint: disable=g-import-not-at-top
model.config.remat_config = model_lib.RematConfig.NONE
with mesh:
  model = qwix.apply_lora_to_model(model, qwix.LoraProvider(
      module_path=".*(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj)", rank=16, alpha=32.0),
      rngs=nnx.Rngs(0), **model.get_model_input())
out["load_s"] = round(time.time() - t, 1)
tok = transformers.AutoTokenizer.from_pretrained(mid)


class _NoEos(tokenizer_adapter.TokenizerAdapter):
  def eos_id(self):
    return None


rc = base_rollout.RolloutConfig(
    max_prompt_length=4096, max_tokens_to_generate=GHI, kv_cache_size=512 + 11776 + 256,
    temperature=0.9, top_p=1.0, top_k=0, return_logprobs=True, eos_tokens=[],
    rollout_vanilla_v2_device_size_gib=out["kv_gib"], rollout_vanilla_v2_kv_cache_page_size=page,
    rollout_vanilla_v2_max_num_seqs=max_num_seqs, rollout_vanilla_v2_enable_prefix_caching=True,
    rollout_vanilla_v2_max_num_batched_tokens=out["batched"],
    rollout_vanilla_v2_num_scheduler_steps=out["num_scheduler_steps"])
t = time.time()
with mesh:
  ro = v2.VanillaRollout(model, _NoEos(tok), rc, mesh, rc.kv_cache_size)
out["init_s"] = round(time.time() - t, 1)
out["hbm_in_use_GiB"] = round(jax.devices()[0].memory_stats()["bytes_in_use"] / GiB, 2)
print("M2 engine", json.dumps(out), flush=True)

# Random words from the tokenizer's vocabulary: distinct prompts, about CTX tokens each.
rng = np.random.default_rng(0)
vocab = [w for w, i in tok.get_vocab().items() if w.isalpha() and w.isascii() and 3 <= len(w) <= 8][:20000]


def prompt(i, rep):
  words = " ".join(rng.choice(vocab, size=CTX))
  ids = tok(words, add_special_tokens=False)["input_ids"][:CTX - 40]
  body = tok.decode(ids)
  msgs = [{"role": "user", "content": f"Request {i} {rep}. " + body + " Summarize."}]
  return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


runs = []
for n in SEQS:
  for g in (GLO, GHI):
    for rep in range(REPS + 1):  # rep 0 also absorbs compiles of new shapes
      ps = [prompt(i, rep) for i in range(n)]
      plen = int(np.mean([len(tok(p, add_special_tokens=False)["input_ids"]) for p in ps]))
      rcg = dataclasses.replace(rc, max_tokens_to_generate=g)
      t = time.time()
      with mesh:
        res = ro.generate(ps, rcg)
      dt = time.time() - t
      gen = sum(len(x) for x in res.tokens)
      runs.append({"seqs": n, "g": g, "rep": rep, "prompt_tokens": plen, "gen_tokens": gen, "s": round(dt, 3),
                   "hbm_peak_GiB": round(jax.devices()[0].memory_stats()["peak_bytes_in_use"] / GiB, 2)})
      print("M2 run", json.dumps({"page": page, "max_num_seqs": max_num_seqs, **runs[-1]}), flush=True)
  best = lambda g: min(r["s"] for r in runs if r["seqs"] == n and r["g"] == g and r["rep"] > 0)
  ms = (best(GHI) - best(GLO)) / (GHI - GLO) * 1e3
  print("M2 result", json.dumps({"page": page, "max_num_seqs": max_num_seqs, "seqs": n,
                                 "ms_per_forward": round(ms, 3), "t_lo_s": best(GLO), "t_hi_s": best(GHI)}), flush=True)
print("M2 done", flush=True)
os._exit(0)
