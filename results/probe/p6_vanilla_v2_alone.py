"""P6: Tunix's native engine (`vanilla_v2`: tunix/experimental/generate LLMEngine, continuous
batching + paged KV) serving Gemma 4 E2B alone on one v5e chip, built directly on a Tunix model
(one weight copy, the model the trainer would hold). Same prompt and lengths as P3 (vLLM), so the
decode tok/s are comparable (EOS ignored, as P3 does). With `lora`, the model gets the run's LoRA (r16) and the engine runs
the forward with LoRA applied (no merge).
usage: python p6_vanilla_v2_alone.py <hbm_utilization> <max_model_len> [lora]
env: MAX_NUM_SEQS (64), MAX_BATCHED (2048), CONC (1,8,16,24,64), TEMP (0.7), NSTEPS (1: forward passes per engine step), REPS (3)"""
import json, os, sys, time
import jax, jax.numpy as jnp, huggingface_hub, transformers
from flax import nnx
from tunix.models.gemma4 import model as model_lib, params_safetensors as params_lib
from tunix.rl.rollout import base_rollout
from tunix.experimental.rollout import vanilla_rollout as v2

GiB = 2**30
util, max_len = float(sys.argv[1]), int(sys.argv[2]); lora = "lora" in sys.argv[3:]
out = {"engine": "vanilla_v2", "hbm_utilization": util, "max_model_len": max_len, "lora": lora,
       "max_num_seqs": int(os.environ.get("MAX_NUM_SEQS", 64)), "max_batched": int(os.environ.get("MAX_BATCHED", 2048)),
       "num_scheduler_steps": int(os.environ.get("NSTEPS", 1))}
mid = "google/gemma-4-E2B-it"
mesh = jax.make_mesh((1, 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)
cfg = model_lib.ModelConfig.gemma4_e2b()
cfg.use_flash_attention = True; cfg.flash_attention_block_size = 256
cfg.use_sliding_window_kv_cache = False; cfg.dtype = jnp.bfloat16
t = time.time()
model = params_lib.create_model_from_safe_tensors(huggingface_hub.snapshot_download(mid), cfg, mesh, dtype=jnp.bfloat16)
if lora:
  import qwix
  model.config.remat_config = model_lib.RematConfig.NONE
  with mesh:
    model = qwix.apply_lora_to_model(model, qwix.LoraProvider(
        module_path=".*(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj)", rank=16, alpha=32.0),
        rngs=nnx.Rngs(0), **model.get_model_input())
out["load_s"] = round(time.time() - t, 1)
tok = transformers.AutoTokenizer.from_pretrained(mid)
# Like P3 (vLLM, ignore_eos=True): every request decodes max_tokens_to_generate, so tok/s compare
# at the same lengths. vanilla_v2 always stops at the tokenizer's eos, so hide it from the engine.
from tunix.generate import tokenizer_adapter
class _NoEos(tokenizer_adapter.TokenizerAdapter):
  def eos_id(self):
    return None
engine_tok = _NoEos(tok)
rc = base_rollout.RolloutConfig(
    max_prompt_length=512, max_tokens_to_generate=2048, kv_cache_size=max_len, temperature=float(os.environ.get("TEMP", 0.7)), top_p=1.0, top_k=0,
    return_logprobs=True, eos_tokens=[],
    rollout_vanilla_v2_hbm_utilization=util, rollout_vanilla_v2_max_num_seqs=out["max_num_seqs"],
    rollout_vanilla_v2_max_num_batched_tokens=out["max_batched"],
    rollout_vanilla_v2_num_scheduler_steps=out["num_scheduler_steps"])
t = time.time()
with mesh:
  ro = v2.VanillaRollout(model, engine_tok, rc, mesh, max_len)
out["init_s"] = round(time.time() - t, 1)
s = jax.devices()[0].memory_stats(); out["hbm_in_use_GiB"] = round(s["bytes_in_use"] / GiB, 2)
msgs = [{"role": "user", "content": "You are playing Plane Strike on a 6x6 board (A1..F6). " * 12 + "Think, then name one cell to strike."}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
runs = []
for n in [int(x) for x in os.environ.get("CONC", "1,8,16,24,64").split(",")]:
  for rep in range(int(os.environ.get("REPS", 3))):
    t = time.time()
    with mesh:
      res = ro.generate([prompt + f" (game {i} {rep})" for i in range(n)], rc)
    dt = time.time() - t; gen = sum(len(x) for x in res.tokens)
    if rep == 0:
      print("SAMPLE", json.dumps({"n": n, "lens": [len(x) for x in res.tokens][:8],
                                  "text0": res.text[0][:300], "tokens0": [int(v) for v in res.tokens[0][:40]]}), flush=True)
    s = jax.devices()[0].memory_stats()
    runs.append({"concurrency": n, "rep": rep, "gen_tokens": gen, "s": round(dt, 1), "tok_per_s": round(gen / dt, 1),
                 "hbm_peak_GiB": round(s["peak_bytes_in_use"] / GiB, 2)})
    print("RUN", json.dumps(runs[-1]), flush=True)
out["runs"] = runs
print("RESULT", json.dumps(out), flush=True)
os._exit(0)
