"""P3: vLLM (tpu-inference, JAX backend) serving Gemma 4 E2B alone on one v5e chip.
Reports HBM after load, the KV cache capacity vLLM reports, and decode throughput at a few
concurrency levels with prompts of ~436 tokens and up to 2048 new tokens (one recipe turn cap).
usage: python p3_vllm_alone.py <hbm_utilization> <max_model_len>
env: MAX_NUM_SEQS (64), MAX_BATCHED (8192), INIT_ONLY=1 (stop after engine start, for P5)"""
import json, os, sys, time
os.environ.setdefault("TPU_BACKEND_TYPE", "jax")
util = float(sys.argv[1]); max_len = int(sys.argv[2])
from vllm import LLM, SamplingParams
import jax
GiB = 2**30
out = {"hbm_utilization": util, "max_model_len": max_len, "max_num_seqs": int(os.environ.get("MAX_NUM_SEQS", 64)),
       "max_batched": int(os.environ.get("MAX_BATCHED", 8192)), "workers": os.environ.get("NUM_PRECOMPILE_WORKERS"),
       "cache": os.environ.get("VLLM_XLA_CACHE_PATH")}
t = time.time()
llm = LLM(model="google/gemma-4-E2B-it", max_model_len=max_len, gpu_memory_utilization=util,
          dtype="bfloat16", enable_prefix_caching=True, max_num_seqs=int(os.environ.get("MAX_NUM_SEQS", 64)),
          max_num_batched_tokens=int(os.environ.get("MAX_BATCHED", 8192)),
          hf_overrides={"final_logit_softcapping": 30.0, "text_config": {"final_logit_softcapping": 30.0},
                        "architectures": ["Gemma4ForCausalLM"]})
out["init_s"] = round(time.time() - t, 1)
try:
    s = jax.devices()[0].memory_stats(); out["hbm_in_use_GiB"] = round(s["bytes_in_use"]/GiB, 2)
except Exception as e:
    out["hbm_in_use_GiB"] = f"n/a ({type(e).__name__})"
try:
    cc = llm.llm_engine.vllm_config.cache_config
    out["num_kv_blocks"] = cc.num_gpu_blocks; out["block_size"] = cc.block_size
    out["kv_tokens"] = (cc.num_gpu_blocks or 0) * cc.block_size
except Exception as e:
    out["kv_err"] = str(e)[:200]
if os.environ.get("INIT_ONLY"):
    print("RESULT", json.dumps(out), flush=True); os._exit(0)
tok = llm.get_tokenizer()
msgs = [{"role": "user", "content": "You are playing Plane Strike on a 6x6 board (A1..F6). " * 12 + "Think, then name one cell to strike."}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
out["prompt_tokens"] = len(tok(prompt)["input_ids"])
sp = SamplingParams(temperature=0.7, top_p=1.0, top_k=0, max_tokens=2048, logprobs=1, ignore_eos=True)
runs = []
for n in [int(x) for x in os.environ.get("CONC", "1,8,16,24,32,64").split(",")]:
    for rep in range(2):  # the first pass at a new batch size may include compilation
        t = time.time(); res = llm.generate([prompt + f" (game {i} {rep})" for i in range(n)], sp, use_tqdm=False)
        dt = time.time() - t; gen = sum(len(r.outputs[0].token_ids) for r in res)
        runs.append({"concurrency": n, "rep": rep, "gen_tokens": gen, "s": round(dt, 1), "tok_per_s": round(gen/dt, 1)})
        print("RUN", json.dumps(runs[-1]), flush=True)
out["runs"] = runs
print("RESULT", json.dumps(out), flush=True)
os._exit(0)
