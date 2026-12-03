"""P4b: where the LoRA train step's HBM goes. Compiles (does not run) the P4 step for one 512+C
sequence under a few variants and prints XLA's memory analysis; with XLA_FLAGS=--xla_dump_to the
buffer assignment is dumped for the largest temporaries.
usage: python p4b_step_memory.py <C> <variant> ...
variants: fwd, grad, grad_noremat (nnx.value_and_grad on the whole module), fwd_donate, grad_donate
(the same with the module donated to nnx.jit), split (jax.jit over
(lora, frozen) states, gradient wrt the LoRA state only, frozen state an input but never an output),
split_run (split, then run it 3 times for time and peak HBM)"""
import json, os, sys, time
os.environ["LIBTPU_INIT_ARGS"] = "--xla_tpu_enable_latency_hiding_scheduler=false"
import jax, jax.numpy as jnp, optax, qwix, huggingface_hub
from flax import nnx
from tunix.models.gemma4 import model as model_lib, params_safetensors as params_lib
from tunix.rl import common
GiB = 2**30
C = int(sys.argv[1]); variants = sys.argv[2:]
model_dir = huggingface_hub.snapshot_download("google/gemma-4-E2B-it")
mesh = jax.make_mesh((1, 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)
cfg = model_lib.ModelConfig.gemma4_e2b()
cfg.remat_config = model_lib.RematConfig.DECODER
cfg.use_flash_attention = True; cfg.flash_attention_block_size = 256
cfg.use_sliding_window_kv_cache = False; cfg.dtype = jnp.bfloat16
base = params_lib.create_model_from_safe_tensors(model_dir, cfg, mesh, dtype=jnp.bfloat16)
prov = qwix.LoraProvider(module_path=".*(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj)", rank=16, alpha=32.0)
base.config.remat_config = model_lib.RematConfig.NONE
with mesh:
    model = qwix.apply_lora_to_model(base, prov, rngs=nnx.Rngs(0), **base.get_model_input())
opt = nnx.Optimizer(model, optax.adamw(2e-5), wrt=nnx.LoRAParam)
key = jax.random.PRNGKey(0)
prompt = jax.random.randint(key, (1, 512), 10, 200000, dtype=jnp.int32)
completion = jax.random.randint(key, (1, C), 10, 200000, dtype=jnp.int32)
old = jnp.zeros((1, C), jnp.float32) - 5.0; adv = jnp.ones((1, 1), jnp.float32)

def logps(model, sg):
    gd, st = nnx.split(model)
    return common.compute_per_token_logps(gd, st, prompt_tokens=prompt, completion_tokens=completion,
                                          pad_id=0, eos_id=1, stop_gradient=sg, chunk_size=1024)
def loss_fn(model):
    lp = logps(model, False); ratio = jnp.exp(lp - old)
    return -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - 0.003, 1 + 0.005) * adv))
def fwd(model): return logps(model, True)
def grad(model):
    return nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, nnx.LoRAParam))(model)

gdef, lora_st, frozen_st = nnx.split(model, nnx.LoRAParam, ...)
def split_loss(lora_st, frozen_st):
    m = nnx.merge(gdef, lora_st, frozen_st)
    return loss_fn(m)
split_grad = jax.jit(jax.value_and_grad(split_loss))
d = jax.devices()[0]

for v in variants:
    if v.startswith("split"):
        model.config.remat_config = model_lib.RematConfig.DECODER
        r = {"C": C, "variant": v}
        try:
            with mesh:
                t = time.time(); comp = split_grad.lower(lora_st, frozen_st).compile(); r["compile_s"] = round(time.time() - t, 1)
                ma = comp.memory_analysis()
                for k in ("temp_size_in_bytes", "argument_size_in_bytes", "output_size_in_bytes"):
                    r[k.replace("_size_in_bytes", "_GiB")] = round(getattr(ma, k) / GiB, 2)
                if v == "split_run":
                    ts = []
                    for _ in range(4):
                        t = time.time(); jax.block_until_ready(comp(lora_st, frozen_st)); ts.append(time.time() - t)
                    r["step_s"] = [round(x, 3) for x in ts]
                    s_ = d.memory_stats(); r["peak_GiB"] = round(s_["peak_bytes_in_use"] / GiB, 2)
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print("RUN", json.dumps(r), flush=True)
        continue
    model.config.remat_config = model_lib.RematConfig.NONE if v == "grad_noremat" else model_lib.RematConfig.DECODER
    fn = fwd if v.startswith("fwd") else grad
    kw = {"donate_argnums": 0} if v.endswith("_donate") else {}
    r = {"C": C, "variant": v}
    try:
        with mesh:
            t = time.time(); comp = nnx.jit(fn, **kw).lower(model).compile(); r["compile_s"] = round(time.time() - t, 1)
        ma = comp.memory_analysis()
        for k in ("temp_size_in_bytes", "argument_size_in_bytes", "output_size_in_bytes", "alias_size_in_bytes"):
            r[k.replace("_size_in_bytes", "_GiB")] = round(getattr(ma, k) / GiB, 2)
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    print("RUN", json.dumps(r), flush=True)
os._exit(0)
