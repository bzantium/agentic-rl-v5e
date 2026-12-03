"""P4: one LoRA training step of the GRPO policy loss on one v5e chip.
bf16 frozen base (the recipe's model config: decoder remat, flash attention), LoRA on attention and MLP
projections, per-token log-probs in chunks (the recipe's compute_logps_chunk_size), one sequence of
512 prompt + C completion tokens per micro-batch (the recipe's train_micro_batch_size=1).
Reports peak HBM and step time (compile excluded) per completion length.
usage: python p4_lora_train_step.py <rank> <chunk> <completion_len> [<completion_len> ...]"""
import json, os, sys, time
os.environ["LIBTPU_INIT_ARGS"] = "--xla_tpu_enable_latency_hiding_scheduler=false"
import jax, jax.numpy as jnp, optax, qwix, huggingface_hub
from flax import nnx
from tunix.models.gemma4 import model as model_lib, params_safetensors as params_lib
from tunix.rl import common
GiB = 2**30
d = jax.devices()[0]
def mem():
    s = d.memory_stats(); return round(s["bytes_in_use"]/GiB, 2), round(s["peak_bytes_in_use"]/GiB, 2)
rank, chunk = int(sys.argv[1]), int(sys.argv[2]); lens = [int(x) for x in sys.argv[3:]]
model_dir = huggingface_hub.snapshot_download("google/gemma-4-E2B-it")
mesh = jax.make_mesh((1, 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)
cfg = model_lib.ModelConfig.gemma4_e2b()
cfg.remat_config = model_lib.RematConfig.DECODER
cfg.use_flash_attention = True; cfg.flash_attention_block_size = 256
cfg.use_sliding_window_kv_cache = False; cfg.dtype = jnp.bfloat16
t = time.time()
base = params_lib.create_model_from_safe_tensors(model_dir, cfg, mesh, dtype=jnp.bfloat16)
out = {"rank": rank, "chunk": chunk, "load_s": round(time.time() - t, 1), "after_load_GiB": mem()[0]}
prov = qwix.LoraProvider(module_path=".*(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj)", rank=rank, alpha=2.0 * rank)
base.config.remat_config = model_lib.RematConfig.NONE
with mesh:
    model = qwix.apply_lora_to_model(base, prov, rngs=nnx.Rngs(0), **base.get_model_input())
model.config.remat_config = model_lib.RematConfig.DECODER
lora_state = nnx.state(model, nnx.LoRAParam)
out["lora_params"] = int(sum(x.size for x in jax.tree.leaves(lora_state)))
opt = nnx.Optimizer(model, optax.adamw(2e-5), wrt=nnx.LoRAParam)
out["after_lora_opt_GiB"] = mem()[0]

@nnx.jit
def step(model, opt, prompt, completion, old_logps, adv):
    def loss_fn(model):
        gd, st = nnx.split(model)
        lp = common.compute_per_token_logps(gd, st, prompt_tokens=prompt, completion_tokens=completion,
                                            pad_id=0, eos_id=1, stop_gradient=False, chunk_size=chunk)
        ratio = jnp.exp(lp - old_logps)
        return -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - 0.003, 1 + 0.005) * adv))
    diff = nnx.DiffState(0, nnx.LoRAParam)
    loss, g = nnx.value_and_grad(loss_fn, argnums=diff)(model)
    opt.update(model, g)
    return loss

runs = []
for C in lens:
    key = jax.random.PRNGKey(C)
    prompt = jax.random.randint(key, (1, 512), 10, 200000, dtype=jnp.int32)
    completion = jax.random.randint(key, (1, C), 10, 200000, dtype=jnp.int32)
    old = jnp.zeros((1, C), jnp.float32) - 5.0; adv = jnp.ones((1, 1), jnp.float32)
    r = {"completion_len": C}
    try:
        with mesh:  # Tunix's model code reads the mesh, as in its trainer
            t = time.time(); jax.block_until_ready(step(model, opt, prompt, completion, old, adv)); r["first_s"] = round(time.time() - t, 1)
            ts = []
            for _ in range(3):
                t = time.time(); jax.block_until_ready(step(model, opt, prompt, completion, old, adv)); ts.append(time.time() - t)
        r["step_s_median"] = round(sorted(ts)[1], 3); r["step_s_min"] = round(min(ts), 3); r["step_s_max"] = round(max(ts), 3)
        r["in_use_GiB"], r["peak_GiB"] = mem(); r["ok"] = True
    except Exception as e:
        r["ok"] = False; r["error"] = f"{type(e).__name__}: {str(e)[:400]}"; r["in_use_GiB"], r["peak_GiB"] = mem()
    print("RUN", json.dumps(r), flush=True); runs.append(r)
out["runs"] = runs; out["device"] = d.device_kind
print("RESULT", json.dumps(out), flush=True)
os._exit(0)
