"""P7: LoRA train step time and peak HBM under lighter remat, with the PLE table on the host.

During the train phase the vanilla_v2 KV pool is already deleted (rl_cluster
release_rollout_for_training -> delete_cache), and with the per-layer table on the host the frozen
weights drop from ~9.5 to ~5.1 GiB, so the step has ~10 GiB to spend on saved activations.
One 512+C sequence (B=1, today's micro-step) or B sequences per micro-step (fewer splits).
usage: python p7_train_variants.py <ple_host 0|1> <spec> ...
spec: C:B:remat[:policy]   remat in decoder|block|none, policy a jax.checkpoint_policies name
Prints one RUN line per spec: compile time, XLA temp/argument GiB, 4 step times, peak HBM."""
import json, os, sys, time
os.environ["LIBTPU_INIT_ARGS"] = "--xla_tpu_enable_latency_hiding_scheduler=false"
import jax, jax.numpy as jnp, optax, qwix, huggingface_hub
from flax import nnx
from tunix.models.gemma4 import model as model_lib, params_safetensors as params_lib
from tunix.rl import common
GiB = 2**30
ple_host = int(sys.argv[1]); specs = sys.argv[2:]
model_dir = huggingface_hub.snapshot_download("google/gemma-4-E2B-it")
mesh = jax.make_mesh((1, 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)
cfg = model_lib.ModelConfig.gemma4_e2b()
cfg.use_flash_attention = True; cfg.flash_attention_block_size = 256
cfg.use_sliding_window_kv_cache = False; cfg.dtype = jnp.bfloat16
base = params_lib.create_model_from_safe_tensors(model_dir, cfg, mesh, dtype=jnp.bfloat16)
prov = qwix.LoraProvider(module_path=".*(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj)", rank=16, alpha=32.0)
base.config.remat_config = model_lib.RematConfig.NONE
with jax.set_mesh(mesh):
    model = qwix.apply_lora_to_model(base, prov, rngs=nnx.Rngs(0), **base.get_model_input())
if ple_host:
    from tunix.models.gemma4 import ple_host as ph
    ph.move_per_layer_input_embedding_to_host(model)
d = jax.devices()[0]
print("LOADED", json.dumps({"ple_host": ple_host, "hbm_GiB": round(d.memory_stats()["bytes_in_use"] / GiB, 2)}), flush=True)
REMAT = {"decoder": model_lib.RematConfig.DECODER, "block": model_lib.RematConfig.BLOCK, "none": model_lib.RematConfig.NONE}

for spec in specs:
    parts = spec.split(":"); C, B, remat = int(parts[0]), int(parts[1]), parts[2]
    policy = parts[3] if len(parts) > 3 else "nothing_saveable"
    model.config.remat_config = REMAT[remat]; model.config.remat_policy = policy
    key = jax.random.PRNGKey(0)
    prompt = jax.random.randint(key, (B, 512), 10, 200000, dtype=jnp.int32)
    completion = jax.random.randint(key, (B, C), 10, 200000, dtype=jnp.int32)
    old = jnp.zeros((B, C), jnp.float32) - 5.0; adv = jnp.ones((B, 1), jnp.float32)
    gdef, lora_st, frozen_st = nnx.split(model, nnx.LoRAParam, ...)

    def split_loss(lora_st, frozen_st):
        m = nnx.merge(gdef, lora_st, frozen_st); g2, st = nnx.split(m)
        lp = common.compute_per_token_logps(g2, st, prompt_tokens=prompt, completion_tokens=completion,
                                            pad_id=0, eos_id=1, stop_gradient=False, chunk_size=1024)
        ratio = jnp.exp(lp - old)
        return -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - 0.003, 1 + 0.005) * adv))
    r = {"spec": spec, "ple_host": ple_host}
    try:
        d.reset_memory_stats() if hasattr(d, "reset_memory_stats") else None
        with jax.set_mesh(mesh):
            t = time.time(); comp = jax.jit(jax.value_and_grad(split_loss)).lower(lora_st, frozen_st).compile()
            r["compile_s"] = round(time.time() - t, 1)
            ma = comp.memory_analysis()
            r["temp_GiB"] = round(ma.temp_size_in_bytes / GiB, 2); r["arg_GiB"] = round(ma.argument_size_in_bytes / GiB, 2)
            ts = []
            for _ in range(4):
                t = time.time(); jax.block_until_ready(comp(lora_st, frozen_st)); ts.append(time.time() - t)
            r["step_s"] = [round(x, 3) for x in ts]
            r["peak_GiB"] = round(d.memory_stats()["peak_bytes_in_use"] / GiB, 2)
            r["s_per_seq"] = round(min(ts[1:]) / B, 3)
    except Exception as e:  # pylint: disable=broad-except
        r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    print("RUN", json.dumps(r), flush=True)
os._exit(0)
