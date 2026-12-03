"""P2: load Gemma 4 E2B as a Tunix actor on one v5e chip, the way the recipe does, and report HBM.
usage: python p2_load_actor.py fp32|bf16 [lora]"""
import json, sys, time, os
os.environ["LIBTPU_INIT_ARGS"] = "--xla_tpu_enable_latency_hiding_scheduler=false"
import jax, jax.numpy as jnp, huggingface_hub
from tunix.models.gemma4 import model as model_lib, params_safetensors as params_lib
dtype = {"fp32": jnp.float32, "bf16": jnp.bfloat16}[sys.argv[1]]
lora = len(sys.argv) > 2 and sys.argv[2] == "lora"
d = jax.devices()[0]
GiB = 2**30
def hbm():
    s = d.memory_stats(); return round(s["bytes_in_use"]/GiB, 2), round(s["peak_bytes_in_use"]/GiB, 2), round(s["bytes_limit"]/GiB, 2)
out = {"dtype": sys.argv[1], "lora": lora, "device": d.device_kind, "jax": jax.__version__}
model_dir = huggingface_hub.snapshot_download("google/gemma-4-E2B-it")
mesh = jax.make_mesh((1, 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)
config = model_lib.ModelConfig.gemma4_e2b()
config.remat_config = model_lib.RematConfig.DECODER
config.use_flash_attention = True
config.flash_attention_block_size = 256
config.use_sliding_window_kv_cache = False
config.dtype = jnp.bfloat16
t = time.time()
try:
    m = params_lib.create_model_from_safe_tensors(model_dir, config, mesh, dtype=dtype)
    out["load_s"] = round(time.time() - t, 1)
    from flax import nnx
    st = nnx.state(m, nnx.Param)
    leaves = jax.tree.leaves(st)
    out["n_params"] = int(sum(x.size for x in leaves))
    out["param_GiB"] = round(sum(x.size * x.dtype.itemsize for x in leaves) / GiB, 2)
    if lora:
        import qwix
        prov = qwix.LoraProvider(module_path=".*(q_einsum|kv_einsum|q_proj|k_proj|v_proj|o_proj|attn_vec_einsum|gate_proj|up_proj|down_proj).*", rank=16, alpha=32.0)
        ids = jnp.ones((1, 8), jnp.int32)
        mi = m.get_model_input()
        lm = qwix.apply_lora_to_model(m, prov, **mi)
        ls = nnx.state(lm, nnx.LoRAParam)
        out["lora_params"] = int(sum(x.size for x in jax.tree.leaves(ls)))
    out["ok"] = True
except Exception as e:
    out["ok"] = False; out["error"] = f"{type(e).__name__}: {str(e)[:600]}"
out["hbm_in_use_GiB"], out["hbm_peak_GiB"], out["hbm_limit_GiB"] = hbm()
print("RESULT", json.dumps(out))
