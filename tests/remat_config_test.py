"""Is DECODER remat really applied to the LoRA actor that train_v5e trains?

train_v5e sets config.remat_config = DECODER before the model is built, then switches the actor's
config to NONE for qwix's dummy LoRA-init forward and back afterwards. If qwix copies the module,
the layers may keep a config object the switch-back never reaches. This builds a tiny Gemma 4 the
same way and checks (1) the remat setting every submodule's config holds and (2) whether the
jaxpr of the LoRA gradient contains checkpoint (remat) primitives. Also the P7 pattern (setting
model.config after qwix). CPU only. usage: python remat_config_test.py
"""
import collections
import jax
import jax.numpy as jnp
import qwix
from flax import nnx
from tunix.models.gemma4 import model as model_lib


def tiny(remat):
  cfg = model_lib.ModelConfig(
      num_layers=2, num_embed=32, embed_dim=8, hidden_dim=16, num_heads=2, head_dim=4,
      num_kv_heads=1, global_key_size=6, num_global_kv_heads=1, k_eq_v_global=True,
      sliding_window_size=16, dtype=jnp.float32, param_dtype=jnp.float32,
      attention_pattern=(model_lib.AttentionType.LOCAL_SLIDING, model_lib.AttentionType.GLOBAL),
      vision_encoder=None, audio_encoder=None)
  cfg.remat_config = remat
  return model_lib.Gemma4(cfg, rngs=nnx.Rngs(0), text_only=True)


def lora(actor):
  return qwix.apply_lora_to_model(
      actor, qwix.LoraProvider(module_path=".*(q_einsum|kv_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj)",
                               rank=2, alpha=4.0),
      rngs=nnx.Rngs(0), **actor.get_model_input())


def report(name, model):
  seen = collections.Counter()
  ids = set()
  for path, m in nnx.iter_graph(model):
    c = getattr(m, "config", None)
    if c is not None and hasattr(c, "remat_config"):
      seen[str(c.remat_config)] += 1; ids.add(id(c))
  tokens = jnp.ones((1, 8), jnp.int32)
  gdef, lora_st, rest = nnx.split(model, nnx.LoRAParam, ...)

  def loss(l):
    m = nnx.merge(gdef, l, rest)
    out, _ = m(tokens, jnp.arange(8)[None], None, jnp.tril(jnp.ones((1, 8, 8), bool)))
    return jnp.sum(out)
  jaxpr = str(jax.make_jaxpr(jax.grad(loss))(lora_st))
  n_ckpt = jaxpr.count("checkpoint") + jaxpr.count("remat")
  print(f"{name}: submodule configs {dict(seen)} ({len(ids)} distinct objects), "
        f"model.config {model.config.remat_config}, checkpoint/remat in grad jaxpr: {n_ckpt}")
  return n_ckpt


# train_v5e: DECODER before build, NONE around qwix, back after
a = tiny(model_lib.RematConfig.DECODER)
_r = a.config.remat_config
a.config.remat_config = model_lib.RematConfig.NONE
a = lora(a)
a.config.remat_config = _r
n_train = report("train_v5e pattern", a)
# P7: built without remat, set on model.config after qwix
b = tiny(model_lib.RematConfig.NONE)
b = lora(b)
b.config.remat_config = model_lib.RematConfig.DECODER
n_p7 = report("P7 pattern", b)
# reference: DECODER, no switching

# (DECODER with no switch fails: qwix's dummy LoRA-init forward cannot create params inside remat,
# which is why train_v5e switches to NONE around it.)
