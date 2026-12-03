"""Repro: Tunix's Gemma 4 vLLM mapping treats LoRA tensors as base weights.

`preprocess_src_state` (tunix/models/gemma4/mapping_vllm_jax.py:173, :181 at 144717f) matches
'attn.kv_einsum.w' and 'mlp.gate_proj.kernel' as substrings, so LoRA leaves such as
'attn.kv_einsum.w_lora_b' are split into k/v like the fused kv weight, and gate/up LoRA leaves
overwrite the base kernels in its gate/up dictionaries. CPU only; needs google-tunix@144717f.
    python repros/tunix_gemma4_lora_kv_split.py
"""
import jax.numpy as jnp
from flax import nnx
from tunix.models.gemma4 import mapping_vllm_jax as m

flat = [
    (("layers", 0, "attn", "kv_einsum", "w"), nnx.Param(jnp.zeros((2, 1, 1536, 256)))),
    (("layers", 0, "attn", "kv_einsum", "w_lora_a"), nnx.LoRAParam(jnp.zeros((1536, 16)))),
    (("layers", 0, "attn", "kv_einsum", "w_lora_b"), nnx.LoRAParam(jnp.zeros((16, 2, 1, 256)))),
]
out = m.preprocess_src_state(nnx.State.from_flat_path(flat))
for path, v in out.flat_state():
  print(".".join(map(str, path)), v.value.shape)
# Observed (Tunix main @ 9fab907, 2026-12-03): only 'layers.0.attn.k_einsum.w (2, 1, 256)' and
# 'layers.0.attn.v_einsum.w (2, 1, 256)' come out: pieces of the LoRA B tensor replaced the real
# k/v weights (1, 1536, 256). In a real sync the shape check then fails with
# ShapeMismatchError "Cannot shrink dimension 1 for layers.0.attn.k_einsum.w: 2 -> 1".
# Expected: only 'kv_einsum.w' is split; LoRA leaves are left alone (or mapped through
# LORA_TO_HF_MAPPINGS, which is empty for Gemma 4).
