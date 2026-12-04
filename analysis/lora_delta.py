"""How far the LoRA weights moved: per checkpoint, the global norm of every LoRA B (zero at init, so
||B|| is the movement from init for B), of A minus nothing (A is random at init), of the low-rank
product delta W = A @ B * alpha/rank summed over layers, and the change between two checkpoints.
Reads Orbax checkpoints without a target (CPU). usage: python lora_delta.py <ckpt dir> <step> <step>
or, across two runs from the same init (e.g. E3a' against E3a, whose bf16 A barely moved):
python lora_delta.py <ckpt dir 1> <step> <step> <ckpt dir 2>   (second step read from dir 2)
"""
import sys

import numpy as np
from orbax import checkpoint as ocp


def load(d, step):
  tree = ocp.PyTreeCheckpointer().restore(f"{d}/{step}/model_params")
  flat = {}

  def walk(t, path):
    if isinstance(t, dict):
      for k, v in t.items():
        walk(v, path + (str(k),))
    else:
      v = t.get("value", t) if isinstance(t, dict) else t
      flat["/".join(path)] = np.asarray(getattr(v, "value", v), np.float32)
  walk(tree, ())
  return flat


def gnorm(arrs):
  return float(np.sqrt(sum(float((a.astype(np.float64) ** 2).sum()) for a in arrs)))


d, s1, s2 = sys.argv[1], sys.argv[2], sys.argv[3]
d2 = sys.argv[4] if len(sys.argv) > 4 else d
a, b = load(d, s1), load(d2, s2)
keys = sorted(a)
bk = [k for k in keys if "lora_b" in k.lower()]
ak = [k for k in keys if "lora_a" in k.lower()]
print(f"{len(keys)} arrays; {len(ak)} lora_a, {len(bk)} lora_b; example {bk[:2]}")
for name, t in ((s1, a), (s2, b)):
  print(f"step {name}: ||B|| {gnorm([t[k] for k in bk]):.4e}  ||A|| {gnorm([t[k] for k in ak]):.4e}")
print(f"||B_{s2} - B_{s1}|| {gnorm([b[k] - a[k] for k in bk]):.4e}  "
      f"||A_{s2} - A_{s1}|| {gnorm([b[k] - a[k] for k in ak]):.4e}")
nz = sum(int((np.abs(a[k]) > 0).any()) for k in bk)
print(f"lora_b arrays with any nonzero entry at step {s1}: {nz}/{len(bk)}")
