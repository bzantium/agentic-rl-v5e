"""P1: parameter breakdown of google/gemma-4-E2B-it from the safetensors header (no download of weights),
and the HBM the recipe's setup would need on one chip."""
import json, struct, sys, urllib.request, collections

URL = "https://huggingface.co/google/gemma-4-E2B-it/resolve/main/model.safetensors"
def rng(a, b):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(req).read()
n = struct.unpack("<Q", rng(0, 7))[0]
hdr = json.loads(rng(8, 8 + n - 1))
hdr.pop("__metadata__", None)
groups = collections.Counter()
for k, v in hdr.items():
    numel = 1
    for s in v["shape"]:
        numel *= s
    if "vision" in k: g = "vision tower"
    elif "audio" in k: g = "audio tower"
    elif "per_layer" in k and "embed" in k: g = "per-layer embeddings (PLE)"
    elif "embed_tokens" in k: g = "token embedding"
    else: g = "decoder layers + norms"
    groups[g] += numel
total = sum(groups.values())
GiB = 2**30
print(f"{'component':32s} {'params':>14s} {'bf16 GiB':>9s}")
for g, c in groups.most_common():
    print(f"{g:32s} {c:14,d} {c*2/GiB:9.2f}")
print(f"{'total':32s} {total:14,d} {total*2/GiB:9.2f}")
text = total - groups["vision tower"] - groups["audio tower"]
print(f"\ntext-only params: {text:,d}")
print(f"recipe actor fp32 (text only): {text*4/GiB:.2f} GiB; + Adam m,v fp32: {text*12/GiB:.2f} GiB total")
print(f"vLLM bf16 copy (text only): {text*2/GiB:.2f} GiB")
print(f"one v5e chip HBM: 16909336064 B = {16909336064/GiB:.2f} GiB (results/probe/p0_env.txt)")
for k in sorted(hdr)[:0]: pass
print("\nsample keys:", [k for k in hdr if "per_layer" in k][:4])
