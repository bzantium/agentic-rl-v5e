#!/usr/bin/env bash
# Copy the runtime's persistent JAX compile cache (/content/rl/.jax_cache, immutable files keyed by
# hash) into .cache/jax_cache_mirror/, fetching only files not yet here. ~9 MB/s over the proxy.
# usage: [JAX_MIRROR=dir] mirror_jax_cache.sh [loop_seconds]
cd "$(dirname "$0")/.."
OUT=${JAX_MIRROR:-.cache/jax_cache_mirror}; mkdir -p "$OUT"; export OUT
while true; do
  set -a; . .cache/colab.env; set +a
  python3 - <<'PY'
import json, os, urllib.request
url, tok = os.environ["COLAB_URL"], os.environ["COLAB_TOKEN"]
h = {"X-Colab-Runtime-Proxy-Token": tok}
out = os.environ["OUT"]
try:
  req = urllib.request.Request(f"{url}/api/contents/content/rl/.jax_cache?content=1", headers=h)
  items = json.loads(urllib.request.urlopen(req, timeout=120).read())["content"]
  n = 0
  for it in items:
    dst = os.path.join(out, it["name"])
    if it["type"] != "file" or (os.path.exists(dst) and os.path.getsize(dst) == it["size"]):
      continue
    req = urllib.request.Request(f"{url}/files/{it['path']}", headers=h)
    body = urllib.request.urlopen(req, timeout=600).read()
    with open(dst + ".part", "wb") as f:
      f.write(body)
    os.replace(dst + ".part", dst); n += 1
  print("jax cache: fetched", n, "of", len(items), flush=True)
except Exception as e:  # pylint: disable=broad-except
  print("jax cache pull failed:", type(e).__name__, str(e)[:200], flush=True)
PY
  [ -z "$1" ] && break
  sleep "$1"
done
