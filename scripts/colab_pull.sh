#!/usr/bin/env bash
# Mirror /content/rl/runs from the Colab runtime into .cache/runs_mirror/<runtime id>/ over the
# proxy (Jupyter contents API), skipping checkpoints (except the E3 main runs', ~100 MB each,
# copied off for resume) and the per-trajectory tensorboard folders
# (thousands of small files, one request each; games.jsonl has the same records).
# - Run folders are visited newest first (by the server's last_modified), so a live run is pulled
#   before old ones.
# - A file that only grew (logs, jsonl) is extended with a Range request for the new bytes; a file
#   that shrank or was rewritten is fetched whole. Every write goes to a temp file and is renamed.
# - The token and URL are re-read from .cache/colab.env on every pass; a pass that fails says so
#   with the reason, and the next pass retries.
# usage: colab_pull.sh [loop_seconds]   (with a value, repeats forever)
cd "$(dirname "$0")/.."
while true; do
  RID=$(grep -o 'COLAB_RUNTIME=[^ ]*' .cache/colab.env | cut -d= -f2); RID=${RID##*/}
  OUT=.cache/runs_mirror/$RID; mkdir -p "$OUT"
  python3 - "$OUT" <<'PY'
import json, os, sys, time, urllib.request
out = sys.argv[1]
env = dict(l.strip().split("=", 1) for l in open(".cache/colab.env") if "=" in l)
url, tok = env["COLAB_URL"].strip('"'), env["COLAB_TOKEN"].strip('"')
t0 = time.time(); n_new = n_bytes = 0

def get(path, raw=False, start=None):
    u = f"{url}/files/{path}" if raw else f"{url}/api/contents/{path}?content=1"
    h = {"X-Colab-Runtime-Proxy-Token": tok}
    if start is not None:
        h["Range"] = f"bytes={start}-"
    req = urllib.request.Request(u, headers=h)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, r.read()

def pull_file(p, size):
    global n_new, n_bytes
    dst = os.path.join(out, os.path.relpath(p, "content/rl/runs"))
    have = os.path.getsize(dst) if os.path.exists(dst) else -1
    if size is None or size > 200 * 2**20 or have == size:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    if 0 < have < size:
        status, body = get(p, raw=True, start=have)
        if status == 206 and len(body) == size - have:
            with open(dst, "rb") as f, open(tmp, "wb") as g:
                g.write(f.read()); g.write(body)
            os.replace(tmp, dst); n_new += 1; n_bytes += len(body)
            return
    status, body = get(p, raw=True)
    with open(tmp, "wb") as g:
        g.write(body)
    os.replace(tmp, dst); n_new += 1; n_bytes += len(body)

def walk(path):
    items = json.loads(get(path)[1])["content"]
    items.sort(key=lambda it: it.get("last_modified") or "", reverse=True)
    for it in items:
        p = it["path"]
        if it["type"] == "directory":
            base = os.path.basename(p)
            if base in ("tb", "wandb", "trajectories"):  # trajectories: one tiny file per game
                continue
            if base == "ckpt" and not p.startswith("content/rl/runs/e3"):  # main runs keep theirs
                continue
            walk(p)
        else:
            pull_file(p, it.get("size"))

try:
    walk("content/rl/runs")
    print(time.strftime("%H:%M:%S"), f"pulled {n_new} files, {n_bytes / 2**20:.1f} MiB in {time.time() - t0:.0f} s", flush=True)
except Exception as e:
    print(time.strftime("%H:%M:%S"), "pull failed:", type(e).__name__, str(e)[:200], flush=True)
PY
  [ -z "$1" ] && break
  sleep "$1"
done
