#!/usr/bin/env bash
# Copy checkpoint files the mirror loop skips (colab_pull.sh leaves out files over 200 MB, which
# includes every E3 checkpoint's optimizer state, ~262 MB with the fp32 master) into
# .cache/runs_mirror/<runtime>/. Covers the E3 run dirs' ckpt/ and /content/rl/ckpt_keep.
# Streams each file to a .part file with curl, then renames; skips files already complete.
# usage: ckpt_pull.sh [loop_seconds]
cd "$(dirname "$0")/.."
while true; do
  python3 - <<'PY'
import json, os, subprocess, time, urllib.request
env = dict(l.strip().split("=", 1) for l in open(".cache/colab.env") if "=" in l)
url, tok = env["COLAB_URL"].strip('"'), env["COLAB_TOKEN"].strip('"')
rid = env.get("COLAB_RUNTIME", "runtimes/agrl-v5e-a7").strip('"').split("/")[-1]
out = f".cache/runs_mirror/{rid}"

def ls(path):
  req = urllib.request.Request(f"{url}/api/contents/{path}", headers={"X-Colab-Runtime-Proxy-Token": tok})
  try:
    with urllib.request.urlopen(req, timeout=60) as r:
      return json.load(r).get("content") or []
  except Exception:
    return []

def walk(path):
  for e in ls(path):
    if e["type"] == "directory":
      yield from walk(e["path"])
    elif e["type"] == "file":
      yield e["path"], e.get("size")

roots = [e["path"] + "/ckpt" for e in ls("content/rl/runs") if e["type"] == "directory" and e["name"].startswith("e3")]
roots.append("content/rl/ckpt_keep")
n = 0
for root in roots:
  for p, size in walk(root):
    rel = os.path.relpath(p, "content/rl/runs") if p.startswith("content/rl/runs") else os.path.join("_ckpt_keep", os.path.relpath(p, "content/rl/ckpt_keep"))
    dst = os.path.join(out, rel)
    if size is None or (os.path.exists(dst) and os.path.getsize(dst) == size):
      continue
    if size <= 200 * 2**20 and not p.startswith("content/rl/ckpt_keep"):
      continue  # colab_pull.sh copies these
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    r = subprocess.run(["curl", "-sf", "--max-time", "1800", "-H", f"X-Colab-Runtime-Proxy-Token: {tok}",
                        "-o", dst + ".part", f"{url}/files/{p}"])
    if r.returncode == 0 and os.path.getsize(dst + ".part") == size:
      os.replace(dst + ".part", dst); n += 1
      print(time.strftime("%H:%M:%S"), "got", rel, size, flush=True)
    else:
      print(time.strftime("%H:%M:%S"), "failed", rel, r.returncode, flush=True)
print(time.strftime("%H:%M:%S"), f"ckpt pass done, {n} files", flush=True)
PY
  [ -z "$1" ] && break
  sleep "$1"
done
