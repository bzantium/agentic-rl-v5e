"""Upload local files or folders to a Colab runtime over its proxy (Jupyter contents API), binary
safe, in 40 MB base64 chunks, 8 files at a time (PUT_WORKERS), creating folders one level at a time. Skips a file whose size on the
runtime already matches. Needs COLAB_URL and COLAB_TOKEN in the environment.
usage: python scripts/colab_put_tree.py <local path> <runtime path, e.g. content/rl/.jax_cache>
"""
import base64
import concurrent.futures
import json
import os
import sys
import urllib.error
import urllib.request

URL, TOK = os.environ["COLAB_URL"], os.environ["COLAB_TOKEN"]
H = {"X-Colab-Runtime-Proxy-Token": TOK, "Content-Type": "application/json"}
CHUNK = 40 * 2**20


def req(method, path, body=None, timeout=600):
  r = urllib.request.Request(f"{URL}/api/contents/{path}", method=method, headers=H,
                             data=None if body is None else json.dumps(body).encode())
  with urllib.request.urlopen(r, timeout=timeout) as resp:
    return json.loads(resp.read() or b"{}")


def remote_size(path):
  try:
    return req("GET", path + "?content=0").get("size")
  except urllib.error.HTTPError:
    return None


def mkdirs(path):
  parts = path.split("/")
  for i in range(1, len(parts) + 1):
    p = "/".join(parts[:i])
    try:
      req("GET", p + "?content=0")
    except urllib.error.HTTPError:
      req("PUT", p, {"type": "directory"})


def put_file(local, remote):
  size = os.path.getsize(local)
  if remote_size(remote) == size:
    return 0
  with open(local, "rb") as f:
    if size <= CHUNK:
      req("PUT", remote, {"type": "file", "format": "base64",
                          "content": base64.b64encode(f.read()).decode()})
    else:
      n = 1
      while True:
        data = f.read(CHUNK)
        last = f.tell() >= size
        req("PUT", remote, {"type": "file", "format": "base64", "chunk": -1 if last else n,
                            "content": base64.b64encode(data).decode()})
        if last:
          break
        n += 1
  return size


def main(local, remote):
  total = 0
  if os.path.isfile(local):
    mkdirs(os.path.dirname(remote))
    total += put_file(local, remote)
  else:
    jobs = []
    for root, _, files in os.walk(local):
      rel = os.path.relpath(root, local)
      rdir = remote if rel == "." else f"{remote}/{rel}"
      mkdirs(rdir)
      jobs += [(os.path.join(root, n), f"{rdir}/{n}") for n in sorted(files) if not n.endswith(".part")]
    # The proxy gives ~1.2 MB/s per request; files go up in parallel.
    with concurrent.futures.ThreadPoolExecutor(int(os.environ.get("PUT_WORKERS", "8"))) as ex:
      total += sum(ex.map(lambda j: put_file(*j), jobs))
  print(f"put {local} -> {remote}: {total / 2**20:.1f} MiB sent", flush=True)


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2].strip("/"))
