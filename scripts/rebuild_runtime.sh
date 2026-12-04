#!/usr/bin/env bash
# From the laptop, after `.cache/colab.env` points at a fresh runtime: upload what the bootstrap
# and E3a need, then (separately, via execute_code) start bootstrap_runtime.sh and e3a_start.sh.
# Order: small files first so the bootstrap can start; then the compile cache and the E3a run
# folder (checkpoints, games.jsonl, events) from the mirror; then the JAX_CACHE_UPLOADED marker.
#   scripts/rebuild_runtime.sh small    # probe scripts, tunix tarball, v5e code, e3a flags
#   scripts/rebuild_runtime.sh big      # compile cache + e3a_v2 run folder, then the marker
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . .cache/colab.env; set +a
RID=$(grep -o 'COLAB_RUNTIME=[^ ]*' .cache/colab.env | cut -d= -f2); RID=${RID##*/}
P="python3 scripts/colab_put_tree.py"
case "$1" in
  small)
    git -C ../tunix-v5e archive --format=tar.gz -o "$PWD/.cache/tunix-v5e.tar.gz" v5e-fixes
    for f in scripts/bootstrap_runtime.sh results/probe/p0_install_latest.sh scripts/hostguard.sh \
             scripts/hostmon.sh scripts/e3a_start.sh .cache/tunix-v5e.tar.gz .cache/e3a_flags.txt; do
      $P "$f" "content/rl/probe/$(basename "$f")"
    done
    for f in rl/*.py rl/run.sh; do $P "$f" "content/rl/v5e/$(basename "$f")"; done
    ;;
  big)
    $P .cache/jax_cache_mirror content/rl/.jax_cache
    M=$(ls -dt .cache/runs_mirror/*/e3a_v2 2>/dev/null | head -1 || true)
    if [ -n "$M" ]; then
      $P "$M" content/rl/runs/e3a_v2
    fi
    echo uploaded > .cache/JAX_CACHE_UPLOADED && $P .cache/JAX_CACHE_UPLOADED content/rl/runs/JAX_CACHE_UPLOADED
    ;;
esac
