#!/usr/bin/env bash
# From the laptop, after `.cache/colab.env` points at a fresh runtime: upload what the bootstrap
# and E3a need, then (separately, via execute_code) start bootstrap_runtime.sh and e3a_start.sh.
# Order: small files first so the bootstrap can start; then the compile cache and the E3a run
# folder (checkpoints, games.jsonl, events) from the mirror; then the JAX_CACHE_UPLOADED marker.
#   scripts/rebuild_runtime.sh small    # probe scripts, tunix tarball, v5e code, e3a flags
#   scripts/rebuild_runtime.sh big      # compile cache + e3a_v2 run folder, then the marker
#   scripts/rebuild_runtime.sh e3ap [CK] # E3a' after a loss (2026-12-04, runtime b1): queue files,
#       and the e3ap_v2 run folder staged with only ckpt CK (default 90), its games/events cut to
#       steps < CK (rows of later steps kept locally as pre_loss_*.jsonl); verify with `e3ap_md5`.
#   Tunix ref: TUNIX_REF (default v5e-fixes; E3a' ran e3917fff = patches up to 0008, not 0009).
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . .cache/colab.env; set +a
RID=$(grep -o 'COLAB_RUNTIME=[^ ]*' .cache/colab.env | cut -d= -f2); RID=${RID##*/}
P="python3 scripts/colab_put_tree.py"
case "$1" in
  small)
    git -C ../tunix-v5e archive --format=tar.gz -o "$PWD/.cache/tunix-v5e.tar.gz" "${TUNIX_REF:-v5e-fixes}"
    for f in scripts/bootstrap_runtime.sh results/probe/p0_install_latest.sh scripts/hostguard.sh \
             scripts/hostmon.sh scripts/e3a_start.sh .cache/tunix-v5e.tar.gz .cache/e3a_flags.txt; do
      $P "$f" "content/rl/probe/$(basename "$f")"
    done
    for f in rl/*.py rl/run.sh; do $P "$f" "content/rl/v5e/$(basename "$f")"; done
    ;;
  big)
    $P "${JAX_MIRROR:-.cache/jax_cache_mirror}" content/rl/.jax_cache
    M=$(ls -dt .cache/runs_mirror/*/e3a_v2 2>/dev/null | head -1 || true)
    if [ -n "$M" ]; then
      $P "$M" content/rl/runs/e3a_v2
    fi
    echo uploaded > .cache/JAX_CACHE_UPLOADED && $P .cache/JAX_CACHE_UPLOADED content/rl/runs/JAX_CACHE_UPLOADED
    ;;
  e3ap)
    CK=${2:-90}; A7=.cache/runs_mirror/agrl-v5e-a7; S=.cache/stage_$RID; rm -rf "$S"; mkdir -p "$S/e3ap_v2/ckpt/actor"
    git -C ../tunix-v5e show c2a7f2ed:tunix/rl/rl_cluster.py > "$S/rl_cluster.py"   # patch 0009, probes only
    for f in scripts/post_e3ap_probes.sh scripts/post_e3ap_benches.sh scripts/b1_queue.sh \
             probes/m2_engine_bench.py probes/m3_rpa_bench.py rl/host_timing.py "$S/rl_cluster.py"; do
      $P "$f" "content/rl/probe/$(basename "$f")"
    done
    for n in train_v5e_e5b train_v5e_pg train_v5e_m4; do $P rl/train_v5e.py "content/rl/probe/$n.py"; done
    cp -al "$A7/e3ap_v2/ckpt/actor/$CK" "$S/e3ap_v2/ckpt/actor/"
    for f in switch_flags_step5.txt tunix_md5_baseline.txt wandb_id.txt stdout.log stdout_to_stop63.log \
             stdout_steps0-4.log events_steps0-4.jsonl; do cp "$A7/e3ap_v2/$f" "$S/e3ap_v2/$f.a7" 2>/dev/null || true; done
    for f in switch_flags_step5.txt tunix_md5_baseline.txt wandb_id.txt; do mv "$S/e3ap_v2/$f.a7" "$S/e3ap_v2/$f"; done
    for f in games events gen_calls kv_stats; do
      python3 scripts/split_by_step.py "$A7/e3ap_v2/$f.jsonl" "$CK" "$S/e3ap_v2/$f.jsonl" "$A7/e3ap_v2/pre_loss_${f}_steps${CK}plus.jsonl"
    done
    (cd "$S/e3ap_v2/ckpt/actor/$CK" && find . -type f | sort | xargs md5sum) > "$S/ckpt${CK}.md5"
    $P "$S/e3ap_v2" content/rl/runs/e3ap_v2
    $P "$S/ckpt${CK}.md5" "content/rl/runs/ckpt${CK}.md5"
    # Compile cache of the same Tunix sources (mirror_jax_cache.sh, JAX_MIRROR=.cache/jax_cache_mirror_b1
    # for e3917fff): without it the first resumed step recompiles for ~30 min (b1, 2026-12-04).
    [ -d "${JAX_MIRROR:-.cache/jax_cache_mirror_b1}" ] && $P "${JAX_MIRROR:-.cache/jax_cache_mirror_b1}" content/rl/.jax_cache
    echo "uploaded ckpt $CK"
    ;;
esac
