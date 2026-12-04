# Post-E3a' probe queue (journal "Post-E3a' probe queue"): one fix at a time, 2 steps each, seed 42,
# fp32 master, lr 3e-5, padding cut 2048, fresh run dir, a 3 s xprof trace 60 s into warm step 1.
#  M1  E3a' config (page 16, seqs 64, c32, 5 GiB KV, PLE on chip): baseline + clean trace
#  R1  M1 + --v2_max_num_seqs 32                         (fix 2: seqs = concurrency)
#  R2  R1 + --v2_page_size 128                           (fix 1: KV page size)
#  R3  best of R1/R2 + PLE on host, 9 GiB KV, c48/seqs 48 (host PLE + concurrency)
#  R4  R3 with c64/seqs 64
# 1. waits until E3a' (train_v5e.py, e3ap_resume_b.sh) has exited
# 2. installs Tunix patch 0009 (rl_cluster only, not in the jitted forward) and the trainer with
#    --v2_page_size (staged as probe/train_v5e_pg.py)
#   nohup setsid bash /content/rl/probe/post_e3ap_probes.sh > /content/rl/runs/post_e3ap_probes.out 2>&1 &
R=/content/rl/runs; P=/content/rl/probe; V=/content/rl/venv_latest
L=$R/post_e3ap_probes.log; log() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
log "waiting for E3a' to exit"
while pgrep -f 'train_v5e.py' > /dev/null || pgrep -f 'e3ap_resume_b.sh' > /dev/null; do sleep 15; done
log "E3a' exited: $(tail -1 $R/e3ap_v2/stdout.log)"
[ -f $R/POST_E3AP_HOLD ] && { log "hold file present, stopping before probes"; exit 0; }
SP=$($V/bin/python -c "import tunix,os;print(os.path.dirname(tunix.__file__))")
cp $SP/rl/rl_cluster.py $P/rl_cluster_pre0009.py.bak
cp $P/rl_cluster.py $SP/rl/ && log "patch 0009 installed"
cp /content/rl/v5e/train_v5e.py $P/train_v5e_pre_pg.py.bak
cp $P/train_v5e_pg.py /content/rl/v5e/train_v5e.py && log "trainer with --v2_page_size installed"
COMMON="--num_steps 2 --stop_rule 0 --eval_every 0 --save_every 1000 --seed 42 --fp32_master 1 \
  --learning_rate 3e-5 --lr_end 3e-6 --rollout_engine vanilla_v2 --v2_num_scheduler_steps 8 \
  --free_shm 1 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 \
  --v2_max_batched_tokens 4096 --train_completion_bucket 2048 --xprof_at 1:60:3"
probe() {  # name, flags...
  local n=$1; shift
  [ -f $R/POST_E3AP_HOLD ] && { log "hold file present, skipping $n"; return; }
  log "probe $n start: $*"
  env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=3600 bash /content/rl/v5e/run.sh $R/$n \
    $COMMON "$@"
  log "probe $n: $(tail -1 $R/$n/stdout.log)"
}
step1() {  # warm step-1 time of a probe, or 99999
  $V/bin/python - "$R/$1/events.jsonl" <<'PY'
import json, sys
t = 99999
try:
    for l in open(sys.argv[1]):
        r = json.loads(l)
        if r.get("event") == "step_end" and r.get("step") == 1 and r.get("global_step_time_s"):
            t = r["global_step_time_s"]
except OSError:
    pass
print(int(t))
PY
}
probe pq_m1 --v2_device_size_gib 5.0 --max_concurrency 32 --v2_max_num_seqs 64 --v2_page_size 16
probe pq_r1 --v2_device_size_gib 5.0 --max_concurrency 32 --v2_max_num_seqs 32 --v2_page_size 16
probe pq_r2 --v2_device_size_gib 5.0 --max_concurrency 32 --v2_max_num_seqs 32 --v2_page_size 128
T1=$(step1 pq_r1); T2=$(step1 pq_r2); PG=16; [ "$T2" -lt "$T1" ] && PG=128
log "R1 step1 ${T1}s, R2 step1 ${T2}s: page $PG for R3/R4"
probe pq_r3 --ple_host 1 --v2_device_size_gib 9.0 --max_concurrency 48 --v2_max_num_seqs 48 --v2_page_size $PG
probe pq_r4 --ple_host 1 --v2_device_size_gib 9.0 --max_concurrency 64 --v2_max_num_seqs 64 --v2_page_size $PG
log "queue done"
echo done > $R/POST_E3AP_PROBES_DONE
