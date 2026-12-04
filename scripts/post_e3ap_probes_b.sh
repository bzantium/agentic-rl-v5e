# Probe/bench queue, take 2 (runtime b1, 2026-12-04): pq_r1 was killed by the host guard at the end
# of its step-1 xprof trace (avail 9.3 -> 2.5 GiB in 20 s, RSS 36.8 GB after a cold compile). The
# first queue scripts are stopped with POST_E3AP_HOLD after pq_r2 (they can't be edited while they
# run). Changes, none of which touches what a probe computes:
#  - every run with TCMALLOC_AGGRESSIVE_DECOMMIT=true TCMALLOC_RELEASE_RATE=10 (gperftools returns
#    freed memory, e.g. compile-time buffers, to the OS)
#  - pq_r1 rerun as pq_r1b (its step-0 shapes are now in the compile cache)
#  - the benches run from here, after the probes, so the chip is never shared
# Patch 0009 and the probe trainer are already installed by the first queue.
#   nohup setsid bash /content/rl/probe/post_e3ap_probes_b.sh > /content/rl/runs/post_e3ap_probes_b.out 2>&1 &
R=/content/rl/runs; P=/content/rl/probe; V=/content/rl/venv_latest
L=$R/post_e3ap_probes.log; log() { echo "$(date -u +%FT%TZ) [b] $*" | tee -a $L; }
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
export TCMALLOC_AGGRESSIVE_DECOMMIT=true TCMALLOC_RELEASE_RATE=10
log "waiting for the first probe and bench scripts (${OLD_PIDS}) to exit"
for p in $OLD_PIDS; do while [ -d /proc/$p ]; do sleep 10; done; done
while pgrep -f 'train_v5e.py' > /dev/null; do sleep 10; done
rm -f $R/POST_E3AP_HOLD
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
probe pq_r1b --v2_device_size_gib 5.0 --max_concurrency 32 --v2_max_num_seqs 32 --v2_page_size 16
T1=$(step1 pq_r1b); T2=$(step1 pq_r2); PG=16; [ "$T2" -lt "$T1" ] && PG=128
log "R1b step1 ${T1}s, R2 step1 ${T2}s: page $PG for R3/R4"
probe pq_r3 --ple_host 1 --v2_device_size_gib 9.0 --max_concurrency 48 --v2_max_num_seqs 48 --v2_page_size $PG
probe pq_r4 --ple_host 1 --v2_device_size_gib 9.0 --max_concurrency 64 --v2_max_num_seqs 64 --v2_page_size $PG
log "probes done"
echo done > $R/POST_E3AP_PROBES_DONE
L=$R/post_e3ap_benches.log
mkdir -p $R/m3_rpa $R/m2_engine
# The model cache back in /dev/shm (a --free_shm run leaves a link to the disk copy), as run.sh does.
[ -L /dev/shm/hf ] && rm /dev/shm/hf
[ -d /dev/shm/hf/models--google--gemma-4-E2B-it ] || { mkdir -p /dev/shm/hf && cp -a /content/rl/hf/. /dev/shm/hf/; }
log "M3 start"
cd $P && timeout 2400 $V/bin/python m3_rpa_bench.py > $R/m3_rpa/stdout.log 2>&1
log "M3 exit $? : $(grep -c '^M3 {' $R/m3_rpa/stdout.log) cases, $(grep -c error $R/m3_rpa/stdout.log) errors"
for cfg in "16 64" "16 32" "128 32" "128 64"; do
  set -- $cfg
  [ -f $R/POST_E3AP_HOLD ] && { log "hold file present, stopping"; exit 0; }
  log "M2 page $1 max_num_seqs $2 start"
  cd $P && HF_HUB_CACHE=/dev/shm/hf HF_HUB_OFFLINE=1 timeout 3000 $V/bin/python m2_engine_bench.py $1 $2 \
    > $R/m2_engine/p$1_s$2.log 2>&1
  log "M2 page $1 max_num_seqs $2 exit $?: $(grep 'M2 result' $R/m2_engine/p$1_s$2.log | cut -c1-200 | tr '\n' ' ')"
done
[ -f $R/POST_E3AP_HOLD ] && { log "hold file present, stopping"; exit 0; }
cp /content/rl/v5e/train_v5e.py $P/train_v5e_pre_m4.py.bak
cp $P/train_v5e_m4.py /content/rl/v5e/train_v5e.py && cp $P/host_timing.py /content/rl/v5e/ && log "trainer with --host_timing installed"
log "M4 start"
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=3600 bash /content/rl/v5e/run.sh $R/pq_m4 \
  --num_steps 2 --stop_rule 0 --eval_every 0 --save_every 1000 --seed 42 --fp32_master 1 \
  --learning_rate 3e-5 --lr_end 3e-6 --rollout_engine vanilla_v2 --v2_num_scheduler_steps 8 \
  --free_shm 1 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 \
  --v2_max_batched_tokens 4096 --train_completion_bucket 2048 \
  --v2_device_size_gib 5.0 --max_concurrency 32 --v2_max_num_seqs 64 --v2_page_size 16 --host_timing 200
log "M4: $(tail -1 $R/pq_m4/stdout.log), $(grep -c host_timing $R/pq_m4/events.jsonl) host_timing events"
log "benches done"
echo done > $R/POST_E3AP_BENCHES_DONE
