# Post-E3a' benches (analysis/decode_overhead.md section 8), after the rollout probe queue
# (scripts/post_e3ap_probes.sh) has finished, so the chip is never shared:
#  M3  Tokamax RPA kernel alone: page 16/64/128 x table rows 64/32, decode / 1-page / empty calls
#  M2  engine alone: page 16/128 x max_num_seqs 64/32, seqs 4/16/32, ms per forward
#  M4  host time per engine step: M1's rollout config + --host_timing 200, 2 steps (no trace)
# Trainer with --host_timing is staged as probe/train_v5e_m4.py (+ probe/host_timing.py) and
# installed here, after the probes, so the probe queue's trainer is not changed under it.
#   nohup setsid bash /content/rl/probe/post_e3ap_benches.sh > /content/rl/runs/post_e3ap_benches.out 2>&1 &
R=/content/rl/runs; P=/content/rl/probe; V=/content/rl/venv_latest
L=$R/post_e3ap_benches.log; log() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
log "waiting for the probe queue and E3a' to finish"
while pgrep -f 'post_e3ap_probes.sh' > /dev/null || pgrep -f 'train_v5e.py' > /dev/null \
  || pgrep -f 'e3ap_resume_b.sh' > /dev/null; do sleep 20; done
[ -f $R/POST_E3AP_HOLD ] && { log "hold file present, stopping"; exit 0; }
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
