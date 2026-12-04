# Runtime b1 (created 2026-12-04 14:46:48 UTC) after the loss of a7: E3a' from ckpt 90 to step 100,
# then E5 (base, step-100 adapter), then the probe and bench queues (proposal A dropped).
#  1. waits for BOOTSTRAP_DONE and runs/CKPT_VERIFIED (ckpt 90 md5 checked against the laptop's)
#  2. E3a': --resume 1 from ckpt 90, flags and seed as e3ap_resume_c.sh (+ switch_flags_step5.txt)
#  3. E5 as in e5_A_then_queues.sh (guards: --eval_expect_step 0 / 100, eval_only_end)
#  4. post_e3ap_probes.sh, then post_e3ap_benches.sh (they wait for each other)
# Lifetime: Colab Pro runtimes end at ~24 h (a7: 24 h 02 min). A job is not started if the runtime
# would be older than 23 h by its estimated end; age is logged at every stage, "WARN 22h" past 22 h.
# runs/B1_HOLD stops it before the next stage.
#   nohup setsid bash /content/rl/probe/b1_queue.sh > /content/rl/runs/b1_queue.out 2>&1 &
R=/content/rl/runs; P=/content/rl/probe; CREATED=${CREATED:-1796395608}  # 2026-12-04T14:46:48Z
L=$R/b1_queue.log; log() { echo "$(date -u +%FT%TZ) [age $(age_h)h] $*" | tee -a $L; }
age_h() { awk -v n=$(date +%s) -v c=$CREATED 'BEGIN{printf "%.2f", (n-c)/3600}'; }
fits() {  # hours the next stage needs; 0 if it ends before 23 h of age
  awk -v a=$(age_h) -v h=$1 'BEGIN{exit !(a + h <= 23)}' || { log "not starting $2: age + ${1}h > 23h"; exit 1; }
  awk -v a=$(age_h) 'BEGIN{exit !(a >= 22)}' && log "WARN 22h: runtime age past 22 h"
  [ -f $R/B1_HOLD ] && { log "B1_HOLD present, stopping before $2"; exit 0; }
}
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
log "waiting for BOOTSTRAP_DONE and CKPT_VERIFIED"
until [ -f $R/BOOTSTRAP_DONE ] && [ -f $R/CKPT_VERIFIED ]; do sleep 20; done
fits 2 "E3a' resume"
FLAGS="$(cat $R/e3ap_v2/switch_flags_step5.txt)"
log "E3a' resume from ckpt $(ls $R/e3ap_v2/ckpt/actor | sort -n | tail -1) with --stop_rule 0 and: $FLAGS"
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=86400 bash /content/rl/v5e/run.sh $R/e3ap_v2 \
  --resume 1 --num_steps 100 --stop_rule 0 --eval_every 0 --save_every 5 --seed 42 \
  --fp32_master 1 --learning_rate 3e-5 --lr_end 3e-6 \
  --rollout_engine vanilla_v2 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 \
  --free_shm 1 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 $FLAGS
log "E3a' exited: $(tail -1 $R/e3ap_v2/stdout.log)"
echo done > $R/E3AP_EXITED
[ -f $R/e3ap_v2/ckpt/actor/100/commit_success.txt ] || { log "no committed ckpt 100; stopping"; exit 1; }
fits 2 E5
cp $P/train_v5e_e5b.py /content/rl/v5e/train_v5e.py && log "trainer with --eval_only installed (same file)"
EV="--eval_only 1 --num_eval_boards 32 --num_generations 4 --batch_size 8 --num_steps 100 \
  --stop_rule 0 --eval_every 0 --save_every 1000 --seed 42 --fp32_master 1 --learning_rate 3e-5 \
  --lr_end 3e-6 --rollout_engine vanilla_v2 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 \
  --free_shm 1 --train_micro_batch_splits 8 --v2_device_size_gib 5.0 --max_concurrency 32 \
  --v2_max_batched_tokens 4096 --train_completion_bucket 2048"
log "e5_base start"
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=3600 bash /content/rl/v5e/run.sh $R/e5_base $EV --eval_expect_step 0
log "e5_base: $(tail -1 $R/e5_base/stdout.log), $(grep -c '"split": "eval"' $R/e5_base/games.jsonl 2>/dev/null) eval games"
grep -q '"eval_only_end"' $R/e5_base/events.jsonl || { log "e5_base failed (no eval_only_end); stopping"; exit 1; }
mkdir -p $R/e5_final/ckpt/actor
cp -a $R/e3ap_v2/ckpt/actor/100 $R/e5_final/ckpt/actor/
log "e5_final start (ckpt 100 copied)"
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=3600 bash /content/rl/v5e/run.sh $R/e5_final $EV --resume 1 --eval_expect_step 100
log "e5_final: $(tail -1 $R/e5_final/stdout.log), $(grep -c '"split": "eval"' $R/e5_final/games.jsonl 2>/dev/null) eval games"
grep -q '"eval_only_end"' $R/e5_final/events.jsonl || { log "e5_final failed (no eval_only_end); stopping"; exit 1; }
echo done > $R/E5_DONE
fits 5 "probe and bench queues"
rm -f $R/POST_E3AP_HOLD $R/POST_E3AP_PROBES_DONE
log "starting the probe queue, then the bench queue"
nohup setsid bash $P/post_e3ap_probes.sh > $R/post_e3ap_probes.out 2>&1 &
sleep 30
nohup setsid bash $P/post_e3ap_benches.sh > $R/post_e3ap_benches.out 2>&1 &
log "queues started"
while pgrep -f post_e3ap_ > /dev/null; do
  awk -v a=$(age_h) 'BEGIN{exit !(a >= 22)}' && { log "WARN 22h: queues still running"; sleep 1800; }
  sleep 300
done
log "queues done: probes $(cat $R/POST_E3AP_PROBES_DONE 2>/dev/null), benches $(cat $R/POST_E3AP_BENCHES_DONE 2>/dev/null)"
