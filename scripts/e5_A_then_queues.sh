# E5 after E3a' reaches step 100, then proposal A, then the probe and bench queues (user, 2026-12-04):
#  1. waits until E3a' has ended (no trainer, resume_b / resume_c gone) with ckpt 100 committed
#  2. installs the trainer with --eval_only (staged as probe/train_v5e_e5b.py)
#  3. e5_base: the zero-initialised LoRA (= the base model) on the held-out boards
#     e5_final: the step-100 adapter (ckpt 100 copied into the run dir, --resume 1), same boards
#     32 boards x 4 games each (seed offset 10,000,000), temperature 0.7, E3a''s rollout config
#  4. A (user-approved 11:55): LoRA lr 1e-4 constant, branched from E3a''s ckpt 60 into a new run
#     dir (e3ap_lrA; e3ap_v2 is never written), 20 steps (60-79, the same boards as E3a' 60-79),
#     every other flag as E3a'; A_HOLD stops it before it starts; entropy/invalid watched by the agent
#  5. removes runs/POST_E3AP_HOLD and starts post_e3ap_probes.sh, then post_e3ap_benches.sh
#   nohup setsid bash /content/rl/probe/e5_A_then_queues.sh > /content/rl/runs/e5_A_then_queues.out 2>&1 &
R=/content/rl/runs; P=/content/rl/probe
L=$R/e5_then_queues.log; log() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
log "waiting for E3a' to reach step 100 and exit"
while pgrep -f 'e3ap_resume_b.sh' > /dev/null || pgrep -f 'e3ap_resume_c.sh' > /dev/null \
  || pgrep -f 'train_v5e.py' > /dev/null; do sleep 20; done
if [ ! -f $R/e3ap_v2/ckpt/actor/100/commit_success.txt ]; then
  log "no committed ckpt 100 ($(ls $R/e3ap_v2/ckpt/actor | sort -n | tail -1) is the latest); stopping"
  exit 1
fi
log "E3a' done: $(tail -1 $R/e3ap_v2/stdout.log)"
[ -f $R/E5_HOLD ] && { log "E5_HOLD present, stopping"; exit 0; }
cp /content/rl/v5e/train_v5e.py $P/train_v5e_pre_e5.py.bak
cp $P/train_v5e_e5b.py /content/rl/v5e/train_v5e.py && log "trainer with --eval_only installed"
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
for f in $R/e3ap_v2/ckpt/actor/*; do [ -f "$f" ] && cp -a "$f" $R/e5_final/ckpt/actor/; done
log "e5_final start (ckpt 100 copied)"
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=3600 bash /content/rl/v5e/run.sh $R/e5_final $EV --resume 1 --eval_expect_step 100
log "e5_final: $(tail -1 $R/e5_final/stdout.log), $(grep -c '"split": "eval"' $R/e5_final/games.jsonl 2>/dev/null) eval games"
grep -q '"eval_only_end"' $R/e5_final/events.jsonl || { log "e5_final failed (no eval_only_end); stopping"; exit 1; }
echo done > $R/E5_DONE
[ -f $R/A_HOLD ] && { log "A_HOLD present, stopping before A"; exit 0; }
mkdir -p $R/e3ap_lrA/ckpt/actor
# ckpt 60 was copied to /content/rl/ckpt_keep at 11:51 (the run keeps only its last two checkpoints).
cp -a /content/rl/ckpt_keep/e3ap_v2_actor/60 $R/e3ap_lrA/ckpt/actor/ 2>/dev/null \
  && [ -f $R/e3ap_lrA/ckpt/actor/60/commit_success.txt ] || { log "ckpt 60 copy missing; stopping before A"; exit 1; }
for f in $R/e3ap_v2/ckpt/actor/*; do [ -f "$f" ] && cp -a "$f" $R/e3ap_lrA/ckpt/actor/; done
log "A start: e3ap_lrA from ckpt 60, lr 1e-4 constant, to step 80"
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=21600 bash /content/rl/v5e/run.sh $R/e3ap_lrA \
  --resume 1 --num_steps 80 --stop_rule 0 --eval_every 0 --save_every 5 --seed 42 \
  --fp32_master 1 --learning_rate 1e-4 --lr_end 1e-4 --lr_decay none \
  --rollout_engine vanilla_v2 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 \
  --free_shm 1 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 \
  --v2_device_size_gib 5.0 --max_concurrency 32 --v2_max_batched_tokens 4096 --train_completion_bucket 2048
log "A exited: $(tail -1 $R/e3ap_lrA/stdout.log)"
echo done > $R/A_DONE
[ -f $R/E5_HOLD ] && { log "E5_HOLD present, not starting the queues"; exit 0; }
rm -f $R/POST_E3AP_HOLD $R/POST_E3AP_PROBES_DONE
log "starting the probe queue, then the bench queue"
nohup setsid bash $P/post_e3ap_probes.sh > $R/post_e3ap_probes.out 2>&1 &
sleep 30
nohup setsid bash $P/post_e3ap_benches.sh > $R/post_e3ap_benches.out 2>&1 &
log "queues started"
