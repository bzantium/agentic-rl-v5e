# E3a' to the full 100 steps (user, 2026-12-04 09:40): if the stop rule ends e3ap_resume_b.sh before
# step 100, resume at once from the checkpoint the stop rule saved, with --stop_rule 0 and every
# other flag identical (same --num_steps 100, lr schedule, seed, rollout/train flags). The one
# difference besides --stop_rule: no --xprof_at (a trace, not a training setting).
# Refuses to resume if the Tunix sources or the trainer changed since the baseline taken at 09:40
# (tunix_md5_baseline.txt), since a changed source misses the compile cache (~20 min recompile)
# and would not be the same run.
#   nohup setsid bash /content/rl/probe/e3ap_resume_c.sh > /content/rl/runs/e3ap_resume_c.out 2>&1 &
R=/content/rl/runs; V=/content/rl/venv_latest
L=$R/e3ap_switch.log; log() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
SP=$V/lib/python3.12/site-packages/tunix
sums() { (cd $SP && find . -name '*.py' | sort | xargs md5sum; md5sum /content/rl/v5e/*.py /content/rl/v5e/run.sh) | md5sum | cut -d' ' -f1; }
B=$R/e3ap_v2/tunix_md5_baseline.txt
[ -f $B ] || sums > $B
log "resume_c armed (sources $(cat $B))"
while pgrep -f 'e3ap_resume_b.sh' > /dev/null; do sleep 10; done
while pgrep -f 'train_v5e.py --run_dir /content/rl/runs/e3ap_v2' > /dev/null; do sleep 5; done
if ! grep -q '"stop_rule_exit"' $R/e3ap_v2/events.jsonl; then
  log "resume_c: E3a' ended without a stop-rule exit ($(tail -1 $R/e3ap_v2/stdout.log)); not resuming"
  exit 0
fi
CK=$(ls $R/e3ap_v2/ckpt/actor | grep -E '^[0-9]+$' | sort -n | tail -1)
[ -f $R/e3ap_v2/ckpt/actor/$CK/commit_success.txt ] || { log "resume_c: ckpt $CK not committed; not resuming"; exit 1; }
[ "$CK" -ge 100 ] && { log "resume_c: ckpt $CK >= 100; done"; exit 0; }
NOW=$(sums)
[ "$NOW" = "$(cat $B)" ] || { log "resume_c: sources changed ($NOW vs $(cat $B)); not resuming"; exit 1; }
cp $R/e3ap_v2/stdout.log $R/e3ap_v2/stdout_to_stop${CK}.log
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
FLAGS="$(cat $R/e3ap_v2/switch_flags_step5.txt)"
log "resume_c: stop rule fired, resuming e3ap_v2 from ckpt $CK with --stop_rule 0 and: $FLAGS"
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=86400 bash /content/rl/v5e/run.sh $R/e3ap_v2 \
  --resume 1 --num_steps 100 --stop_rule 0 --eval_every 0 --save_every 5 --seed 42 \
  --fp32_master 1 --learning_rate 3e-5 --lr_end 3e-6 \
  --rollout_engine vanilla_v2 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 \
  --free_shm 1 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 $FLAGS
log "resume_c: E3a' exited: $(tail -1 $R/e3ap_v2/stdout.log)"
echo done > $R/E3AP_C_EXITED
