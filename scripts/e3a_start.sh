# Start or resume E3a on the current runtime once the bootstrap and the compile-cache upload are
# done. Flags in /content/rl/probe/e3a_flags.txt (the speed sweep's pick, journaled). With a
# checkpoint in runs/e3a_v2/ckpt (uploaded from the mirror) it resumes from it (--resume 1).
#   nohup setsid bash /content/rl/probe/e3a_start.sh > /content/rl/runs/e3a_start.log 2>&1 &
R=/content/rl/runs
until [ -f $R/BOOTSTRAP_DONE ] && [ -f $R/JAX_CACHE_UPLOADED ]; do sleep 15; done
while pgrep -f 'train_v5e.py' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
FLAGS=$(cat /content/rl/probe/e3a_flags.txt)
RESUME=0; [ -d $R/e3a_v2/ckpt/actor ] && ls $R/e3a_v2/ckpt/actor | grep -q '^[0-9]' && RESUME=1
echo "$(date -u +%FT%TZ) start e3a_v2 resume=$RESUME flags: $FLAGS" >> $R/e3a_start.log
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=86400 bash /content/rl/v5e/run.sh $R/e3a_v2 \
  --resume $RESUME --num_steps 100 --stop_rule 1 --eval_every 0 --save_every 5 --seed 42 \
  --rollout_engine vanilla_v2 --v2_device_size_gib 5.0 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 \
  --free_shm 1 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 $FLAGS
echo done > $R/E3A_EXITED
