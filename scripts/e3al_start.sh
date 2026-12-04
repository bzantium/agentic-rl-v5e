# E3a-lr (option A of the step-20 gate, user decision 2026-12-04): the E3a' setup restarted from
# step 0 with LoRA lr 1e-4 (cosine to 1e-5); fp32 master on, same seed, rollout and train config
# as E3a' from its step 5 (c32, b4096, 5 GiB KV, PLE on chip, padding cut 2048). E3a' (lr 3e-5)
# stays as the lr control. Started only after E3a' stopped at its step-20 checkpoint.
#   nohup setsid bash /content/rl/probe/e3al_start.sh > /content/rl/runs/e3al_start.out 2>&1 &
R=/content/rl/runs
while pgrep -f 'train_v5e.py' > /dev/null; do sleep 5; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
RESUME=0; [ -d $R/e3al_v2/ckpt/actor ] && ls $R/e3al_v2/ckpt/actor | grep -q '^[0-9]' && RESUME=1
echo "$(date -u +%FT%TZ) start e3al_v2 resume=$RESUME" >> $R/e3al_start.log
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=86400 bash /content/rl/v5e/run.sh $R/e3al_v2 \
  --resume $RESUME --num_steps 100 --stop_rule 1 --eval_every 0 --save_every 5 --seed 42 \
  --fp32_master 1 --learning_rate 1e-4 --lr_end 1e-5 \
  --rollout_engine vanilla_v2 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 \
  --free_shm 1 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 \
  --v2_device_size_gib 5.0 --max_concurrency 32 --v2_max_batched_tokens 4096 --train_completion_bucket 2048
echo done > $R/E3AL_EXITED
