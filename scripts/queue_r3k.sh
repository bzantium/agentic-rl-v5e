# E1A 8x8 again: the first 8x8 attempt (e1a_v2_8x8_b) finished its rollout and then ran out of HBM
# in Tunix's step-0 eval loss pass (jit_pure_eval_step, 16.98 GiB of temporaries for a whole group of
# 8 games). In-training eval is off for E3 anyway, so --eval_every 0 passes no eval set.
R=/content/rl/runs
while pgrep -f 'train_v5e.py|p6_vanilla' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4
V2="--rollout_engine vanilla_v2 --v2_device_size_gib 5.0 --v2_max_num_seqs 64 --v2_max_batched_tokens 2048 --v2_num_scheduler_steps 8 --eval_every 0 --free_shm 1"
T=5400 bash /content/rl/v5e/run.sh $R/e1a_v2_8x8_c --num_steps 3 --batch_size 8 --num_generations 8 --stop_after_steps 1 $V2
echo done > $R/QUEUE_R3K_DONE
