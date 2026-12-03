# E1A again after the first attempt: every vanilla_v2 step shape compiled for about 90 s, the
# persistent cache never hit (the KV page count changes per run), and host RSS grew about 2.6 GB per
# compile until hostguard killed the run at 18:09. Changes: a fixed 5 GiB KV pool (Tunix patch 0005)
# so the cache keys repeat, tcmalloc to test whether the RSS growth is glibc heap retention, and
# --free_shm 1 for 9.6 GB more headroom.
R=/content/rl/runs
while pgrep -f 'train_v5e.py|p6_vanilla' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4
V2="--rollout_engine vanilla_v2 --v2_device_size_gib 5.0 --v2_max_num_seqs 64 --v2_max_batched_tokens 2048 --v2_num_scheduler_steps 8 --eval_every 1000 --free_shm 1"
T=3600 bash /content/rl/v5e/run.sh $R/e1a_v2_small_b --num_steps 3 --batch_size 1 --num_generations 2 --stop_after_steps 1 $V2
T=5400 bash /content/rl/v5e/run.sh $R/e1a_v2_8x8_b --num_steps 3 --batch_size 8 --num_generations 8 --stop_after_steps 1 $V2
echo done > $R/QUEUE_R3J_DONE
