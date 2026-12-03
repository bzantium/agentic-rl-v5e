# The 8x8 full step on both engines, after a fix folded into Tunix patch 0006: e1a_v2_8x8_d trained all 64 one-game
# micro-steps but never synced weights (the learner counted one micro-step per update_actor call,
# not one per slice, so with 8 slices per call it waited for 64 calls instead of 8). Same flags
# as e1a_v2_8x8_d and queue r3m.
R=/content/rl/runs
while pgrep -f 'train_v5e.py|p6_vanilla' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
V2="--rollout_engine vanilla_v2 --v2_device_size_gib 5.0 --v2_max_num_seqs 64 --v2_max_batched_tokens 2048 --v2_num_scheduler_steps 8 --eval_every 0 --free_shm 1"
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=5400 bash /content/rl/v5e/run.sh $R/e1a_v2_8x8_e --num_steps 3 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 --stop_after_steps 1 $V2
NUM_PRECOMPILE_WORKERS=4 T=7200 bash /content/rl/v5e/run.sh $R/e1e2_d2d_8x8 --num_steps 3 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 --stop_after_steps 1 --eval_every 0 --timeshare d2d --vllm_hbm_utilization 0.85 --free_shm 1
pkill -f EngineCore; sleep 5
echo done > $R/QUEUE_R3N_DONE
