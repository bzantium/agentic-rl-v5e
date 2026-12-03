# E1e2 at the recipe's size: vLLM 0.34 with the d2d time-share ((e2): vLLM's weights are deleted for
# training and rebuilt on the chip from the trainer's base + merged LoRA), the same full 8x8 step as
# e1a_v2_8x8_d (8 one-game train micro-steps, Tunix 0006; no in-training eval), for a measured
# full-step time on each engine. Starts after queue r3l's run.
R=/content/rl/runs
until [ -f $R/QUEUE_R3L_DONE ]; do sleep 15; done
while pgrep -f 'train_v5e.py|p6_vanilla' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
NUM_PRECOMPILE_WORKERS=4 T=7200 bash /content/rl/v5e/run.sh $R/e1e2_d2d_8x8 --num_steps 3 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 --stop_after_steps 1 --eval_every 0 --timeshare d2d --vllm_hbm_utilization 0.85 --free_shm 1
pkill -f EngineCore; sleep 5
echo done > $R/QUEUE_R3M_DONE
