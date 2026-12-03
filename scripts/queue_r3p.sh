# vLLM (e2) at the recipe's 8x8 step, retry: e1e2_d2d_8x8 crashed at its first generate call
# because --free_shm deleted the /dev/shm checkpoint vLLM re-reads for its generation config
# (now a symlink to the disk copy). Runs after queue r3o.
R=/content/rl/runs
until [ -f $R/QUEUE_R3O_DONE ]; do sleep 15; done
while pgrep -f 'train_v5e.py|p6_vanilla' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
NUM_PRECOMPILE_WORKERS=4 T=7200 bash /content/rl/v5e/run.sh $R/e1e2_d2d_8x8_b --num_steps 2 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 --eval_every 0 --timeshare d2d --vllm_hbm_utilization 0.85 --free_shm 1
pkill -f EngineCore; sleep 5
echo done > $R/QUEUE_R3P_DONE
