# After queue r3q. Replaces queue r3r (its c64 + host-tier run is on hold).
# Why: at c32 the KV pool peaked at 34-36 % with zero preemptions, so c64 should reach ~70 %, not
# overflow. The slow c64 run (spd_v2_c64) may instead have been compiles of new 64-sequence shapes
# landing mid-rollout and/or the 2,048-token per-step budget shared by 64 sequences (prefill of
# long game histories queues behind it). These runs carry kv_stats (prefill tokens, preemptions,
# occupancy). Step 0 pays the compiles; step 1 runs with every shape already compiled in-process,
# so step 1 is the measurement. 2048 first (its shapes are in the persistent cache from
# spd_v2_c64), then larger budgets.
# Then the PLE-on-host bench and the vLLM (e2) 8x8 retry from r3r.
R=/content/rl/runs
until [ -f $R/QUEUE_R3Q_DONE ]; do sleep 15; done
while pgrep -f 'train_v5e.py|p6_vanilla' > /dev/null; do sleep 15; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
V2="--rollout_engine vanilla_v2 --v2_device_size_gib 5.0 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 --eval_every 0 --free_shm 1 --batch_size 8 --num_generations 8 --max_concurrency 64 --train_micro_batch_splits 8"
for B in 2048 4096 8192; do
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=5400 bash /content/rl/v5e/run.sh $R/spd_v2_c64_b$B --num_steps 2 --v2_max_batched_tokens $B $V2
done
timeout 1200 /content/rl/venv_latest/bin/python /content/rl/probe/ple_host_bench.py $R/ple_host_bench.jsonl > $R/ple_host_bench.log 2>&1
NUM_PRECOMPILE_WORKERS=4 T=7200 bash /content/rl/v5e/run.sh $R/e1e2_d2d_8x8_b --num_steps 2 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 --eval_every 0 --timeshare d2d --vllm_hbm_utilization 0.85 --free_shm 1
echo done > $R/QUEUE_R3S_DONE
