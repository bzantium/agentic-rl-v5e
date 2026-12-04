# E3a' resume from the step-5 checkpoint after the PLE-on-host probe failed at engine start (KV pool
# allocation OOM, 709 MiB free). Rollout config as steps 0-4 (c32, b4096, 5 GiB KV, PLE on chip);
# train padding cut to 2,048-token buckets (patch 0008, exact); a 4 s xprof trace 60 s into the
# second step after the resume (decode at 32 in flight).
#   nohup setsid bash /content/rl/probe/e3ap_resume_b.sh > /content/rl/runs/e3ap_resume_b.out 2>&1 &
R=/content/rl/runs
while pgrep -f 'train_v5e.py' > /dev/null; do sleep 5; done
export JAX_COMPILATION_CACHE_DIR=/content/rl/.jax_cache
FLAGS="--v2_device_size_gib 5.0 --max_concurrency 32 --v2_max_batched_tokens 4096 --train_completion_bucket 2048"
echo "$(date -u +%FT%TZ) resume e3ap_v2 at ckpt 5 with: $FLAGS --xprof_at 1:60:4" >> $R/e3ap_switch.log
echo "$FLAGS" > $R/e3ap_v2/switch_flags_step5.txt
env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 T=86400 bash /content/rl/v5e/run.sh $R/e3ap_v2 \
  --resume 1 --num_steps 100 --stop_rule 1 --eval_every 0 --save_every 5 --seed 42 \
  --fp32_master 1 --learning_rate 3e-5 --lr_end 3e-6 \
  --rollout_engine vanilla_v2 --v2_max_num_seqs 64 --v2_num_scheduler_steps 8 \
  --free_shm 1 --batch_size 8 --num_generations 8 --train_micro_batch_splits 8 $FLAGS --xprof_at 1:60:4
echo done > $R/E3AP_EXITED
