# (e) again after E1v, with the host-RAM cuts: /dev/shm checkpoint freed after load, gc +
# malloc_trim, fewer parallel warm-up compiles. The previous attempt was killed by hostguard at the
# first switch (MemAvailable 142 MiB, trainer RSS 45.6 GB).
R=/content/rl/runs
until [ -f $R/QUEUE_R3V_DONE ]; do sleep 15; done
[ -d $R/e1e_naive_latest ] && mv $R/e1e_naive_latest $R/e1e_naive_latest_try2_host_oom
COMMON="--num_steps 3 --batch_size 1 --num_generations 2 --eval_every 1000 --stop_after_steps 2 --donate_model 1"
NUM_PRECOMPILE_WORKERS=4 T=3600 bash /content/rl/v5e/run.sh $R/e1e_naive_latest $COMMON --timeshare naive --vllm_hbm_utilization 0.85 --free_shm 1
pkill -f EngineCore
echo done > $R/QUEUE_R3C_DONE
