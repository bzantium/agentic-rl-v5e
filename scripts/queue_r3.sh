# Round 3 queue on the latest stack, one job on the chip at a time:
# 1) the remaining Gate A probes, 2) E1 (e) naive time-sharing with the donated train step,
# 3) E1v: Tunix's vanilla engine with one shared copy. Each job's stdout under /content/rl/runs.
R=/content/rl/runs; P=/content/rl/probe/p_run.sh
mkdir -p $R/latest_probes
T=1200 bash $P p4b_step_memory.py 11776 grad_donate split_run > $R/latest_probes/p4b_c11776.log
T=1800 bash $P p3_vllm_alone.py 0.9 16384 > $R/latest_probes/p3_u0.9.log
pkill -f EngineCore; sleep 5
COMMON="--num_steps 3 --batch_size 1 --num_generations 2 --eval_every 1000 --stop_after_steps 2 --donate_model 1"
T=3600 bash /content/rl/v5e/run.sh $R/e1e_naive_latest $COMMON --timeshare naive --vllm_hbm_utilization 0.85
pkill -f EngineCore; sleep 5
T=3600 bash /content/rl/v5e/run.sh $R/e1v_vanilla_shared $COMMON --rollout_engine vanilla
echo queue_done > $R/QUEUE_R3_DONE
