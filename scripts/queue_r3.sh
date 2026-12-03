# Round 3 queue on the latest stack, one job on the chip at a time (resume after runtime losses):
# 1) E1 (e) naive time-sharing with the donated train step, 2) E1v: Tunix's vanilla engine with one
# shared copy, 3) P3 on vLLM 0.34 at the recipe's max_model_len 12,544 (like-for-like with 0.29).
R=/content/rl/runs; P=/content/rl/probe/p_run.sh
mkdir -p $R/latest_probes
COMMON="--num_steps 3 --batch_size 1 --num_generations 2 --eval_every 1000 --stop_after_steps 2 --donate_model 1"
T=3600 bash /content/rl/v5e/run.sh $R/e1e_naive_latest $COMMON --timeshare naive --vllm_hbm_utilization 0.85
pkill -f EngineCore; sleep 5
T=3600 bash /content/rl/v5e/run.sh $R/e1v_vanilla_shared $COMMON --rollout_engine vanilla
pkill -f EngineCore; sleep 5
T=1800 bash $P p3_vllm_alone.py 0.9 12544 > $R/latest_probes/p3_u0.9_len12544.log
pkill -f EngineCore
echo queue_done > $R/QUEUE_R3_DONE
