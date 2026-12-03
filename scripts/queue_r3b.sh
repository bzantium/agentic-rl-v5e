# After queue_r3 (whose (e) and E1v runs stopped at the GRPOConfig API break): (e), then E1v.
R=/content/rl/runs
until [ -f $R/QUEUE_R3_DONE ]; do sleep 15; done
for d in e1e_naive_latest e1v_vanilla_shared; do [ -d $R/$d ] && mv $R/$d $R/${d}_try1_api_break; done
COMMON="--num_steps 3 --batch_size 1 --num_generations 2 --eval_every 1000 --stop_after_steps 2 --donate_model 1"
T=3600 bash /content/rl/v5e/run.sh $R/e1e_naive_latest $COMMON --timeshare naive --vllm_hbm_utilization 0.85
pkill -f EngineCore; sleep 5
T=3600 bash /content/rl/v5e/run.sh $R/e1v_vanilla_shared $COMMON --rollout_engine vanilla
echo done > $R/QUEUE_R3B_DONE
