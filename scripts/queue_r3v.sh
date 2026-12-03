# E1v at the recipe's step size: 8 boards x 8 games, max_concurrency 24, one step, to measure
# vanilla rollout tok/s at the batch it really runs (gen_stats), rollout and train time per step.
R=/content/rl/runs
[ -d $R/e1v_vanilla_8x8 ] && mv $R/e1v_vanilla_8x8 $R/e1v_vanilla_8x8_try1_eval_oom
T=3000 bash /content/rl/v5e/run.sh $R/e1v_vanilla_8x8 --num_steps 3 --batch_size 8 --num_generations 8 --eval_every 1000 --stop_after_steps 1 --split_step 1 --rollout_engine vanilla
echo done > $R/QUEUE_R3V_DONE
