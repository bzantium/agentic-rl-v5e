# Round 3: the Gate A probes again on venv_latest, one after another (the chip is used by one at a time).
R=/content/rl/runs/latest_probes; mkdir -p $R
P=/content/rl/probe/p_run.sh
T=900 bash $P p2_load_actor.py bf16 > $R/p2_bf16.log
T=900 bash $P p4b_step_memory.py 2048 fwd fwd_donate grad grad_donate split_run > $R/p4b_c2048.log
T=900 bash $P p4b_step_memory.py 11776 split_run > $R/p4b_c11776.log
T=1800 bash $P p3_vllm_alone.py 0.9 16384 > $R/p3_u0.9.log
pkill -f EngineCore || true
echo done > $R/DONE
