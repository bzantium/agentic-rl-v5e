# Plan review, round 1 (P1), 2026-12-03

Three lens subagents (method, promise, scope) read the brief, plan, notes and probes independently.
No Workflow tool in this session; the skeptic step was done in the main session against the files
(verdicts below), not by separate skeptic agents, so every gap is marked `self` in the ledger.

| ledger id | lens | finding (short) | verdict |
|---|---|---|---|
| P1-1 | promise | headline compares held-out 9.4% with the training-curve ~95% | real: README says 9.4% is 32 held-out games; the curve starts near 0.2 |
| P1-2 | method, promise | Tunix's own `offload_to_cpu=True` is not a rung | real: train_planestrike.py sets it False; rl_cluster.py:904/950 move the rollout model per generate call |
| P1-3 | method | step-time estimate used 1,090 tok/s (16 requests); the recipe's 24 gives 734 | real; 64 requests give 1,281 (p3_u0.9.log) but need more KV than the 321k-token pool |
| P1-4 | method, promise | H4 tested at step 30 while the fallback cap reaches about 25; "flat" undefined | real |
| P1-5 | method, promise, scope | E4 lr sweep can't decide by win rate in 8 steps at 4 boards | real; "recipe lr is 3e-6" partly refuted: the script default is 3e-6, the README and blog command use 2e-6 |
| P1-6 | promise | bf16 merge of LoRA into vLLM may round the update away; check only after E3 | real: the recipe's own comment on bf16 and lr 1e-6 |
| P1-7 | method | E5 32 games too few (9.4% = 3/32, 95% CI about 2-25%) | real |
| P1-8 | method | warm P3 log missing from repo; 24-request dip may be batch padding to 32 | real at review time; log now committed (p3_u0.9.log) |
| P1-9 | scope | E3 100 steps is 66% of compute; H4 decided earlier | real |
| P1-10 | scope | E2 four settings; start-up and checkpoints are setup narration | real |
| P1-11 | scope | E1 rung (a) repeats P2; rung (d) not a memory rung; "final rung twice" | real, low |
