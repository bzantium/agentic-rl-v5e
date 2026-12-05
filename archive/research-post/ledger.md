# Review ledger

| id | stage | kind | sev | where | claim | verified | action | status |
|---|---|---|---|---|---|---|---|---|
| P1-1 | plan | text | high | body | Promise mixes held-out (9.4%) and training-curve (~95%) win rates | self | Promise as two like-for-like pairs: train win rate at step k vs the published curve at k; held-out base vs final on v5e, same boards | done (brief) |
| P1-2 | plan | experiment | high | body | Tunix's `offload_to_cpu=True` is the obvious first try for time-sharing and is not a rung | self | E1 rung (c0): LoRA + vLLM + `offload_to_cpu=True`, unpatched; its outcome motivates any custom scheme | done (plan) |
| P1-3 | plan | experiment | high | body | Step-time estimate optimistic (16-request rate; recipe's 24 gives 734 tok/s) | self | Estimate redone with 734-1,281 tok/s; E3 length set from E2's measured step | done (plan) |
| P1-4 | plan | text | high | body | H4 checked at step 30 beyond what the 40-unit cap reaches; "flat" undefined | self | H4 at the step the cap reaches (30-50), flat = smoothed train win rate gains < 0.10 over steps 0-20 (per-step SD about 0.06 at 64 games) | done (brief) |
| P1-5 | plan | experiment | medium | repo | E4 can't pick an lr by win rate in 8 steps at 4 boards | self | E4: 3 steps each at 2e-6 and 2e-5, 8 boards; decide by clip fraction, mean abs logp change and LoRA update norm, not win rate | done (plan) |
| P1-6 | plan | experiment | medium | repo | bf16 merge into vLLM may round the LoRA delta away | self | Merge from the base kept on host (not cumulative); in E1's last rung record share of changed bf16 weights and vLLM-vs-trainer logp diff | done (plan) |
| P1-7 | plan | experiment | medium | repo | E5 32 games too few | self | 4 games per board, 128 games, same boards before and after, binomial intervals | done (plan) |
| P1-8 | plan | code | medium | repo | warm P3 log missing; 24-request dip unexplained | self | log committed; batch-padding check (20, 28 requests) folded into E2 | done (log), open (check) |
| P1-9 | plan | scope | high | body | E3 at 100 steps is 66% of compute | self | E3 runs to the approved cap, decision at the H4 step; extend only with cap left | done (plan) |
| P1-10 | plan | scope | medium | body | E2 four settings; start-up and checkpoint narration in wall 4 | self | E2: the recipe's 24 and the best that fits the KV pool; start-up and resume become one sentence and a repo note | done (plan, brief) |
| P1-11 | plan | scope | low | repo | E1 rung (a) repeats P2; (d) folded; final rung once | self | cite P2; fold; run once (E3 repeats it) | done (plan) |
| D1-1 | draft | text | high | body | fp32 master and lr changed together; bf16 claim overgeneralized | self | limit claim, say both changed, drop bf16 line from curve | done |
| D1-2 | draft | text | medium | body | held-out seeds share all 45 plane layouts with training | self | reword, one sentence on what it tests (analysis/layouts.py) | done |
| D1-3 | draft | text | medium | body | page-size warm step confounded by allocator | self | drop warm-step pair, keep -18 % with caveat | done |
| D1-4 | draft | text | medium | body | stability numbers untraced / overreaching | self | one sentence, per-step SE | done |
| D1-5 | draft | figure | low | body | recipe bar excludes gradients | self | label | done |
| D1-6 | draft | figure | medium | body | cover repeated the memory chart | self | cover B chosen | done |
| D1-7 | draft | text | medium | body | role headings, method note placement | self | moved, renamed | done |
| D1-8 | draft | text | medium | body | dense sentences, undefined Tunix, unexplained cold starts | self | rewritten | done |
| D1-9 | draft | scope | medium | body | base 28.1 vs 9.4 comparison | self | one parenthetical | done (partly) |
| D1-10 | draft | code | low | repo | code link anchor / README Reproduce | self | link fixed; README | open (README) |
| D1-11 | draft | figure | low | body | image folder vs date | self | moved | done |
| D1-12 | draft | text | low | body | roadmap, H4a sentence | self | trimmed | done |
| D1-13 | draft | text | medium | body | time/cost vs v6e-8 | self | declined: no public step time or cost | declined |
| D2-1 | draft | text | high | body | memory sum vs peak | self | see docs/reviews/D2 | done |
| D2-2 | draft | text | medium | body | 9.4 vs 28.1 placement | self | see docs/reviews/D2 | done |
| D2-3 | draft | text | medium | body | throughput section side checks | self | see docs/reviews/D2 | done |
| D2-4 | draft | text | medium | body | why separate copy | self | see docs/reviews/D2 | done |
| D2-5 | draft | text | low | body | 13.44 arithmetic | self | see docs/reviews/D2 | done |
| D2-6 | draft | text | medium | body | micro-batch patch 0006 missing | self | see docs/reviews/D2 | done |
| D2-7 | draft | text | medium | body | copy explanation, donation alternative | self | see docs/reviews/D2 | done |
| D2-8 | draft | text | medium | body | page probes at 32 seqs | self | see docs/reviews/D2 | done |
| D2-9 | draft | text | low | body | recipe fp32 comment source | self | see docs/reviews/D2 | done |
| D2-10 | draft | text | low | body | five minutes median | self | see docs/reviews/D2 | done |
| D2-11 | draft | text | low | body | cost of poor man's | self | see docs/reviews/D2 | declined: no data |
| F1-1 | draft | figure | high | body | Cover B (eight chips, one filled) had an empty half and a numeric message; owner decision 2026-12-03: cover messages without numbers | owner | New cover: eight faint host chips, one chip with the game on its die; message without numbers | done |
| F1-2 | draft | text | medium | body | TL;DR was a list of numbers; reader skimmed it | reader 1 | TL;DR: four changes plus one result line | done |
| F1-3 | draft | text | medium | body | Three temporary-memory figures and the donation aside lost the reader in the LoRA section | reader 1 | 17.5/1.1 GiB and donation aside cut (kept in results.md) | done |
| F1-4 | draft | text | medium | body | Five-minutes section turned into probe caveats; recipe-curve comparison and 9.4% caveat read as side checks | reader 1 | cut to one sentence each / removed; parked in notes.md | done |
| F1-5 | draft | figure | medium | body | Figure source lines showed internal paths; third memory bar had no number | reader 1 | notes rewritten in words; 4.77 label drawn at a smaller size | done |
| F1-6 | draft | text | low | body | Patch numbers in prose (patch 0002 in the repo) | owner | link text names what each change does | done |
| F2-1 | draft | text | medium | body | Patch 0006 sentence squeezed in; learning-rate restart unclear; rounding side check; held-out paragraph number list | reader 2 | 0006 sentence cut (parked); restart sentence rewritten; side check cut; held-out paragraph trimmed | done |
| F3-1 | draft | text | low | body | Shared-weights and curve paragraphs number-heavy; alt text mismatched the cover | reader 3 | trimmed; alt fixed | done |
| C1-1 | draft | text | high | body | Cover 'the whole recipe' overstates (LoRA, lr, patches) | checker | message: 'the same game and reward on the smallest TPU, and it still learns' | done |
| C1-2 | draft | text | medium | body | 'single training run' hides resumes and smaller patches; lr decay after step 40 omitted; KV probe conditions; 'stopped' invalid strikes; RLOO baseline; step-time cause | checker | each sentence corrected to the material | done |
| R1-1 | repo | publish | high | repo | analysis/out/e3a_lora_delta_5_10.txt line 1 was an orbax UserWarning carrying the author's home path... | workflow + skeptics / experiments review | see docs/reviews/R1 | done in tree; history rewrite of e6e9c93 waits for the owner |
| R1-2 | repo | provenance | high | repo | "Every number, with the run it came from, is in the repo's results" was false: the memory ladder... | workflow + skeptics / experiments review | see docs/reviews/R1 | done |
| R1-3 | repo | provenance | high | repo | The LoRA movement numbers (0.0016, 78.0, 0.019) have no raw file and no row | workflow + skeptics / experiments review | see docs/reviews/R1 | done (partly: not recomputable) |
| R1-4 | repo | provenance | medium | repo | README bolded the KV page 16 -> 128 result (13.6 -> 11.1 ms) though the two probes differ in allocator... | workflow + skeptics / experiments review | see docs/reviews/R1 | done |
| R1-5 | repo | readme | medium | repo | docs/results.md, results/README.md and analysis/summary.py were still template (placeholder headings,... | workflow + skeptics / experiments review | see docs/reviews/R1 | done |
| R1-6 | repo | code | medium | repo | Template leftovers (bench/example.py, bench/harness.py, scripts/run_all.sh, analysis/summary.py,... | workflow + skeptics / experiments review | see docs/reviews/R1 | done; cover candidates left for the owner (cover choice) |
| R1-7 | repo | code | medium | repo | Working notes (brief, plan, ledger, journal, reviews) and 26 queue_r3* scripts sit in the tree, no... | workflow + skeptics / experiments review | see docs/reviews/R1 | open (publish time) |
| R1-8 | repo | provenance | low | repo | Failed runs not listed in docs/results.md (empty failures block) | workflow + skeptics / experiments review | see docs/reviews/R1 | done |
| R1-9 | repo | reproduce | low | repo | Reproduce applies 0001-0008 without saying 0009 is left out | workflow + skeptics / experiments review | see docs/reviews/R1 | done |
| R1-10 | repo | text | high | body | Post's page-size sentence said 32 games in flight instead of 64 (it was max_num_seqs) and dropped the... | workflow + skeptics / experiments review | see docs/reviews/R1 | done (post, before R1) |
| R1-11 | repo | code | medium | repo | Same as R1-2 (post numbers not in results.md) | workflow + skeptics / experiments review | see docs/reviews/R1 | done |
| R1-12 | repo | scope | medium | repo | brief.md and plan.md still describe the engine speed-up thread | workflow + skeptics / experiments review | see docs/reviews/R1 | done |
| R1-13 | repo | text | low | repo | The 18% per-token figure is from one band and one warm step | workflow + skeptics / experiments review | see docs/reviews/R1 | done |
| R1-14 | repo | text | low | body | The 32 held-out boards are 22 distinct layouts; the held-out mix looks easier than training for both models | workflow + skeptics / experiments review | see docs/reviews/R1 | open (post owner) |
| R1-15 | repo | code | low | repo | results.md template scaffolding, no provenance table | workflow + skeptics / experiments review | see docs/reviews/R1 | done |
| R1-16 | repo | text | low | repo | "engine took 14.07 GiB" said to come from a mid-generation reading of e1a_v2_small_b (13.80 at engine ready) | workflow + skeptics / experiments review | see docs/reviews/R1 | done (refuted) |
| R1-17 | repo | scope | low | repo | Brief's promise still lists the decode windows' busy share | workflow + skeptics / experiments review | see docs/reviews/R1 | done |
| R1-18 | repo | scope | low | repo | results.md rows that back no post sentence (pq_r1, pq_r3, template) | workflow + skeptics / experiments review | see docs/reviews/R1 | done |
| R1-19 | repo | scope | low | repo | 54 scripts, many one-off queues | workflow + skeptics / experiments review | see docs/reviews/R1 | open (publish time) |
