# Draft review D1 (2026-12-05): facts, blind reader, craft, scope

Lens reports were run as four independent subagents (no Workflow tool); high and medium findings
were checked by the session against the repo files before acting.

| id | lens | kind | sev | finding | verdict | action |
|---|---|---|---|---|---|---|
| D1-1 | facts, reader | text, figure | high | fp32 master and lr 3e-6 -> 3e-5 changed together; "a bf16 adapter does not move" overgeneralizes; B did move (0.019); E3a' steps 0-11 (24.9 %) not clearly above E3a (21.2 %) | confirmed (analysis/out/e3a_lora_delta_5_10.txt, e3ap_stability.txt) | text says both changed in one restart and were not tested apart; claim limited to A's updates rounding; B's movement quoted; rounding arithmetic at 3e-5 stated; bf16 line removed from the curve figure |
| D1-2 | facts | text | medium | "games the model had never seen": seeds are disjoint, but the generator makes only 45 layouts and the 800 training boards cover all of them (22 held-out layouts, all in training) | confirmed (analysis/layouts.py, analysis/out/layouts.txt) | reworded to held-out games from unused seeds, plus one sentence that this tests new games, not new plane positions |
| D1-3 | facts | text | medium | page-size warm step 426 -> 273 s confounded by the allocator setting (pq_r1b only) | confirmed (scripts/post_e3ap_probes_b.sh, journal) | warm-step pair dropped; -18 % per token kept with the allocator caveat beside it |
| D1-4 | facts, scope, reader | text | medium | "up to 19 points" not computed in the repo; SE-ratio conclusion overreaches; stability paragraph is a side check | confirmed | paragraph cut to one sentence: per-step SE about 5-6 points (stability.txt) |
| D1-5 | facts | figure | low | recipe bar is weights + Adam only (no gradients, activations) | confirmed | bar label and source note say so; text says "before any gradients or activations" |
| D1-6 | craft | figure | medium | cover A is a bar chart repeating the memory figure | accepted | cover B (chips) chosen; A and C kept as alternatives |
| D1-7 | craft | text | medium | role headings ("How it was measured", "What carries over"); method note belongs in the setup | accepted | method note moved into the first section; lessons heading is now a claim; "how it was measured" heading removed |
| D1-8 | craft, reader | text | medium | dense sentences, "per decade", probe narration, Tunix undefined, cold starts unexplained, chart totals not in text | accepted | split, defined Tunix, "three resumes from a checkpoint", totals 27.6 GiB / bars named in text |
| D1-9 | scope | scope | medium | base 28.1 % vs Google's 9.4 % sentence is a second comparison | partly | kept as one parenthetical (a reader would ask), no chasing |
| D1-10 | craft | code | low | code link without #reproduce | accepted | link fixed; README needs a Reproduce section (Phase 4) |
| D1-11 | craft | figure | low | image folder 20261205 vs post date 2026-12-09 | accepted | moved to img/posts/20261209 |
| D1-12 | scope | text | low | roadmap paragraph, H4a window sentence | accepted | roadmap shortened to one sentence; H4a sentence replaced by "more than two thirds of the gain in the first 40 steps" |
| D1-13 | reader | text | medium | "poor man's" invites a time/cost comparison with v6e-8 | declined | the Google post gives no step time or cost (brief, Framing); no data, so nothing to compare |
