# Draft review D2 (2026-12-05): blind reader, facts (last round, max 2)

| id | lens | sev | finding | verdict | action |
|---|---|---|---|---|---|
| D2-1 | reader | high | memory story doesn't add up (8.66 + 5 KV + 4.77 > 15.75) | partly: the 14.43 peak is measured with everything; the third bar's step was alone | one sentence: the peak is measured in the run, the bar's step alone |
| D2-2 | reader | medium | 9.4 vs 28.1 base looks contradictory until the end | accepted | intro says "32 evaluation games"; explanation sentence kept in held-out section |
| D2-3 | reader | medium | "Five minutes a step" turns into side checks | accepted | busy-share sentence and probe narration cut; one paragraph on page size |
| D2-4 | reader | medium | why Tunix gives LoRA a separate copy | accepted | one clause: the engine generally runs on its own devices and sharding |
| D2-5 | reader | low | 13.44 vs 8.8 + 4.77 | accepted | text says 8.67 GiB of inputs (13.44) |
| D2-6 | facts | medium | train micro-batch split (patch 0006, 31 GiB otherwise) missing; "four changes" | confirmed (patch 0006, e3ap_v2 config) | paragraph added; "a handful of changes" |
| D2-7 | facts | medium | copy explanation: excess is ~2x base; donation is an alternative | confirmed (latest_probes/p2_p4b_c2048_results.txt) | fwd vs fwd_donate quoted; why split over donation (patch 0002) |
| D2-8 | facts | medium | page-size probes ran at max_num_seqs 32, run at 64 | confirmed (probe_calls.md) | stated in the sentence |
| D2-9 | facts | low | recipe fp32 reason unsourced | confirmed (recipe train_planestrike.py:219) | reworded as the recipe's comment |
| D2-10 | facts | low | "about five minutes per step" vs 368 s average with compiles | accepted | "a median of about five minutes per step after compilation" |
| D2-11 | reader | low | "poor man's" never quantified (cost) | declined | no compute-unit accounting per run in the repo |
