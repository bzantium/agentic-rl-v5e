# results/

- `raw/<run>/`: what each run wrote, never edited by hand: `events.jsonl` (the `config` event with
  every flag first, then timing, HBM and host-memory events), `games.jsonl` (one row per game),
  and for some runs `gen_calls.jsonl(.gz)`, `kv_stats.jsonl`, `config_event.txt`, `error.txt` or
  guard logs. Which runtime each folder came from is in docs/results.md (Setup and provenance).
- `probe/`: the first memory and engine probes (scripts, their logs, the runtime's environment
  and package lists `p0_env.txt`, `p0_freeze.txt`, `p0_latest_freeze.txt`).
- `reference/`: material from the published recipe used for comparison.

`analysis/post_numbers.py` turns these into the `AUTO:post` block of docs/results.md.
