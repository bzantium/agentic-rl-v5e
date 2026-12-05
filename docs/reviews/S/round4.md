# Story rewrite, review round 4 (coordinator's fresh reader on PR #78)

## Findings (from the coordinator) and changes
1. TL;DR in plain words, one unit family, no runtime-at-a-time clause, win numbers once: TL;DR
   rewritten for a reader new to JAX; the result numbers now appear only in the TL;DR; the intro
   says once that 16 GB is the rated size and JAX reports 15.75 GiB, GiB from there on.
2. Probe order: the nnx.jit probe ran that morning (round 0, before vLLM was tried); the crash came
   later. XLA, temporaries, nnx.jit and donation introduced one at a time.
3. Sharing vs donation in three short sentences; the split step replaces donation.
4. Order from this journal: (e) crash 11:27-11:44, donation probe 11:46-11:50, first runtime lost
   between 11:50 and 12:35 during the next probes, three lost by about 13:44.
5. Norm scale: 0.0016 / 78.0 = 2.1e-5, "about two hundred-thousandths of their size"; B's change
   0.019 against its norm 0.029 -> 0.042, "almost half of their size", and why that contrast points
   at bf16.
6. Layouts: one plain sentence.
7. Runtime saga: the 23-request detail moved out (journal); Colab availability (not solved, waited
   and retried) separated from the host RAM problem (solved by not moving weights). The 37.0 to
   45.6 GB process numbers dropped (GB vs GiB).
8. "the chart's last bar" removed; the 83.0% and 117-of-128 restatements after the figures removed.
9. Numbers: the failed (bf16) run's 25% / 21.6% and the fixed run's 23.0% labeled; 9.4% explained
   as Google's separate 32-game base-model test (docs/notes.md), not a noisy step; ten hours vs a
   day: the runtime's first half went to probes and the failed bf16 run (journal: a7 created 14:41
   Dec 3, E3a started 03:08 Dec 4); 0.14 vs 0.18 GiB is consistent (bf16 adapter 0.044 + bf16 Adam
   0.089 = 0.13; fp32 copy 0.089 + fp32 moments 0.177 replace the bf16 moments: +0.18), now
   explained in the text; the two 3.25 GiB figures are both real (donated step and split step at
   2,048 tokens: 3.25 and 3.24 GiB, journal 11:46-11:50), now said as "the same 3.25 GiB"; 22 MB
   written as about 0.02 GiB.
- Closing heading changed to "One chip, most of the way" with the owner's final paragraph (option 1).
