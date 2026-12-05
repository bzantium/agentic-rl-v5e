# Going public: scan, rewrite and recreate (2026-12-05)

Record of how the repository was cleaned before going public. Done on 2026-12-05 with the owner's
approval: history rewritten, the old private repository deleted and recreated under the same name
(private) with only the rewritten `main`. **Still to do: the public flip and the About box (step 6
below), on the owner's final go.** The post (scheduled 2026-12-09 15:00 KST) links
`docs/results.md`, the README's Reproduce section and `patches/tunix/0002`, `0003`; those links
404 until the repo is public.

## Outcome

- Rewritten from the GitHub main after trim PR #3 (old SHA e2ecda7, new d88cd62). Every commit ID
  changed; PR merge commits included. Old PRs #1 to #3 went with the old repository.
- Before deleting, a full backup of the old repository (mirror clone with all refs, the PR list,
  PR bodies, comments, reviews, commits and files as JSON, repo settings) was saved outside the
  repo, in `~/project/agentic-rl-v5e-backup-2026-12-05/` and the session scratchpad.
- Recreated private with issues on and wiki off, `main` pushed as the default branch. Checked: the
  README renders with its `#reproduce` anchor, the three files the post links exist at the same
  paths, relative links in README and docs/results.md resolve, external links return 200 (the
  post's own URL 404s until its date).
- The old local checkout was moved to `~/project/agentic-rl-v5e-old-2026-12-05` (it keeps the old
  history, `.venv` and `.cache`); `~/project/agentic-rl-v5e` is a fresh clone with the noreply
  `user.email`.
- Rescan of the rewritten history (also for the employer's domain): clean, same findings as below.

## What was found

- **Commit identities.** Every commit made locally (as `bzantium`, about 175) used the owner's
  personal email address as author and committer, and the 2 PR merge commits (as `Minho Ryu`) as
  author. Commits from 2026-12-05 evening on use the noreply address. The GitHub merge commits'
  committer is `GitHub <noreply@github.com>` and stays.
- **Patch headers.** All nine `patches/tunix/*.patch` carry the same address in their `From:`
  lines, in every version in history.
- **Home path.** The owner's real home directory appears in `analysis/out/e3a_lora_delta_5_10.txt`
  (an orbax warning line), added in e6e9c93 and present in later commits until it was removed.
- **State files.** research-post's brief, plan, ledger, journal and reviews moved from `docs/` to
  `archive/research-post/` (commit "Move research-post state files ..."); live references in
  `docs/results.md`, `docs/notes.md`, `docs/inventory.md`, `analysis/post_numbers.py` and
  `rl/events.py` point at the new paths. `docs/inventory.md` stays (README and results link it).

## The rewrite

`git filter-repo` on a fresh `--mirror` clone of GitHub, with:

- a mailmap: personal email -> `Minho Ryu <19511788+bzantium@users.noreply.github.com>` (the
  GitHub display name; author and committer dates are kept by filter-repo);
- `--replace-text` and `--replace-message` with three literal rules, in order: the personal address
  -> the noreply address, the real home directory -> `~`, and the provider's name -> `email` (an
  earlier version of this file named it).

The rule files and the script are outside the repo (they contain the address):
`/tmp/claude-1000/s/332812244727/scratchpad/fr/{mailmap,replace.txt,scan.py,rewrite.sh}`. If the
scratchpad is gone, recreate them from the rules above.

## Scan of the rewritten history

Dry run of step 2 below on 2026-12-05 (GitHub main at this file's commit): all branches, every
unique blob in history plus commit metadata and messages. Rerun step 2 right before pushing.

- `git log --all --format='%an %ae %cn %ce' | sort -u`: only `Minho Ryu` with the noreply address,
  and `GitHub noreply@github.com` as committer of the two PR merges.
- the personal address (in any form), a real `/home/<name>` or `/Users/<name>` path: none.
- Token shapes `AIza`, `ghp_`, `gho_`, `ghu_/ghs_/ghr_`, `sk-`, `xox?-`, `hf_`, `AKIA`, JWTs
  (Colab runtime tokens), `BEGIN ... PRIVATE KEY`, service-account JSON, `cloudflare`: none.
- Remaining hits, all reviewed and harmless:
  - `COLAB_TOKEN` in `scripts/colab_*.sh`, `ckpt_pull.sh`, `mirror_jax_cache.sh`,
    `colab_put_tree.py`: environment variable names and header names only, never a value.
  - `scripts/check_secrets.sh`: hits `/home/someone` in `tests/test_pipeline.py` (a fake path the
    redaction test feeds in), `tiktoken==` in pip freeze logs, the empty `--ServerApp.token=` in
    a Colab process list (`results/raw/e1e_naive_latest_try2_host_oom/hostguard.log`, which also
    shows a private Colab VM address, 172.28.x.x), and the Colab header names above.
- No blob over 5 MB in history.
- gitleaks is not installed here; run `gitleaks git .` too if it is available.

## Commands

Steps 1 to 5 were done on 2026-12-05 by the recreate route in step 4 (so steps 1 and 3 were not
needed); step 6 waits for the owner.

1. Delete the merged branches so they are not pushed back with old SHAs:

   ```bash
   git -C ~/project/agentic-rl-v5e push origin --delete cover-bandaids story-rewrite
   ```

2. Rewrite and rescan from a fresh mirror (reads GitHub, pushes nothing):

   ```bash
   bash /tmp/claude-1000/s/332812244727/scratchpad/fr/rewrite.sh
   ```

3. Force-push the rewritten branches (GitHub rejects pushes to `refs/pull/*`, so push heads and
   tags, not `--mirror`):

   ```bash
   cd /tmp/claude-1000/s/332812244727/scratchpad/arl-public.git
   git remote add origin https://github.com/bzantium/agentic-rl-v5e.git
   git push --force origin 'refs/heads/*:refs/heads/*' 'refs/tags/*:refs/tags/*'
   ```

4. **Old PR refs.** GitHub keeps `refs/pull/1/head` and `refs/pull/2/head` read-only, so PRs #1 and
   #2 keep showing the old commits (with the personal address in their author lines and `.patch`
   views) after the push. Two ways out:
   - recommended, since the repo has no stars, forks, issues or releases: delete and recreate it,
     then push the rewritten history to the empty repo (the two PR pages are lost):

     ```bash
     gh repo delete bzantium/agentic-rl-v5e --yes
     gh repo create bzantium/agentic-rl-v5e --private
     cd /tmp/claude-1000/s/332812244727/scratchpad/arl-public.git
     git push origin 'refs/heads/*:refs/heads/*' 'refs/tags/*:refs/tags/*'
     ```

   - or keep the repo and ask GitHub Support to remove the cached views of the old commits.

5. Re-point the local checkout (all SHAs change, including the merge commits of PRs #1 and #2):

   ```bash
   cd ~/project/agentic-rl-v5e && git fetch origin && git checkout main && git reset --hard origin/main
   git branch | grep -v '^\* main$' | xargs -r git branch -D
   ```

   This repo's local `user.email` is now the noreply address, so new commits stay clean.

6. Make it public, and fill the About box:

   ```bash
   gh repo edit bzantium/agentic-rl-v5e --visibility public --accept-visibility-change-consequences
   gh repo edit bzantium/agentic-rl-v5e --homepage https://bzantium.github.io/posts/agentic-rl-v5e/ \
     --description "Google's Tunix + Gemma 4 agentic RL recipe (Plane Strike), run on one 16 GB TPU v5e chip from Colab Pro" \
     --add-topic tpu --add-topic jax --add-topic tunix --add-topic reinforcement-learning --add-topic gemma
   ```

## Optional, not done

- `scripts/` holds many one-off queue scripts (`queue_r3*.sh`, `e3ap_*`, `e5_*`) from the runs.
  The README cites some of them; archiving the rest is a cleanup, not a blocker.
- A tag on the commit the post's numbers came from, if the repo keeps changing after launch.
