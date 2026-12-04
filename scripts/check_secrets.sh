#!/usr/bin/env bash
# Search history and working tree for secrets and local paths before making the repo public. Any
# hit needs a look.
cd "$(dirname "$0")/.."
P='(token|secret|password|api_key)["'"'"' ]*[:=]|hf_[A-Za-z0-9]{20}|gh[pousr]_[A-Za-z0-9]{20}|AIza[0-9A-Za-z_-]{30}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{20}|BEGIN [A-Z ]*PRIVATE KEY|"private_key"|client_email|eyJ[A-Za-z0-9_-]{10,}\.eyJ'
# Home directories (user name, checkout location). Placeholders such as /home/<user> or /home/...
# are allowed.
H='/(home|Users)/[A-Za-z0-9_][A-Za-z0-9_.-]*'
echo "== history (all branches)"; git log -p --all -- . ':!scripts/check_secrets.sh' | grep -inE "$P" || echo "none"
echo "== home paths in history"; git log -p --all -- . ':!scripts/check_secrets.sh' | grep -nE "$H" || echo "none"
# Tracked files plus untracked files that are not gitignored: what a commit could publish.
files() { git ls-files -z -co --exclude-standard -- . ':!scripts/check_secrets.sh'; }
echo "== working tree"; files | xargs -0 grep -inIE "$P" 2>/dev/null || echo "none"
echo "== home paths in working tree"; files | xargs -0 grep -nIE "$H" 2>/dev/null || echo "none"
if command -v gitleaks >/dev/null; then gitleaks git . && gitleaks dir .; fi
