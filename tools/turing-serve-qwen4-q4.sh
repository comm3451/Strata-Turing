#!/usr/bin/env bash
# Serve Qwen4-35B-A3B UD-Q4_K_XL + BF16 PLE + MTP Q8_0 (one 1M-context slot).
set -euo pipefail

strata_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
strata_python="$HOME/.local/share/strata/terminal/0.1.56/python/bin/python3"
strata_server="$strata_root/.turing/worktrees/qwen4-pr7774/terminal/serve/server.py"
strata_config="$strata_root/.turing/launch/qwen4-35b-q4-1m-p1.json"
strata_port="${STRATA_PORT:-8080}"

[[ -x "$strata_python" && -r "$strata_server" && -r "$strata_config" ]] || {
    echo 'turing-serve-qwen4-q4: isolated Qwen4 server, Python runtime, and Q4 launch config are required.' >&2
    exit 1
}

ulimit -l unlimited 2>/dev/null || ulimit -l "$(ulimit -Hl)" 2>/dev/null || true

exec bash "$strata_root/tools/turing-run.sh" \
    "$strata_python" "$strata_server" \
    --engine strata --config "$strata_config" --port "$strata_port" "$@"
