#!/usr/bin/env bash
# Serve Qwen4-35B-A3B-Heretic (uncensored Q4_K_M + BF16 PLE + Heretic MTP Q8_0, --kv int8).
# Defaults to 1m (parallel=1, full 1M=1,048,576 context).
# Set STRATA_PROFILE=p4 for parallel=4 x 256K, or p2-512k for parallel=2 x 512K.
set -euo pipefail

strata_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
strata_python="$HOME/.local/share/strata/terminal/0.1.56/python/bin/python3"
strata_server="$strata_root/.turing/worktrees/qwen4-pr7774/terminal/serve/server.py"
strata_profile="${STRATA_PROFILE:-1m}"
strata_port="${STRATA_PORT:-8080}"

case "$strata_profile" in
    1m) strata_config="$strata_root/.turing/launch/qwen4-35b-heretic-1m-p1.json" ;;
    p2-512k) strata_config="$strata_root/.turing/launch/qwen4-35b-heretic-512k-p2.json" ;;
    p4) strata_config="$strata_root/.turing/launch/qwen4-35b-heretic-256k-p4.json" ;;
    *)
        echo "turing-serve-qwen4-heretic: unknown STRATA_PROFILE='$strata_profile' (use 1m, p2-512k, or p4)." >&2
        exit 2
        ;;
esac

[[ -x "$strata_python" && -r "$strata_server" && -r "$strata_config" ]] || {
    echo 'turing-serve-qwen4-heretic: isolated Qwen4 server, Python runtime, and Heretic launch config are required.' >&2
    exit 1
}

ulimit -l unlimited 2>/dev/null || ulimit -l "$(ulimit -Hl)" 2>/dev/null || true

exec bash "$strata_root/tools/turing-run.sh" \
    "$strata_python" "$strata_server" \
    --engine strata --config "$strata_config" --port "$strata_port" "$@"
