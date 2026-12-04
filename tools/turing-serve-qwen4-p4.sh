#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (UD-Q4_K_XL + MTP Q8_0, parallel=4, 4x256K) in checkout-local isolation.
set -euo pipefail

strata_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
strata_python="$HOME/.local/share/strata/terminal/0.1.56/python/bin/python3"
strata_server="$strata_root/.turing/worktrees/qwen4-pr7774/terminal/serve/server.py"
strata_config="$strata_root/.turing/launch/qwen4-35b-p4-256k.json"
strata_port="${STRATA_PORT:-8080}"

[[ -x "$strata_python" && -r "$strata_server" && -r "$strata_config" ]] || {
    echo 'turing-serve-qwen4-p4: isolated Qwen4 server, Python runtime, and launch config are required.' >&2
    exit 1
}

# Raise RLIMIT_MEMLOCK as far as the kernel/PAM/systemd allows so the 10.7 GiB PLE table can lock in RAM.
ulimit -l unlimited 2>/dev/null || ulimit -l "$(ulimit -Hl)" 2>/dev/null || true
memlock_limit="$(ulimit -l)"
if [[ "$memlock_limit" != "unlimited" ]]; then
    echo "turing-serve-qwen4-p4: warning: RLIMIT_MEMLOCK is ${memlock_limit} KiB (not unlimited); PLE table will not lock in RAM." >&2
    echo "turing-serve-qwen4-p4: hint: run via systemd (LimitMEMLOCK=infinity) or raise memlock in /etc/security/limits.d/." >&2
fi

exec bash "$strata_root/tools/turing-run.sh" \
    "$strata_python" "$strata_server" \
    --engine strata --config "$strata_config" --port "$strata_port" "$@"
