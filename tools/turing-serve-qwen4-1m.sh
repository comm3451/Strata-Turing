#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (BF16 PLE + MTP Q8_0).
# Profiles:
#   q8-p1       : Q8_0, parallel=1, 1M context (--kv int8)
#   q8-p1-cvec  : Q8_0 + refusal projection control vector (layers 12..29, project)
#   p1 / p2-1m-k8v4 / p2-512k : legacy UD-Q4_K_XL profiles
set -euo pipefail

strata_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
strata_python="$HOME/.local/share/strata/terminal/0.1.56/python/bin/python3"
strata_server="$strata_root/.turing/worktrees/qwen4-pr7774/terminal/serve/server.py"
strata_profile="${STRATA_PROFILE:-q8-p1}"
strata_port="${STRATA_PORT:-8080}"

case "$strata_profile" in
    q8-p1) strata_config="$strata_root/.turing/launch/qwen4-35b-q8-1m-p1.json" ;;
    q8-p1-cvec) strata_config="$strata_root/.turing/launch/qwen4-35b-q8-1m-p1-cvec.json" ;;
    p1) strata_config="$strata_root/.turing/launch/qwen4-35b-1m-p1.json" ;;
    p2-1m-k8v4) strata_config="$strata_root/.turing/launch/qwen4-35b-1m-p2-k8v4.json" ;;
    p2-512k) strata_config="$strata_root/.turing/launch/qwen4-35b-512k-p2.json" ;;
    *)
        echo "turing-serve-qwen4-1m: unknown STRATA_PROFILE='$strata_profile' (use q8-p1, q8-p1-cvec, p1, p2-1m-k8v4, or p2-512k)." >&2
        exit 2
        ;;
esac

[[ -x "$strata_python" && -r "$strata_server" && -r "$strata_config" ]] || {
    echo 'turing-serve-qwen4-1m: isolated Qwen4 server, Python runtime, and launch config are required.' >&2
    exit 1
}

ulimit -l unlimited 2>/dev/null || ulimit -l "$(ulimit -Hl)" 2>/dev/null || true

exec bash "$strata_root/tools/turing-run.sh" \
    "$strata_python" "$strata_server" \
    --engine strata --config "$strata_config" --port "$strata_port" "$@"
