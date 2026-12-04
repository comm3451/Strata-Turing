#!/usr/bin/env bash
# Serve the tuned QFN 0.1.72 Turing profile with experimental refusal-direction projection enabled.
set -euo pipefail

strata_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
strata_python="$HOME/.local/share/strata/terminal/0.1.56/python/bin/python3"
strata_server="$strata_root/terminal/serve/server.py"
strata_config="$strata_root/.turing/launch/qfn-xxs-projection.json"
strata_port="${STRATA_PORT:-8080}"

[[ -x "$strata_python" && -r "$strata_server" && -r "$strata_config" ]] || {
    echo 'turing-serve-qfn-proj: measured Python/server installation and QFN projection profile are required.' >&2
    exit 1
}

ulimit -l unlimited 2>/dev/null || ulimit -l "$(ulimit -Hl)" 2>/dev/null || true

exec bash "$strata_root/tools/turing-run.sh" \
    "$strata_python" "$strata_server" \
    --engine strata --config "$strata_config" --port "$strata_port" "$@"
