#!/usr/bin/env bash
# Serve the node's private, measured profile with checkout-local writable paths.
# Default profile: NemoChonk-Nano-95B-A7B (Mistral 5 Nano Ultra, v0.2.44-turing).
# Set TURING_PROFILE=qfn to launch the historical QFN IQ3_S/XXS profile instead.
set -euo pipefail

strata_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
profile="${TURING_PROFILE:-nemochonk}"

case "$profile" in
    nemochonk|mistral5)
        launcher="$strata_root/.turing/scripts/serve-mistral5-nano.sh"
        [[ -r "$launcher" ]] || {
            echo "turing-serve: missing NemoChonk launcher ($launcher)." >&2
            exit 1
        }
        exec bash "$launcher" "$@"
        ;;
    qfn)
        strata_python="$HOME/.local/share/strata/terminal/0.1.56/python/bin/python3"
        strata_server="$strata_root/terminal/serve/server.py"
        strata_config="$strata_root/.turing/launch/qfn-iq3s-256k.json"
        [[ -x "$strata_python" && -r "$strata_server" && -r "$strata_config" ]] || {
            echo 'turing-serve: the measured Python/server installation and private QFN profile are required.' >&2
            exit 1
        }
        exec bash "$strata_root/tools/turing-run.sh" \
            "$strata_python" "$strata_server" \
            --engine strata --config "$strata_config" --port "${STRATA_PORT:-8080}" "$@"
        ;;
    *)
        echo "turing-serve: unknown TURING_PROFILE='$profile' (expected 'nemochonk' or 'qfn')." >&2
        exit 1
        ;;
esac
