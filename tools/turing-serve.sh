#!/usr/bin/env bash
# Serve the node's active measured profile for strata.service with checkout-local writable paths.
# Default (since 2026-12-21): Mistral 5 Nano Ultra (256K, Turing sm_75, --cvec 0.7, 10 GiB multi-session cache,
# 12K prefill chunk, 42.2 GiB pinned RAM). Set STRATA_MODEL=qfn to fall back to QFN IQ3_S.
set -euo pipefail

strata_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
strata_model="${STRATA_MODEL:-mistral5-nano}"

if [[ "$strata_model" == "mistral5-nano" || "$strata_model" == "mistral5-nano-stock" ]]; then
    if [[ "$strata_model" == "mistral5-nano-stock" ]]; then
        export CVEC=0
    fi
    exec bash "$strata_root/.turing/scripts/serve-mistral5-nano.sh" "$@"
fi

strata_python="$HOME/.local/share/strata/terminal/0.1.56/python/bin/python3"
strata_server="$strata_root/terminal/serve/server.py"
strata_config="$strata_root/.turing/launch/qfn-iq3s-256k.json"

[[ -x "$strata_python" && -r "$strata_server" && -r "$strata_config" ]] || {
    echo 'turing-serve: the measured Python/server installation and private QFN profile are required.' >&2
    exit 1
}

# Ensure NVIDIA kernel driver and /dev/nvidia* device nodes (including /dev/nvidia-uvm)
# exist on the host BEFORE turing-run.sh snapshots /dev/nvidia* into bubblewrap.
gpu_ready=0
for _ in $(seq 1 15); do
    if command -v nvidia-modprobe >/dev/null 2>&1; then
        nvidia-modprobe -u -c=0 >/dev/null 2>&1 || true
    fi
    if command -v nvidia-smi >/dev/null 2>&1 \
        && nvidia-smi -L >/dev/null 2>&1 \
        && [[ -c /dev/nvidia0 && -c /dev/nvidia-uvm ]]; then
        gpu_ready=1
        break
    fi
    sleep 2
done

if (( ! gpu_ready )); then
    echo "turing-serve: NVIDIA GPU/driver is not ready on kernel $(uname -r) (missing /dev/nvidia0, /dev/nvidia-uvm, or nvidia kernel module)." >&2
    echo "turing-serve: Run: sudo bash $strata_root/.turing/scripts/fix-nvidia-and-strata.sh" >&2
    exit 1
fi

exec bash "$strata_root/tools/turing-run.sh" \
    "$strata_python" "$strata_server" \
    --engine strata --config "$strata_config" --port 8080
