#!/usr/bin/env python3
"""Generate an isolated Strata 0.1.72 Turing launch config for QFN IQ3_XXS + BF16 + DFlash2.

Copies an existing QFN IQ3_XXS launch config into a new JSON inside this checkout,
updates `exe` to the local optimized `0.1.72` build, enables the verified `0.1.72`
Turing switches, and explicitly sets all five owner-required zero flags.

Run through `bash tools/turing-run.sh`. Pass `--strip-api-key` for local benchmarks
run with `tools/qfn_turing_bench.py`.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from qfn_turing_profile import ROOT

ZERO_FLAGS = (
    "STRATA_ROUTE_PRIOR",
    "STRATA_ROUTE_TAIL_SKIP",
    "STRATA_KVA",
    "STRATA_PREFILL_CPU_SHARE",
    "STRATA_HC_Q8",
)


def make_config(source: dict, exe: Path, log: Path, strip_api_key: bool = False) -> dict:
    cfg = copy.deepcopy(source)
    effective = cfg.get("args", []) + cfg.get("user_args", [])

    def value(flag: str) -> str | None:
        pos = [i for i, item in enumerate(effective) if item == flag]
        return effective[pos[-1] + 1] if pos else None

    native = (value("--native") or "").lower()
    ngram = (value("--ple-gguf") or "").lower()
    if not ("flash-next" in native and "iq3_xxs" in native and "bf16" in ngram):
        raise ValueError("requires QFN IQ3_XXS with the BF16 N-gram table")
    if value("--max-context") != "262144" or cfg.get("parallel", 1) != 1:
        raise ValueError("requires 262144 context and single-user parallel=1")

    env = dict(cfg.get("env", {}))
    for flag in ZERO_FLAGS:
        env[flag] = "0"

    # Verified Turing (sm_75) & 0.1.72 speed switches (exact + measured Turing prefill)
    env.update({
        "STRATA_SM75_PERF": "1",
        "STRATA_EXP_MODE": "8",
        "STRATA_SM86_DOWN_WS": "1",
        "STRATA_GDN_TC": "1",
        "STRATA_GDN_CONVL2": "2",
        "STRATA_CPU_IQ_ALL_EXACT1": "1",
        "STRATA_SIDE_MIXER": "2",
        "STRATA_ATTN_DAILY": "1",
        "STRATA_GR_UP75": "1",
        "STRATA_GU_SWIGLU": "1",
        "STRATA_QSA_ROWS": "1",
        "STRATA_B6_MMVQ_ROWS": "1",
        "STRATA_Q80_ROWS1": "1",
        "STRATA_DEQUANT_SIDE": "1",
        "STRATA_LFUSE": "1",
        "STRATA_PLE_COMPACT": "1",
        "STRATA_PLE_COPY_STREAM": "1",
        "STRATA_BF16_TC": "1",
        "STRATA_SELECT_SIMT": "2",
        "STRATA_PA_V2T": "1",
        "STRATA_PF_FUSED": "1",
        "STRATA_PF_FUSED_SM75": "1",
        "STRATA_PF_FUSED_NATIVE_SM75": "1",
        "STRATA_PF_FUSED_TILE": "64",
        "STRATA_SPEC_COST": "1",
        "STRATA_TSUM": "1",
        "STRATA_SMALL_UNR": "3",
        "STRATA_GR_NORM_FAST": "1",
        "STRATA_SH_STREAM": "1",
        "STRATA_TOPK_SAMPLE": "1",
        "STRATA_SCORES_HALVE": "1",
        "STRATA_SCORES_THREAD": "1",
        "STRATA_FUSE_WAIT": "2",
        "STRATA_FUSE_DECODE": "1",
        "STRATA_ADAPT_FETCH": "2",
        "STRATA_ADAPT_LAG": "2",
        "STRATA_ADAPT_OVERLAP": "0",
        "STRATA_ADAPT_NOWAIT": "0",
    })

    cfg["env"] = env
    cfg["exe"] = str(exe)
    cfg["cwd"] = str(ROOT)
    cfg["log"] = str(log)
    cfg["lib_dirs"] = [
        str(ROOT / ".turing/toolchain/lib"),
        str(ROOT / ".turing/toolchain/targets/x86_64-linux/lib"),
    ]
    cfg["open_browser"] = False
    if strip_api_key:
        cfg.pop("api_key", None)
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="existing QFN IQ3_XXS launch JSON (read-only)")
    parser.add_argument("--exe", default=str(ROOT / "build/qfn-turing/strata"), help="optimized 0.1.72 executable")
    parser.add_argument("--out", required=True, help="new output JSON inside this checkout")
    parser.add_argument("--strip-api-key", action="store_true", help="omit api_key for local qfn_turing_bench.py runs")
    args = parser.parse_args()
    if os.environ.get("STRATA_TURING_ISOLATED") != "1":
        parser.error("run through bash tools/turing-run.sh")
    out = Path(args.out).resolve()
    exe = Path(args.exe).resolve()
    if not out.is_relative_to(ROOT):
        parser.error("out must be inside this checkout")
    if not exe.is_file():
        parser.error(f"exe not found: {exe}")
    cfg = make_config(json.loads(Path(args.source).read_text()), exe, out.with_suffix(".engine.log"), args.strip_api_key)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(cfg, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
