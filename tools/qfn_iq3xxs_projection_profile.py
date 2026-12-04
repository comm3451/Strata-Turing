"""Make a private projection-enabled copy of the tuned QFN XXS service config."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VECTOR = ROOT / "terminal/data/experimental-speed-projection/Qwen3.8-Flash-Next-experimental-speed-projection.gguf"


def make_profile(source):
    cfg = json.loads(source.read_text())
    if cfg.get("model_name") != "qwen3.8-flash-next-iq3_xxs" or cfg.get("drafting") != "dflash2":
        raise ValueError("Expected the tuned IQ3_XXS DFlash2 profile")
    if not VECTOR.is_file() or "--control-vector-scaled" in cfg["args"]:
        raise ValueError("Expected a local vector and an ordinary base profile")
    cfg["args"].extend(["--control-vector-scaled", f"{VECTOR}:1.0", "--control-vector-layer-range",
                        "4", "44", "--cvec-mode", "project", "--cvec-dir", "per-layer"])
    cfg.setdefault("sampling", {})["experimental_speed_projection"] = True
    cfg["log"] = str(ROOT / ".turing/launch/qfn-xxs-projection.engine.log")
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    profile = make_profile(args.source)
    with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        json.dump(profile, f, indent=2)
        f.write("\n")
