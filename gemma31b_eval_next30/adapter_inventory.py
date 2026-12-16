#!/usr/bin/env python3
"""Compute actual adapter file sizes and checksums without guessing weight size."""
import argparse
import hashlib
import json
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (args.adapter / name).is_file():
            raise SystemExit(f"Missing adapter artifact: {name}")
    files = []
    for path in sorted(args.adapter.rglob("*")):
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        files.append({"path": str(path.relative_to(args.adapter)), "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    result = {"total_bytes": sum(f["bytes"] for f in files), "files": files}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
