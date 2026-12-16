#!/usr/bin/env bash
set -euo pipefail
TASK_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ADAPTER_DIR="${1:?Usage: bash publish_adapter_release.sh /path/to/final_adapter}"
TAG="${ADAPTER_RELEASE_TAG:-gemma31b-sft-adapter-41946735}"
python "$TASK_DIR/adapter_inventory.py" --adapter "$ADAPTER_DIR" --output "$TASK_DIR/adapters/local_inventory.json"
ARCHIVE="$TASK_DIR/adapters/gemma31b-sft-41946735.tar.gz"
if [[ -e "$ARCHIVE" ]]; then
  echo "Archive already exists; inspect it before retrying: $ARCHIVE" >&2
  exit 1
fi
tar -czf "$ARCHIVE" -C "$(dirname -- "$ADAPTER_DIR")" "$(basename -- "$ADAPTER_DIR")"
gh release create "$TAG" "$ARCHIVE" "$TASK_DIR/adapters/local_inventory.json" \
  --repo John-777-tech/AI_tutor \
  --title "Gemma 31B SFT adapter 41946735" \
  --notes "Trained response-only SFT adapter. See the attached inventory for exact file sizes and SHA-256 checksums. Requires the separately obtained base model."
