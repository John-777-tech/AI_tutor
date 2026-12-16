#!/usr/bin/env bash
set -euo pipefail
TASK_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SERVER="${ADAPTER_SERVER:-yz977@login-icelake.hpc.cam.ac.uk}"
SOURCE="${ADAPTER_REMOTE_PATH:-/rds/user/yz977/hpc-work/teacher-model-comparison-20261125/outputs/gemma4-response-only-41946735/final_adapter}"
DEST="$TASK_DIR/adapters/gemma31b_sft"
if [[ -e "$DEST" ]]; then
  echo "Destination already exists. Inspect it before retrying: $DEST" >&2
  exit 1
fi
mkdir -p "$TASK_DIR/adapters"
STAGING=$(mktemp -d "$TASK_DIR/adapters/.fetch.XXXXXX")
scp -r "$SERVER:$SOURCE" "$STAGING/"
test -s "$STAGING/final_adapter/adapter_config.json"
test -s "$STAGING/final_adapter/adapter_model.safetensors"
mv "$STAGING/final_adapter" "$DEST"
rmdir "$STAGING"
python "$TASK_DIR/adapter_inventory.py" --adapter "$DEST" --output "$TASK_DIR/adapters/local_inventory.json"
echo "Retrieved adapter: $DEST"
