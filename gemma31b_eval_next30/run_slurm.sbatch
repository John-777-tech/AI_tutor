#!/bin/bash
#SBATCH --job-name=gemma-next30
#SBATCH --account=VLACHOS-SL2-GPU
#SBATCH --partition=ampere
#SBATCH --qos=gpu1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --array=0-5%2
#SBATCH --output=logs/gemma-next30-%A_%a.out
#SBATCH --error=logs/gemma-next30-%A_%a.err

set -euo pipefail
TASK_DIR="${SLURM_SUBMIT_DIR:?Submit from the gemma31b_eval_next30 directory}"
: "${MODEL_PATH:?Set MODEL_PATH to the base Gemma directory}"
CONDITION="${CONDITION:-both}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SHARD=$(printf '%02d' "${SLURM_ARRAY_TASK_ID:?}")
ARGS=(--case-manifest "$TASK_DIR/inputs/shard_${SHARD}.jsonl"
      --model-path "$MODEL_PATH" --condition "$CONDITION"
      --output "$TASK_DIR/results/${CONDITION}_shard_${SHARD}.json"
      --max-input-tokens 32768 --max-new-tokens 256)
if [[ "$CONDITION" != icl ]]; then
  : "${ADAPTER_PATH:?Set ADAPTER_PATH to the trained adapter directory}"
  ARGS+=(--adapter "$ADAPTER_PATH")
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TASK_DIR/results"
srun "$PYTHON_BIN" "$TASK_DIR/generate.py" "${ARGS[@]}"
