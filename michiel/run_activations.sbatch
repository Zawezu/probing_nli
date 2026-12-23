#!/bin/bash
#SBATCH --job-name=gen_acts
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --array=0-15
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# Snellius gpu_h100 notes (1/4 node smallest allocation):
# - 16 CPU cores, 1 NVIDIA H100 GPU, 180 GiB host RAM (allocated automatically; omit --mem)
# - Max walltime: 120:00:00 (shorter requests schedule faster)
# - Billing weight: 192 SBU per GPU-hour

set -euo pipefail

MODELS=(olmo_model aya_expanse eurollm_9b llm_jp_3)
LANGS=(en es nl jp)
BATCH_SIZE=256

NUM_LANGS=${#LANGS[@]}
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / NUM_LANGS))]}
LANG=${LANGS[$((SLURM_ARRAY_TASK_ID % NUM_LANGS))]}

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
PYTHON_BIN="$SUBMIT_DIR/.venv/bin/python"
export PYTHONPATH="$SUBMIT_DIR${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$SUBMIT_DIR/logs"
echo "Running model=${MODEL}, lang=${LANG}, batch_size=${BATCH_SIZE} on ${HOSTNAME}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Fail fast if local inputs are missing before allocating scratch staging
if [ ! -d "$SUBMIT_DIR/models/$MODEL" ]; then
    echo "Missing local model directory: $SUBMIT_DIR/models/$MODEL" >&2
    exit 1
fi
if [ ! -f "$SUBMIT_DIR/data/sick/SICK_merged.json" ]; then
    echo "Missing dataset file: $SUBMIT_DIR/data/sick/SICK_merged.json" >&2
    exit 1
fi

# Load modules / activate your Snellius environment here if needed, e.g.:
# module load 2024
# source "$SUBMIT_DIR/.venv/bin/activate"

# Stage per-batch activation and response writes on node-local scratch ($TMPDIR)
STAGE_BASE="${TMPDIR:?TMPDIR must be set (run under SLURM or export TMPDIR)}"
STAGE_DIR="$STAGE_BASE/probing_nli_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
trap 'rm -rf "$STAGE_DIR"' EXIT

mkdir -p "$STAGE_DIR/data/activations" "$STAGE_DIR/data/responses"
ln -s "$SUBMIT_DIR/models" "$STAGE_DIR/models"
ln -s "$SUBMIT_DIR/data/sick" "$STAGE_DIR/data/sick"

echo "Staging intermediate batch files in ${STAGE_DIR}"
cd "$STAGE_DIR"

# 1. Generate per-batch activations and responses into $TMPDIR
"$PYTHON_BIN" "$SUBMIT_DIR/activations.py" "$MODEL" "$LANG" "$BATCH_SIZE"

# 2. Merge per-batch files inside $TMPDIR so only merged files hit shared storage
"$PYTHON_BIN" - "$MODEL" "$LANG" <<'PY'
import sys
from activations import merge_activation_batches, merge_response_batches
from utils import SPLITS, get_number_of_layers_from_file

model_name, language = sys.argv[1], sys.argv[2]
num_layers = get_number_of_layers_from_file(model_name)

for split in SPLITS:
    for layer_num in range(num_layers):
        merge_activation_batches(model_name, language, split, layer_num)
    merge_response_batches(model_name, language, split)
PY

# 3. Copy only final outputs back to shared storage
DEST_N_LAYERS="$SUBMIT_DIR/data/activations/$MODEL/n_layers.txt"
SRC_N_LAYERS="$STAGE_DIR/data/activations/$MODEL/n_layers.txt"
if [ ! -f "$DEST_N_LAYERS" ] && [ -f "$SRC_N_LAYERS" ]; then
    mkdir -p "$(dirname "$DEST_N_LAYERS")"
    TMP_N_LAYERS="${DEST_N_LAYERS}.tmp.${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
    cp "$SRC_N_LAYERS" "$TMP_N_LAYERS"
    mv -f "$TMP_N_LAYERS" "$DEST_N_LAYERS"
fi

for SRC_SPLIT_DIR in "$STAGE_DIR/data/activations/$MODEL/$LANG"/*; do
    [ -d "$SRC_SPLIT_DIR" ] || continue
    SPLIT=$(basename "$SRC_SPLIT_DIR")
    DST_SPLIT_DIR="$SUBMIT_DIR/data/activations/$MODEL/$LANG/$SPLIT"
    mkdir -p "$DST_SPLIT_DIR"
    cp "$SRC_SPLIT_DIR"/layer*_merged.pt "$DST_SPLIT_DIR/"
done

for SRC_SPLIT_DIR in "$STAGE_DIR/data/responses/$MODEL/$LANG"/*; do
    [ -d "$SRC_SPLIT_DIR" ] || continue
    SPLIT=$(basename "$SRC_SPLIT_DIR")
    SRC_RESP="$SRC_SPLIT_DIR/responses_merged.json"
    if [ -f "$SRC_RESP" ]; then
        DST_SPLIT_DIR="$SUBMIT_DIR/data/responses/$MODEL/$LANG/$SPLIT"
        mkdir -p "$DST_SPLIT_DIR"
        cp "$SRC_RESP" "$DST_SPLIT_DIR/"
    fi
done

echo "Copied merged outputs for model=${MODEL}, lang=${LANG} to ${SUBMIT_DIR}/data"
