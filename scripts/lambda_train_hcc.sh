#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────
# lambda_train_hcc.sh — Train HCC predictor on Lambda H100
# Run this ON the Lambda instance after syncing with lambda_sync.sh
# ─────────────────────────────────────────────────────────

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
cd "${PROJECT_DIR}"

CONFIG="${1:-configs/train_h100.yaml}"

echo "══════════════════════════════════════════════════════════"
echo "  RA Engine — HCC Predictor Training (H100)"
echo "  Config: ${CONFIG}"
echo "  GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'No GPU detected')"
echo "══════════════════════════════════════════════════════════"

# Install dependencies
echo "[1/5] Installing dependencies..."
pip install -q -r requirements.txt
pip install -q pydantic>=2.0

# Verify GPU
echo "[2/5] Checking GPU..."
python -c "
import torch
print(f'PyTorch {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
    print(f'BF16 support: {torch.cuda.is_bf16_supported()}')
else:
    echo 'WARNING: No GPU detected. Training will be slow.'
"

# Parse config for training args
echo "[3/5] Parsing config..."
TRAIN_DATA=$(python -c "import yaml; c=yaml.safe_load(open('${CONFIG}')); print(c.get('data',{}).get('train_path','data/ra_engine/mimic/train.jsonl'))")
VAL_DATA=$(python -c "import yaml; c=yaml.safe_load(open('${CONFIG}')); print(c.get('data',{}).get('val_path','data/ra_engine/mimic/val.jsonl'))")
EPOCHS=$(python -c "import yaml; c=yaml.safe_load(open('${CONFIG}')); print(c.get('training',{}).get('epochs',15))")
BATCH_SIZE=$(python -c "import yaml; c=yaml.safe_load(open('${CONFIG}')); print(c.get('training',{}).get('batch_size',8))")
LR=$(python -c "import yaml; c=yaml.safe_load(open('${CONFIG}')); print(c.get('training',{}).get('learning_rate','2e-5'))")
GRAD_ACCUM=$(python -c "import yaml; c=yaml.safe_load(open('${CONFIG}')); print(c.get('training',{}).get('gradient_accumulation_steps',8))")
USE_BF16=$(python -c "import yaml; c=yaml.safe_load(open('${CONFIG}')); print(c.get('training',{}).get('bf16','true'))")
OUTPUT_DIR=$(python -c "import yaml; c=yaml.safe_load(open('${CONFIG}')); print(c.get('training',{}).get('output_dir','models/ra_engine/hcc_predictor'))")
PATIENCE=$(python -c "import yaml; c=yaml.safe_load(open('${CONFIG}')); print(c.get('training',{}).get('early_stopping_patience',5))")

echo "  Train data:  ${TRAIN_DATA}"
echo "  Val data:    ${VAL_DATA}"
echo "  Epochs:      ${EPOCHS}"
echo "  Batch size:  ${BATCH_SIZE} (effective: $((BATCH_SIZE * GRAD_ACCUM)))"
echo "  LR:          ${LR}"
echo "  Precision:   $(if [ "${USE_BF16}" = "true" ]; then echo 'BF16'; else echo 'FP16'; fi)"

# Build dataset if needed
if [ ! -f "${TRAIN_DATA}" ]; then
    echo "[3.5/5] Building MIMIC dataset first..."
    python -m ra_engine.cli build-mimic-dataset \
        --output-dir "$(dirname "${TRAIN_DATA}")" || {
        echo "ERROR: Dataset build failed. Provide training data at ${TRAIN_DATA}"
        exit 1
    }
fi

# Run training
echo "[4/5] Starting training..."
BF16_FLAG=""
FP16_FLAG="--fp16"
if [ "${USE_BF16}" = "true" ] || [ "${USE_BF16}" = "True" ]; then
    BF16_FLAG="--bf16"
    FP16_FLAG=""
fi

python -m ra_engine.cli train-hcc \
    --train-data "${TRAIN_DATA}" \
    --val-data "${VAL_DATA}" \
    --output-dir "${OUTPUT_DIR}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --grad-accum "${GRAD_ACCUM}" \
    --patience "${PATIENCE}" \
    ${BF16_FLAG} ${FP16_FLAG} \
    2>&1 | tee "models/training_$(date +%Y%m%d_%H%M%S).log"

# Post-training
echo "[5/5] Training complete!"
echo ""
echo "Model saved to: ${OUTPUT_DIR}"
echo ""

# Show final metrics
if [ -f "${OUTPUT_DIR}/training_history.json" ]; then
    python -c "
import json
h = json.load(open('${OUTPUT_DIR}/training_history.json'))
if h:
    last = h[-1]
    print('Final metrics:')
    for k, v in last.items():
        if isinstance(v, float):
            print(f'  {k}: {v:.4f}')
"
fi

echo "══════════════════════════════════════════════════════════"
echo "  Done! To sync model back:"
echo "  rsync -avz ${OUTPUT_DIR}/ local:${OUTPUT_DIR}/"
echo "══════════════════════════════════════════════════════════"
