#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────
# lambda_sync.sh — rsync code + configs to Lambda H100 instance
# Usage: ./scripts/lambda_sync.sh <LAMBDA_IP> [SSH_KEY_PATH]
# ─────────────────────────────────────────────────────────

set -euo pipefail

LAMBDA_IP="${1:?Usage: $0 <LAMBDA_IP> [SSH_KEY_PATH]}"
SSH_KEY="${2:-~/.ssh/id_rsa}"
REMOTE_USER="ubuntu"
REMOTE_DIR="/home/${REMOTE_USER}/ra-training-data-factory"

echo "══════════════════════════════════════════════════════════"
echo "  Lambda H100 Sync"
echo "  Target: ${REMOTE_USER}@${LAMBDA_IP}:${REMOTE_DIR}"
echo "══════════════════════════════════════════════════════════"

# Create remote directory
ssh -i "${SSH_KEY}" -o StrictHostKeyChecking=no "${REMOTE_USER}@${LAMBDA_IP}" \
  "mkdir -p ${REMOTE_DIR}/{data/reference,data/cache,models/ra_engine,configs}"

# Sync code (exclude large/unnecessary files)
echo "[1/4] Syncing code..."
rsync -avz --progress \
  -e "ssh -i ${SSH_KEY} -o StrictHostKeyChecking=no" \
  --exclude='venv/' \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.git/' \
  --exclude='models/' \
  --exclude='data/hcc_bench_v28/datasets/' \
  --exclude='data/intermediate/' \
  --exclude='data/cache/' \
  --exclude='backups/' \
  --exclude='notebooks/' \
  --exclude='*.pkl' \
  --exclude='*.tar.gz' \
  ./ "${REMOTE_USER}@${LAMBDA_IP}:${REMOTE_DIR}/"

# Sync reference data
echo "[2/4] Syncing reference data..."
rsync -avz --progress \
  -e "ssh -i ${SSH_KEY} -o StrictHostKeyChecking=no" \
  data/reference/ "${REMOTE_USER}@${LAMBDA_IP}:${REMOTE_DIR}/data/reference/"

# Sync training config
echo "[3/4] Syncing training config..."
rsync -avz --progress \
  -e "ssh -i ${SSH_KEY} -o StrictHostKeyChecking=no" \
  configs/ "${REMOTE_USER}@${LAMBDA_IP}:${REMOTE_DIR}/configs/"

# Sync .env (for API keys)
echo "[4/4] Syncing environment..."
rsync -avz --progress \
  -e "ssh -i ${SSH_KEY} -o StrictHostKeyChecking=no" \
  .env "${REMOTE_USER}@${LAMBDA_IP}:${REMOTE_DIR}/.env"

echo ""
echo "══════════════════════════════════════════════════════════"
echo "  Sync complete!"
echo ""
echo "  SSH:  ssh -i ${SSH_KEY} ${REMOTE_USER}@${LAMBDA_IP}"
echo "  Dir:  cd ${REMOTE_DIR}"
echo "  Train: bash scripts/lambda_train_hcc.sh"
echo "══════════════════════════════════════════════════════════"
