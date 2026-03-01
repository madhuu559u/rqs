#!/bin/bash
# Deploy data to Lambda Cloud
LAMBDA_IP=${1:?"Usage: ./lambda_deploy.sh <lambda-ip>"}
REMOTE_DIR="/home/ubuntu/ra-training-data-factory"

echo "Deploying to Lambda at $LAMBDA_IP..."

# Sync code
rsync -avz --exclude '.venv' --exclude '__pycache__' --exclude '*.pyc' \
  --exclude 'models/' --exclude '.git' \
  ./ ubuntu@$LAMBDA_IP:$REMOTE_DIR/

# Sync data (including generated datasets)
rsync -avz data/ ubuntu@$LAMBDA_IP:$REMOTE_DIR/data/

# Sync .env
scp .env ubuntu@$LAMBDA_IP:$REMOTE_DIR/.env

echo "Done. SSH in and run:"
echo "  ssh ubuntu@$LAMBDA_IP"
echo "  cd $REMOTE_DIR"
echo "  source scripts/lambda_setup.sh"
echo "  python scripts/lambda_train.py"
