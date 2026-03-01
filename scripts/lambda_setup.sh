#!/bin/bash
# Lambda Cloud A100 Setup for HCC V28 Training
# Run this on a fresh Lambda instance

set -e

echo "=== Lambda Cloud Setup for MedInsight RA Training ==="

# System packages
sudo apt-get update
sudo apt-get install -y git python3-pip python3-venv

# Clone or sync repo
# git clone <your-repo-url> ra-training-data-factory
cd /home/ubuntu/ra-training-data-factory

# Virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch with CUDA (Lambda has CUDA pre-installed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install all dependencies
pip install -r requirements.txt

# Install the package
pip install -e .

# Verify GPU
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}'); print(f'CUDA: {torch.version.cuda}')"

echo ""
echo "IMPORTANT: Copy your .env file to this machine:"
echo "  scp .env ubuntu@<lambda-ip>:/home/ubuntu/ra-training-data-factory/.env"
echo ""

echo "=== Setup complete. Ready to train. ==="
echo ""
echo "Run training:"
echo "  python -m hcc_bench_v28.train_tfidf_hcc"
echo "  python -m hcc_bench_v28.train_transformer_hcc"
echo "  python -m hcc_bench_v28.evaluate_hcc"
echo ""
echo "Or run full pipeline:"
echo "  python scripts/lambda_train.py"
