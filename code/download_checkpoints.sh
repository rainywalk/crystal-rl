#!/bin/bash
# Checkpoint Download Helper for Chemeleon2
# Downloads model checkpoints from HuggingFace using hf-mirror.com

set -e

echo "=== Chemeleon2 Checkpoint Download Helper ==="
echo

# Configure HF mirror for Chinese networks
export HF_ENDPOINT=https://hf-mirror.com
echo "✓ HF_ENDPOINT set to: $HF_ENDPOINT"

# Activate virtual environment
source .venv/bin/activate
echo "✓ Virtual environment activated"
echo

# Verify huggingface_hub is installed
python -c "import huggingface_hub; print(f'✓ huggingface_hub version: {huggingface_hub.__version__}')" || {
    echo "✗ huggingface_hub not found. Install dependencies first:"
    echo "  uv pip install -e '.[training]'"
    exit 1
}

echo
echo "=== Checkpoint Configuration ==="
cat checkpoints/checkpoints.yaml | grep -A 2 "hf_repo:\|local_dir:"
echo

echo "=== Downloading Checkpoints ==="
echo "This will download 6 checkpoints (~3-4 GB total)"
echo

# Test download with one checkpoint
echo "[1/6] Testing download: mp_20_vae..."
python -c "
from src.utils.checkpoint import get_checkpoint
path = get_checkpoint('mp_20_vae')
print(f'✓ Downloaded to: {path}')
print(f'  Size: {path.stat().st_size / (1024**2):.1f} MB')
"

echo
echo "[2/6] Downloading: mp_20_ldm_base..."
python -c "
from src.utils.checkpoint import get_checkpoint
path = get_checkpoint('mp_20_ldm_base')
print(f'✓ Downloaded to: {path}')
print(f'  Size: {path.stat().st_size / (1024**2):.1f} MB')
"

echo
echo "[3/6] Downloading: mp_20_ldm_rl..."
python -c "
from src.utils.checkpoint import get_checkpoint
path = get_checkpoint('mp_20_ldm_rl')
print(f'✓ Downloaded to: {path}')
print(f'  Size: {path.stat().st_size / (1024**2):.1f} MB')
"

echo
echo "[4/6] Downloading: alex_mp_20_vae..."
python -c "
from src.utils.checkpoint import get_checkpoint
path = get_checkpoint('alex_mp_20_vae')
print(f'✓ Downloaded to: {path}')
print(f'  Size: {path.stat().st_size / (1024**2):.1f} MB')
"

echo
echo "[5/6] Downloading: alex_mp_20_ldm_base..."
python -c "
from src.utils.checkpoint import get_checkpoint
path = get_checkpoint('alex_mp_20_ldm_base')
print(f'✓ Downloaded to: {path}')
print(f'  Size: {path.stat().st_size / (1024**2):.1f} MB')
"

echo
echo "[6/6] Downloading: alex_mp_20_ldm_rl..."
python -c "
from src.utils.checkpoint import get_checkpoint
path = get_checkpoint('alex_mp_20_ldm_rl')
print(f'✓ Downloaded to: {path}')
print(f'  Size: {path.stat().st_size / (1024**2):.1f} MB')
"

echo
echo "=== Download Summary ==="
du -sh checkpoints/
ls -lh checkpoints/v0.0.1/*/vae/*.ckpt checkpoints/v0.0.1/*/ldm/*.ckpt 2>/dev/null || echo "Checkpoints directory structure:"
find checkpoints/ -name "*.ckpt" -exec ls -lh {} \;

echo
echo "✅ All checkpoints downloaded successfully!"
echo
echo "Next steps:"
echo "  1. Obtain benchmark assets (see reports/data_report.md)"
echo "  2. Switch to GPU mode"
echo "  3. Run baseline generation test"
echo "  4. Begin RL training"
