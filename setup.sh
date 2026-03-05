#!/bin/bash
# setup.sh — Install/upgrade dependencies for Qwen3.5-0.8B Korean fine-tuning
set -e

export CUDA_VISIBLE_DEVICES=2

echo "=== Upgrading transformers (need >= 4.51.0 for Qwen3.5) ==="
pip install --upgrade "transformers>=4.51.0"

echo "=== Installing lm-eval with HuggingFace backend ==="
pip install "lm-eval[hf]"

echo "=== Installing trl (SFTTrainer) ==="
pip install trl

echo "=== Installing peft (LoRA) ==="
pip install peft

echo "=== Installing datasets ==="
pip install datasets

echo "=== Installing accelerate ==="
pip install accelerate

echo "=== Verifying CUDA on GPU 2 ==="
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'CUDA device count: {torch.cuda.device_count()}')
if torch.cuda.is_available():
    print(f'Current device: {torch.cuda.current_device()}')
    print(f'Device name: {torch.cuda.get_device_name(0)}')
    print(f'Device memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
"

echo "=== Checking transformers version ==="
python3 -c "import transformers; print(f'transformers version: {transformers.__version__}')"

echo "=== Setup complete ==="
