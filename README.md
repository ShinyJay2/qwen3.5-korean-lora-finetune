# Qwen3.5-0.8B Korean LoRA Fine-Tuning

LoRA fine-tuning of [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) on Korean instruction data, with quantitative before/after evaluation using the [KoBEST](https://huggingface.co/datasets/skt/kobest_v1) benchmark.

## Results

| Task | Baseline | Fine-tuned | Delta | Relative |
|------|----------|------------|-------|----------|
| BoolQ | 0.5933 | 0.6111 | +0.0178 | +3.00% |
| COPA | 0.5240 | 0.5400 | +0.0160 | +3.05% |
| HellaSwag | 0.3780 | 0.3780 | +0.0000 | 0.00% |
| SentiNeg | 0.7078 | 0.7607 | +0.0529 | +7.47% |
| WiC | 0.4881 | 0.4929 | +0.0048 | +0.98% |
| **Average** | **0.5382** | **0.5565** | **+0.0183** | **+3.40%** |

![Accuracy Comparison](results/charts/accuracy_comparison.png)

![Improvement Breakdown](results/charts/delta_chart.png)

## Overview

- **Base model**: Qwen/Qwen3.5-0.8B (753M parameters)
- **Dataset**: [Bingsu/ko_alpaca_data](https://huggingface.co/datasets/Bingsu/ko_alpaca_data) — 49,620 Korean instruction-following samples
- **Method**: LoRA (r=16, alpha=32, targeting q_proj and v_proj) — only 638,976 trainable parameters (0.085%)
- **Training**: 2 epochs, batch size 32 (effective), cosine LR schedule, ~1.5 hours on a single GPU
- **Evaluation**: KoBEST benchmark (5 tasks) via [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)

## Repository Structure

```
.
├── setup.sh                          # Install/upgrade dependencies
├── finetune.py                       # LoRA fine-tuning script
├── evaluate.py                       # KoBEST evaluation (baseline & fine-tuned)
├── compare.py                        # Print side-by-side result comparison
├── generate_report.py                # Generate PDF report with charts
├── qwen3.5-0.8b-korean-lora/        # Final LoRA adapter weights
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── tokenizer.json
│   └── tokenizer_config.json
└── results/
    ├── baseline.json                 # Baseline KoBEST scores
    ├── finetuned.json                # Fine-tuned KoBEST scores
    ├── finetune_report.pdf           # Full PDF report
    └── charts/                       # Chart images
        ├── accuracy_comparison.png
        ├── delta_chart.png
        └── f1_comparison.png
```

## How to Run

### Prerequisites

- Python 3.10+
- CUDA-compatible GPU (tested on NVIDIA L40S 48GB; smaller GPUs should work for 0.8B model)
- CUDA toolkit with cuDNN

### 1. Install Dependencies

```bash
bash setup.sh
```

This installs/upgrades: `transformers`, `trl`, `peft`, `datasets`, `accelerate`, `lm-eval[hf]`.

### 2. Run Baseline Evaluation

```bash
python3 evaluate.py --mode baseline
```

Evaluates the unmodified Qwen3.5-0.8B on all 5 KoBEST tasks. Results are saved to `results/baseline.json`.

### 3. Fine-Tune

```bash
python3 finetune.py
```

Trains a LoRA adapter on the ko_alpaca_data dataset for 2 epochs. The adapter is saved to `qwen3.5-0.8b-korean-lora/`.

**Training hyperparameters** (configurable at the top of `finetune.py`):

| Parameter | Default |
|-----------|---------|
| `MAX_SEQ_LENGTH` | 512 |
| `NUM_EPOCHS` | 2 |
| `BATCH_SIZE` | 16 |
| `GRADIENT_ACCUMULATION_STEPS` | 2 |
| `LEARNING_RATE` | 2e-4 |

### 4. Evaluate Fine-Tuned Model

```bash
python3 evaluate.py --mode finetuned
```

Evaluates the base model + LoRA adapter on the same KoBEST tasks. Results are saved to `results/finetuned.json`.

### 5. Compare Results

```bash
python3 compare.py
```

Prints a side-by-side comparison table:

```
=========================================================
  KoBEST Evaluation: Baseline vs Fine-tuned
  Model: Qwen/Qwen3.5-0.8B
=========================================================
Task                     Baseline   Fine-tuned      Delta
---------------------------------------------------------
kobest_boolq               0.5933       0.6111    +0.0178
kobest_copa                0.5240       0.5400    +0.0160
kobest_hellaswag           0.3780       0.3780    +0.0000
kobest_sentineg            0.7078       0.7607    +0.0529
kobest_wic                 0.4881       0.4929    +0.0048
---------------------------------------------------------
Average                    0.5382       0.5565    +0.0183
```

### 6. Generate PDF Report (Optional)

```bash
pip install fpdf2 matplotlib
python3 generate_report.py
```

Generates a detailed PDF report with charts at `results/finetune_report.pdf`.

## GPU Configuration

All scripts default to `CUDA_VISIBLE_DEVICES=2`. To change this, edit the `os.environ["CUDA_VISIBLE_DEVICES"]` line at the top of `finetune.py` and `evaluate.py`.

## Key Findings

- Fine-tuning improved 4 out of 5 KoBEST tasks with no degradation on any task
- **SentiNeg** saw the largest gain (+5.29 pp), likely because Korean sentiment/negation patterns benefited most from the instruction data
- **HellaSwag** was unchanged — commonsense reasoning depends more on world knowledge than language-specific patterns
- The WiC task showed a large **F1 improvement** (+10.45 pp) despite modest accuracy gains, indicating better positive-case detection
- Only 0.085% of parameters were trained, demonstrating the efficiency of LoRA for language adaptation

## License

The code in this repository is provided as-is for educational and research purposes. The base model ([Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)) and dataset ([ko_alpaca_data](https://huggingface.co/datasets/Bingsu/ko_alpaca_data)) are subject to their respective licenses.
