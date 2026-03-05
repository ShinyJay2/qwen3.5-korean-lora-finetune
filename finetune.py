"""finetune.py — LoRA fine-tuning of Qwen3.5-0.8B on Korean instruction data."""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
# Fix library paths for cuDNN 9 and nvJitLink
_cudnn = os.path.expanduser("~/.local/lib/python3.10/site-packages/nvidia/cudnn/lib")
_nvjit = "/usr/local/lib/python3.10/dist-packages/nvidia/nvjitlink/lib"
os.environ["LD_LIBRARY_PATH"] = f"{_cudnn}:{_nvjit}:" + os.environ.get("LD_LIBRARY_PATH", "")

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig


MODEL_NAME = "Qwen/Qwen3.5-0.8B"
DATASET_NAME = "Bingsu/ko_alpaca_data"
OUTPUT_DIR = "/home/jhjang/testing/qwen3.5-0.8b-korean-lora"
MAX_SEQ_LENGTH = 512
NUM_EPOCHS = 2
BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 2
LEARNING_RATE = 2e-4


def format_chat(example, tokenizer):
    """Format ko_alpaca_data into Qwen chat template."""
    instruction = example["instruction"]
    inp = example.get("input", "")
    output = example["output"]

    if inp and inp.strip():
        user_content = f"{instruction}\n\n{inp}"
    else:
        user_content = instruction

    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": output},
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text}


def main():
    print(f"Using CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")

    # Load tokenizer and model
    print(f"\nLoading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Configure LoRA
    print("\nConfiguring LoRA...")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load and format dataset
    print(f"\nLoading dataset: {DATASET_NAME}")
    dataset = load_dataset(DATASET_NAME, split="train")
    print(f"Dataset size: {len(dataset)} samples")

    dataset = dataset.map(
        lambda ex: format_chat(ex, tokenizer),
        remove_columns=dataset.column_names,
    )

    # Training config
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=50,
        save_strategy="epoch",
        max_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",
        report_to="none",
    )

    # Train
    print("\nStarting training...")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    trainer.train()

    # Save adapter
    print(f"\nSaving adapter to {OUTPUT_DIR}")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\nFine-tuning complete!")


if __name__ == "__main__":
    main()
