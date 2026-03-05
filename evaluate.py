"""evaluate.py — Run KoBEST evaluation on base and fine-tuned Qwen3.5-0.8B."""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
# Fix library paths for cuDNN 9 and nvJitLink
_cudnn = os.path.expanduser("~/.local/lib/python3.10/site-packages/nvidia/cudnn/lib")
_nvjit = "/usr/local/lib/python3.10/dist-packages/nvidia/nvjitlink/lib"
os.environ["LD_LIBRARY_PATH"] = f"{_cudnn}:{_nvjit}:" + os.environ.get("LD_LIBRARY_PATH", "")

import argparse
import json
from pathlib import Path

import lm_eval
from lm_eval.models.huggingface import HFLM


MODEL_NAME = "Qwen/Qwen3.5-0.8B"
ADAPTER_PATH = "/home/jhjang/testing/qwen3.5-0.8b-korean-lora"
RESULTS_DIR = Path("/home/jhjang/testing/results")
KOBEST_TASKS = [
    "kobest_boolq",
    "kobest_copa",
    "kobest_hellaswag",
    "kobest_sentineg",
    "kobest_wic",
]


def run_evaluation(mode: str):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"=== Running KoBEST evaluation: {mode} ===")
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")

    # Build model kwargs
    model_args = f"pretrained={MODEL_NAME},dtype=bfloat16,trust_remote_code=True"
    if mode == "finetuned":
        model_args += f",peft={ADAPTER_PATH}"
        print(f"Loading adapter from: {ADAPTER_PATH}")

    results = lm_eval.simple_evaluate(
        model="hf",
        model_args=model_args,
        tasks=KOBEST_TASKS,
        batch_size="auto",
        device="cuda",
    )

    # Extract scores
    scores = {}
    for task_name in KOBEST_TASKS:
        task_results = results["results"].get(task_name, {})
        # lm-eval typically reports acc or acc_norm
        acc = task_results.get("acc,none", task_results.get("acc_norm,none", None))
        if acc is not None:
            scores[task_name] = round(acc, 4)
        else:
            # Fallback: grab first numeric metric
            for k, v in task_results.items():
                if isinstance(v, (int, float)) and not k.endswith("stderr"):
                    scores[task_name] = round(v, 4)
                    break

    print(f"\nScores ({mode}):")
    for task, score in scores.items():
        print(f"  {task}: {score}")

    # Save results
    output_file = RESULTS_DIR / f"{mode}.json"
    output_data = {
        "mode": mode,
        "model": MODEL_NAME,
        "scores": scores,
        "raw_results": {
            task: results["results"].get(task, {})
            for task in KOBEST_TASKS
        },
    }
    # Convert any non-serializable values
    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2, default=str)

    print(f"\nResults saved to {output_file}")
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["baseline", "finetuned"],
        required=True,
        help="Evaluation mode: 'baseline' for base model, 'finetuned' for LoRA model",
    )
    args = parser.parse_args()
    run_evaluation(args.mode)


if __name__ == "__main__":
    main()
