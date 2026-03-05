"""compare.py — Parse and compare baseline vs fine-tuned KoBEST results."""

import json
from pathlib import Path


RESULTS_DIR = Path("/home/jhjang/testing/results")


def main():
    baseline_file = RESULTS_DIR / "baseline.json"
    finetuned_file = RESULTS_DIR / "finetuned.json"

    if not baseline_file.exists():
        print(f"ERROR: {baseline_file} not found. Run evaluate.py --mode baseline first.")
        return
    if not finetuned_file.exists():
        print(f"ERROR: {finetuned_file} not found. Run evaluate.py --mode finetuned first.")
        return

    with open(baseline_file) as f:
        baseline = json.load(f)
    with open(finetuned_file) as f:
        finetuned = json.load(f)

    baseline_scores = baseline["scores"]
    finetuned_scores = finetuned["scores"]

    all_tasks = sorted(set(list(baseline_scores.keys()) + list(finetuned_scores.keys())))

    # Print table
    header = f"{'Task':<22} {'Baseline':>10} {'Fine-tuned':>12} {'Delta':>10}"
    sep = "-" * len(header)

    print()
    print("=" * len(header))
    print("  KoBEST Evaluation: Baseline vs Fine-tuned")
    print(f"  Model: {baseline.get('model', 'N/A')}")
    print("=" * len(header))
    print(header)
    print(sep)

    baseline_vals = []
    finetuned_vals = []

    for task in all_tasks:
        b = baseline_scores.get(task)
        ft = finetuned_scores.get(task)

        b_str = f"{b:.4f}" if b is not None else "N/A"
        ft_str = f"{ft:.4f}" if ft is not None else "N/A"

        if b is not None and ft is not None:
            delta = ft - b
            delta_str = f"{delta:+.4f}"
            baseline_vals.append(b)
            finetuned_vals.append(ft)
        else:
            delta_str = "N/A"

        print(f"{task:<22} {b_str:>10} {ft_str:>12} {delta_str:>10}")

    print(sep)

    if baseline_vals and finetuned_vals:
        avg_base = sum(baseline_vals) / len(baseline_vals)
        avg_ft = sum(finetuned_vals) / len(finetuned_vals)
        avg_delta = avg_ft - avg_base
        print(f"{'Average':<22} {avg_base:>10.4f} {avg_ft:>12.4f} {avg_delta:>+10.4f}")

    print()


if __name__ == "__main__":
    main()
