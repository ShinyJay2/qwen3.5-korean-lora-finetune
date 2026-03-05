"""generate_report.py — Create a polished PDF report of the fine-tuning experiment."""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
from fpdf import FPDF

RESULTS_DIR = "/home/jhjang/testing/results"
OUTPUT_PDF = "/home/jhjang/testing/results/finetune_report.pdf"
CHART_DIR = "/home/jhjang/testing/results/charts"

# ── Load data ────────────────────────────────────────────────────────────────

with open(os.path.join(RESULTS_DIR, "baseline.json")) as f:
    baseline = json.load(f)
with open(os.path.join(RESULTS_DIR, "finetuned.json")) as f:
    finetuned = json.load(f)

TASKS = ["kobest_boolq", "kobest_copa", "kobest_hellaswag", "kobest_sentineg", "kobest_wic"]
TASK_LABELS = ["BoolQ", "COPA", "HellaSwag", "SentiNeg", "WiC"]

base_acc = [baseline["raw_results"][t]["acc,none"] for t in TASKS]
ft_acc = [finetuned["raw_results"][t]["acc,none"] for t in TASKS]
base_stderr = [baseline["raw_results"][t]["acc_stderr,none"] for t in TASKS]
ft_stderr = [finetuned["raw_results"][t]["acc_stderr,none"] for t in TASKS]
deltas = [ft - b for ft, b in zip(ft_acc, base_acc)]

base_f1 = [baseline["raw_results"][t].get("f1,none", 0) for t in TASKS]
ft_f1 = [finetuned["raw_results"][t].get("f1,none", 0) for t in TASKS]

# ── Generate charts ──────────────────────────────────────────────────────────

os.makedirs(CHART_DIR, exist_ok=True)

COLOR_BASE = "#5B8DB8"
COLOR_FT = "#E8834A"
COLOR_POS = "#4CAF50"
COLOR_NEG = "#E74C3C"
COLOR_ZERO = "#9E9E9E"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Chart 1: Side-by-side accuracy comparison
fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(len(TASK_LABELS))
w = 0.32
bars1 = ax.bar(x - w/2, [v * 100 for v in base_acc], w, label="Baseline",
               color=COLOR_BASE, edgecolor="white", linewidth=0.5,
               yerr=[v * 100 for v in base_stderr], capsize=3, error_kw={"lw": 1})
bars2 = ax.bar(x + w/2, [v * 100 for v in ft_acc], w, label="Fine-tuned (LoRA)",
               color=COLOR_FT, edgecolor="white", linewidth=0.5,
               yerr=[v * 100 for v in ft_stderr], capsize=3, error_kw={"lw": 1})

ax.set_ylabel("Accuracy (%)")
ax.set_title("KoBEST Benchmark: Baseline vs Fine-tuned", fontsize=13, fontweight="bold", pad=12)
ax.set_xticks(x)
ax.set_xticklabels(TASK_LABELS)
ax.set_ylim(25, 85)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
ax.legend(loc="upper left", framealpha=0.9)
ax.grid(axis="y", alpha=0.3)

for bar, val in zip(bars1, base_acc):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8,
            f"{val*100:.1f}", ha="center", va="bottom", fontsize=8, color="#444")
for bar, val in zip(bars2, ft_acc):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8,
            f"{val*100:.1f}", ha="center", va="bottom", fontsize=8, color="#444")

plt.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "accuracy_comparison.png"), dpi=200, bbox_inches="tight")
plt.close()

# Chart 2: Delta chart
fig, ax = plt.subplots(figsize=(9, 3.5))
colors = [COLOR_POS if d > 0.001 else (COLOR_NEG if d < -0.001 else COLOR_ZERO) for d in deltas]
bars = ax.barh(TASK_LABELS[::-1], [d * 100 for d in deltas[::-1]],
               color=colors[::-1], edgecolor="white", linewidth=0.5, height=0.55)
ax.set_xlabel("Accuracy Change (percentage points)")
ax.set_title("Improvement After Fine-Tuning", fontsize=13, fontweight="bold", pad=12)
ax.axvline(0, color="#333", linewidth=0.8)
ax.grid(axis="x", alpha=0.3)
ax.set_xlim(-1, 7)

for bar, d in zip(bars, deltas[::-1]):
    label = f"+{d*100:.2f} pp" if d >= 0 else f"{d*100:.2f} pp"
    ax.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
            label, ha="left", va="center", fontsize=9, fontweight="bold",
            color=COLOR_POS if d > 0.001 else COLOR_ZERO)

plt.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "delta_chart.png"), dpi=200, bbox_inches="tight")
plt.close()

# Chart 3: F1 comparison
fig, ax = plt.subplots(figsize=(9, 4.5))
bars1 = ax.bar(x - w/2, [v * 100 for v in base_f1], w, label="Baseline",
               color=COLOR_BASE, edgecolor="white", linewidth=0.5)
bars2 = ax.bar(x + w/2, [v * 100 for v in ft_f1], w, label="Fine-tuned (LoRA)",
               color=COLOR_FT, edgecolor="white", linewidth=0.5)

ax.set_ylabel("F1 Score (%)")
ax.set_title("KoBEST F1 Scores: Baseline vs Fine-tuned", fontsize=13, fontweight="bold", pad=12)
ax.set_xticks(x)
ax.set_xticklabels(TASK_LABELS)
ax.set_ylim(20, 85)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
ax.legend(loc="upper left", framealpha=0.9)
ax.grid(axis="y", alpha=0.3)

for bar, val in zip(bars1, base_f1):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
            f"{val*100:.1f}", ha="center", va="bottom", fontsize=8, color="#444")
for bar, val in zip(bars2, ft_f1):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
            f"{val*100:.1f}", ha="center", va="bottom", fontsize=8, color="#444")

plt.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "f1_comparison.png"), dpi=200, bbox_inches="tight")
plt.close()

print("Charts generated.")

# ── Build PDF ────────────────────────────────────────────────────────────────

FONT_DIR = "/usr/share/fonts/truetype/dejavu"


class Report(FPDF):
    def __init__(self):
        super().__init__()
        self.add_font("DejaVu", "", os.path.join(FONT_DIR, "DejaVuSans.ttf"))
        self.add_font("DejaVu", "B", os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf"))
        self.add_font("DejaVu", "I", os.path.join(FONT_DIR, "DejaVuSans-Oblique.ttf"))
        self.add_font("DejaVuMono", "", os.path.join(FONT_DIR, "DejaVuSansMono.ttf"))
        self.set_auto_page_break(auto=True, margin=20)

    def header(self):
        if self.page_no() > 1:
            self.set_font("DejaVu", "I", 8)
            self.set_text_color(140, 140, 140)
            self.cell(0, 8, "Fine-Tuning Report: Qwen3.5-0.8B on Korean Instruction Data", align="L")
            self.cell(0, 8, f"Page {self.page_no()}", align="R", new_x="LMARGIN", new_y="NEXT")
            self.set_draw_color(200, 200, 200)
            self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
            self.ln(4)

    def footer(self):
        pass

    def section_title(self, num, title):
        self.set_font("DejaVu", "B", 14)
        self.set_text_color(44, 62, 80)
        self.ln(4)
        self.cell(0, 9, f"{num}. {title}", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(52, 152, 219)
        self.set_line_width(0.6)
        self.line(self.l_margin, self.get_y(), self.l_margin + 60, self.get_y())
        self.set_line_width(0.2)
        self.ln(5)

    def sub_title(self, num, title):
        self.set_font("DejaVu", "B", 11)
        self.set_text_color(52, 73, 94)
        self.ln(2)
        self.cell(0, 7, f"{num} {title}", new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def body_text(self, text):
        self.set_font("DejaVu", "", 10)
        self.set_text_color(50, 50, 50)
        self.multi_cell(0, 5.5, text)
        self.ln(2)

    def key_value_table(self, rows, col1_w=65, col2_w=110):
        self.set_font("DejaVu", "", 9.5)
        for i, (k, v) in enumerate(rows):
            if i % 2 == 0:
                self.set_fill_color(245, 247, 250)
            else:
                self.set_fill_color(255, 255, 255)
            self.set_font("DejaVu", "B", 9.5)
            self.set_text_color(60, 60, 60)
            self.cell(col1_w, 7, k, border=0, fill=True)
            self.set_font("DejaVu", "", 9.5)
            self.set_text_color(50, 50, 50)
            self.cell(col2_w, 7, v, border=0, fill=True, new_x="LMARGIN", new_y="NEXT")
        self.ln(3)

    def data_table(self, headers, rows, col_widths, highlight_last_row=False):
        # Header
        self.set_font("DejaVu", "B", 9)
        self.set_fill_color(44, 62, 80)
        self.set_text_color(255, 255, 255)
        for i, (h, w) in enumerate(zip(headers, col_widths)):
            align = "L" if i == 0 else "C"
            self.cell(w, 7, h, border=0, fill=True, align=align)
        self.ln()

        # Rows
        self.set_font("DejaVu", "", 9)
        for ri, row in enumerate(rows):
            is_last = (ri == len(rows) - 1) and highlight_last_row
            if is_last:
                self.set_fill_color(232, 245, 233)
                self.set_font("DejaVu", "B", 9)
            elif ri % 2 == 0:
                self.set_fill_color(250, 250, 252)
            else:
                self.set_fill_color(255, 255, 255)
            self.set_text_color(50, 50, 50)
            for i, (val, w) in enumerate(zip(row, col_widths)):
                align = "L" if i == 0 else "C"
                # Color the delta column
                if i == len(row) - 1 and not is_last:
                    if val.startswith("+") and val != "+0.0000":
                        self.set_text_color(46, 125, 50)
                    elif val.startswith("-"):
                        self.set_text_color(198, 40, 40)
                    else:
                        self.set_text_color(120, 120, 120)
                self.cell(w, 7, val, border=0, fill=True, align=align)
                self.set_text_color(50, 50, 50)
            self.ln()
            if is_last:
                self.set_font("DejaVu", "", 9)
        self.ln(3)


pdf = Report()

# ── Title page ───────────────────────────────────────────────────────────────
pdf.add_page()
pdf.ln(35)
pdf.set_font("DejaVu", "B", 26)
pdf.set_text_color(44, 62, 80)
pdf.cell(0, 14, "Fine-Tuning Report", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.ln(3)
pdf.set_font("DejaVu", "", 15)
pdf.set_text_color(100, 100, 100)
pdf.cell(0, 10, "Qwen3.5-0.8B on Korean Instruction Data", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.ln(2)
pdf.set_draw_color(52, 152, 219)
pdf.set_line_width(1)
pdf.line(65, pdf.get_y(), 145, pdf.get_y())
pdf.set_line_width(0.2)
pdf.ln(10)

pdf.set_font("DejaVu", "", 11)
pdf.set_text_color(80, 80, 80)
pdf.cell(0, 8, "LoRA Fine-Tuning with KoBEST Benchmark Evaluation", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.ln(25)

pdf.set_font("DejaVu", "", 10)
pdf.set_text_color(120, 120, 120)
info_items = [
    ("Model", "Qwen/Qwen3.5-0.8B (753M parameters)"),
    ("Dataset", "Bingsu/ko_alpaca_data (49,620 samples)"),
    ("Method", "LoRA (r=16, 638,976 trainable params, 0.085%)"),
    ("Benchmark", "KoBEST (5 tasks)"),
    ("Result", "+1.83 pp average accuracy improvement"),
]
for label, value in info_items:
    pdf.set_font("DejaVu", "B", 10)
    pdf.cell(30, 7, f"{label}:", align="R")
    pdf.set_font("DejaVu", "", 10)
    pdf.cell(0, 7, f"  {value}", new_x="LMARGIN", new_y="NEXT")

# ── Section 1: Objective ─────────────────────────────────────────────────────
pdf.add_page()
pdf.section_title("1", "Objective")
pdf.body_text(
    "The goal of this experiment was to fine-tune a small-scale large language model on Korean "
    "instruction-following data using parameter-efficient methods (LoRA), and to quantitatively "
    "measure whether the fine-tuning improves the model's Korean language understanding "
    "capabilities using the KoBEST benchmark."
)

# ── Section 2: Base Model ────────────────────────────────────────────────────
pdf.section_title("2", "Base Model")
pdf.body_text(
    "Qwen3.5-0.8B is a causal language model (decoder-only transformer) from Alibaba's "
    "Qwen3.5 family. It is a multilingual model with support for Chinese, English, and other "
    "languages, but it is not specifically optimized for Korean."
)
pdf.key_value_table([
    ("Model", "Qwen/Qwen3.5-0.8B"),
    ("Source", "HuggingFace"),
    ("Architecture", "Decoder-only Transformer (Causal LM)"),
    ("Parameters", "753,032,000 (~0.8B)"),
    ("Precision", "bfloat16"),
    ("Vocabulary", "248,064 tokens (multilingual)"),
])

# ── Section 3: Fine-Tuning Dataset ───────────────────────────────────────────
pdf.section_title("3", "Fine-Tuning Dataset")
pdf.key_value_table([
    ("Dataset", "Bingsu/ko_alpaca_data"),
    ("Source", "HuggingFace Datasets"),
    ("Size", "49,620 samples"),
    ("Language", "Korean"),
])
pdf.body_text(
    "Each sample contains three fields: instruction (a task description in Korean), "
    "input (optional additional context), and output (the expected response). "
    "This is a Korean translation/adaptation of the Stanford Alpaca instruction-following "
    "dataset, covering question answering, summarization, translation, creative writing, "
    "reasoning, and general knowledge tasks."
)
pdf.body_text(
    "Preprocessing: Each sample was formatted into the Qwen chat template using the model's "
    "built-in apply_chat_template() method, with the instruction (and input, if present) as "
    "the user role and the output as the assistant role. No system prompt was used."
)

# ── Section 4: Fine-Tuning Method ────────────────────────────────────────────
pdf.section_title("4", "Fine-Tuning Method")
pdf.sub_title("4.1", "Technique: LoRA (Low-Rank Adaptation)")
pdf.body_text(
    "Rather than updating all 753M parameters, LoRA inserts small trainable low-rank matrices "
    "into specific attention layers, keeping the base model weights frozen. This drastically "
    "reduces memory usage and training time while preserving most of the model's pre-trained knowledge."
)

pdf.sub_title("4.2", "LoRA Configuration")
pdf.key_value_table([
    ("Rank (r)", "16"),
    ("Alpha", "32"),
    ("Target modules", "q_proj, v_proj"),
    ("Dropout", "0.05"),
    ("Bias", "None"),
    ("Trainable params", "638,976 / 753,032,000 (0.0849%)"),
])
pdf.body_text(
    "Only 0.085% of the model's parameters were trained. The remaining 99.9% stayed frozen."
)

pdf.sub_title("4.3", "Training Hyperparameters")
pdf.key_value_table([
    ("Epochs", "2"),
    ("Batch size", "16 per device"),
    ("Grad. accumulation", "2 steps (effective batch size: 32)"),
    ("Learning rate", "2e-4"),
    ("LR scheduler", "Cosine decay"),
    ("Warmup", "5% of total steps"),
    ("Precision", "bfloat16 (mixed precision)"),
    ("Max sequence length", "512 tokens"),
    ("Total steps", "3,102"),
    ("Optimizer", "AdamW (default)"),
])

pdf.sub_title("4.4", "Training Results")
pdf.key_value_table([
    ("Training time", "5,857 seconds (~1 hour 37 minutes)"),
    ("Throughput", "16.94 samples/sec, 0.53 steps/sec"),
    ("Final loss", "1.956"),
    ("Token accuracy", "59.19%"),
    ("Trainer", "SFTTrainer (trl v0.29.0)"),
])

# ── Section 5: Evaluation ────────────────────────────────────────────────────
pdf.add_page()
pdf.section_title("5", "Evaluation Method")
pdf.sub_title("5.1", "Benchmark: KoBEST")
pdf.body_text(
    "The model was evaluated using KoBEST, a comprehensive Korean language understanding "
    "benchmark. Evaluation was performed using the lm-evaluation-harness framework (v0.4.11) "
    "with the HuggingFace backend. Both models were evaluated under identical conditions "
    "using log-likelihood scoring in bfloat16 precision."
)

pdf.sub_title("5.2", "Tasks")
task_headers = ["Task", "Description", "Samples"]
task_widths = [30, 120, 25]
task_rows = [
    ["BoolQ", "Yes/no question answering given a Korean passage", "1,260"],
    ["COPA", "Select the more plausible cause or effect", "500"],
    ["HellaSwag", "Choose the most plausible sentence continuation", "500"],
    ["SentiNeg", "Sentiment detection including negation handling", "~500"],
    ["WiC", "Determine if a word has the same meaning in two contexts", "1,404"],
]
pdf.data_table(task_headers, task_rows, task_widths)

# ── Section 6: Results ───────────────────────────────────────────────────────
pdf.section_title("6", "Results")

pdf.sub_title("6.1", "Accuracy Comparison")
acc_headers = ["Task", "Baseline", "Fine-tuned", "Delta", "Relative"]
acc_widths = [33, 30, 30, 30, 30]
acc_rows = []
for i, t in enumerate(TASK_LABELS):
    rel = (deltas[i] / base_acc[i]) * 100 if base_acc[i] else 0
    acc_rows.append([
        t,
        f"{base_acc[i]:.4f}",
        f"{ft_acc[i]:.4f}",
        f"{deltas[i]:+.4f}",
        f"{rel:+.2f}%",
    ])
avg_b = np.mean(base_acc)
avg_f = np.mean(ft_acc)
avg_d = avg_f - avg_b
avg_r = (avg_d / avg_b) * 100
acc_rows.append(["Average", f"{avg_b:.4f}", f"{avg_f:.4f}", f"{avg_d:+.4f}", f"{avg_r:+.2f}%"])
pdf.data_table(acc_headers, acc_rows, acc_widths, highlight_last_row=True)

# Chart: accuracy comparison
pdf.image(os.path.join(CHART_DIR, "accuracy_comparison.png"), x=12, w=186)
pdf.ln(5)

# Chart: delta
pdf.add_page()
pdf.sub_title("6.2", "Improvement Breakdown")
pdf.image(os.path.join(CHART_DIR, "delta_chart.png"), x=12, w=186)
pdf.ln(5)

pdf.sub_title("6.3", "F1 Score Comparison")
f1_headers = ["Task", "Baseline F1", "Fine-tuned F1", "Delta"]
f1_widths = [35, 35, 35, 35]
f1_rows = []
for i, t in enumerate(TASK_LABELS):
    d = ft_f1[i] - base_f1[i]
    f1_rows.append([t, f"{base_f1[i]:.4f}", f"{ft_f1[i]:.4f}", f"{d:+.4f}"])
pdf.data_table(f1_headers, f1_rows, f1_widths)

pdf.image(os.path.join(CHART_DIR, "f1_comparison.png"), x=12, w=186)

# ── Section 7: Analysis ──────────────────────────────────────────────────────
pdf.add_page()
pdf.section_title("7", "Analysis")

pdf.sub_title("7.1", "Overall Assessment")
pdf.body_text(
    "The fine-tuning produced a modest but consistent improvement across most Korean "
    "language understanding tasks. The average accuracy improved by +1.83 percentage points "
    "(3.40% relative), with 4 out of 5 tasks showing gains and no task showing a degradation."
)

pdf.sub_title("7.2", "Per-Task Analysis")
pdf.set_font("DejaVu", "B", 10)
pdf.set_text_color(46, 125, 50)
pdf.cell(0, 6, "SentiNeg (+5.29 pp, +7.47% relative) — Strongest improvement", new_x="LMARGIN", new_y="NEXT")
pdf.set_text_color(50, 50, 50)
pdf.body_text(
    "Sentiment analysis with negation detection is heavily dependent on understanding Korean "
    "grammatical patterns, particularly negation constructs. The Korean instruction data likely "
    "contained many examples that helped the model better grasp these patterns."
)

pdf.set_font("DejaVu", "B", 10)
pdf.set_text_color(46, 125, 50)
pdf.cell(0, 6, "BoolQ (+1.78 pp, +3.00% relative)", new_x="LMARGIN", new_y="NEXT")
pdf.set_text_color(50, 50, 50)
pdf.body_text(
    "A meaningful improvement in Korean reading comprehension. The instruction-following data "
    "likely improved the model's ability to extract factual information from Korean passages."
)

pdf.set_font("DejaVu", "B", 10)
pdf.set_text_color(46, 125, 50)
pdf.cell(0, 6, "COPA (+1.60 pp, +3.05% relative)", new_x="LMARGIN", new_y="NEXT")
pdf.set_text_color(50, 50, 50)
pdf.body_text(
    "A moderate improvement in causal reasoning. The diverse instruction types in ko_alpaca_data "
    "exposed the model to more Korean causal language patterns."
)

pdf.set_font("DejaVu", "B", 10)
pdf.set_text_color(46, 125, 50)
pdf.cell(0, 6, "WiC (+0.48 pp accuracy, +10.45 pp F1)", new_x="LMARGIN", new_y="NEXT")
pdf.set_text_color(50, 50, 50)
pdf.body_text(
    "While accuracy improved only slightly, the F1 score showed a substantial improvement "
    "(+10.45 pp), suggesting the model became significantly better at identifying positive "
    "cases of same-word-sense usage, even if overall accuracy moved marginally."
)

pdf.set_font("DejaVu", "B", 10)
pdf.set_text_color(120, 120, 120)
pdf.cell(0, 6, "HellaSwag (+0.00 pp) — Unchanged", new_x="LMARGIN", new_y="NEXT")
pdf.set_text_color(50, 50, 50)
pdf.body_text(
    "HellaSwag tests commonsense reasoning and sentence completion, which relies more on world "
    "knowledge than Korean language-specific understanding. The instruction data, focused on "
    "task-following rather than commonsense knowledge, did not contribute to this capability."
)

pdf.sub_title("7.3", "Key Takeaways")
pdf.body_text(
    "Efficiency: Training only 0.085% of parameters (639K out of 753M) kept the training "
    "feasible on a single GPU in under 2 hours."
)
pdf.body_text(
    "No degradation: No task showed a decrease in standard accuracy, meaning the fine-tuning "
    "did not cause catastrophic forgetting of the base model's capabilities."
)
pdf.body_text(
    "Targeted improvement: The gains were strongest in tasks most related to Korean language "
    "patterns (sentiment, reading comprehension), which aligns with the nature of the training data."
)

pdf.sub_title("7.4", "Limitations")
pdf.body_text(
    "The improvements, while consistent, are relatively small. This is expected given: "
    "(1) the base model (0.8B parameters) has limited capacity for absorbing new knowledge; "
    "(2) only 2 epochs of training were used; "
    "(3) the LoRA rank of 16 constrains the expressiveness of the adaptation; "
    "(4) the ko_alpaca_data is general-purpose instruction data, not specifically curated for "
    "the evaluation tasks."
)
pdf.body_text(
    "Some improvements fall within standard error margins. Only SentiNeg's improvement (+0.053) "
    "clearly exceeds its standard error (~0.022)."
)

# ── Section 8: Conclusion ────────────────────────────────────────────────────
pdf.section_title("8", "Conclusion")
pdf.body_text(
    "The results are positive but not transformative. For a quick, low-cost fine-tuning run "
    "(~1.5 hours, 0.085% parameters trained), achieving a consistent +1.83 pp average "
    "improvement across a standard Korean benchmark is a reasonable outcome. The fine-tuning "
    "successfully improved the model's Korean language understanding without harming any "
    "existing capabilities, demonstrating that even a small LoRA adaptation with general-purpose "
    "Korean instruction data can meaningfully improve a multilingual model's performance on "
    "Korean-specific tasks."
)
pdf.body_text(
    "To achieve larger gains, one could consider: increasing LoRA rank, targeting more "
    "attention layers (k_proj, o_proj, gate_proj), using a larger or more curated Korean "
    "dataset, training for more epochs, or starting from a larger base model."
)

# ── Save ──────────────────────────────────────────────────────────────────────
pdf.output(OUTPUT_PDF)
print(f"\nPDF report saved to: {OUTPUT_PDF}")
print(f"Charts saved to: {CHART_DIR}/")
