"""Build the comparison tables and report figures from finished training runs.

Run after train.py has been run for each model:
  python src/compare.py --data-root /path/to/gtsrb --runs outputs/smallcnn outputs/resnet18

Writes into --output-dir (default outputs/report):
  comparison_table.csv / .tex     model comparison (accuracy, F1, params, time)
  dataset_table.tex               dataset description table for the report
  class_distribution.png          training images per class
  sample_images.png               one example image per class
  val_accuracy_comparison.png     validation accuracy of all runs on one plot
  methodology.png                 pipeline / methodology figure
  per_class_f1_comparison.png     per-class F1 of each model on the test set
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd
from PIL import Image


def latex_escape(text: str) -> str:
    return str(text).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = "l" + "r" * (len(df.columns) - 1)
    lines = [r"\begin{table}[ht]", r"\centering", rf"\caption{{{caption}}}",
             rf"\label{{{label}}}", rf"\begin{{tabular}}{{{cols}}}", r"\hline",
             " & ".join(latex_escape(c) for c in df.columns) + r" \\", r"\hline"]
    for _, row in df.iterrows():
        lines.append(" & ".join(latex_escape(v) for v in row.values) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def comparison(runs: list[Path], out: Path):
    rows = []
    for run in runs:
        m = json.loads((run / "metrics.json").read_text())
        rows.append({
            "Model": m["model"],
            "Pretrained": "Yes" if m["pretrained"] else "No",
            "Input": f'{m["input_size"]}x{m["input_size"]}',
            "Parameters": f'{m["parameters"] / 1e6:.2f}M',
            "Best epoch": f'{m["best_epoch"]}/{m["epochs"]}',
            "Val acc (%)": f'{m["best_val_accuracy"] * 100:.2f}',
            "Test acc (%)": f'{m["test_accuracy"] * 100:.2f}',
            "Test macro F1": f'{m["test_macro_f1"]:.4f}',
            "Train time (s)": f'{m["train_time_sec"]:.0f}',
        })
    df = pd.DataFrame(rows)
    df.to_csv(out / "comparison_table.csv", index=False)
    (out / "comparison_table.tex").write_text(
        df_to_latex(df, "Comparison of models on the GTSRB test set.", "tab:comparison"))
    print(df.to_string(index=False))

    # validation accuracy of every run on one plot
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for run, row in zip(runs, rows):
        h = pd.read_csv(run / "history.csv")
        ax.plot(h.epoch, h.val_acc * 100, "o-", label=row["Model"])
    ax.set(xlabel="Epoch", ylabel="Validation accuracy (%)",
           title="Validation accuracy by model")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(out / "val_accuracy_comparison.png", dpi=200)
    plt.close(fig)

    # per-class F1 of every run
    fig, ax = plt.subplots(figsize=(11, 3.8))
    width = 0.8 / len(runs)
    for k, (run, row) in enumerate(zip(runs, rows)):
        rep = pd.read_csv(run / "classification_report.csv", index_col=0)
        rep = rep.loc[[str(i) for i in range(43) if str(i) in rep.index]]
        xs = [int(i) + (k - (len(runs) - 1) / 2) * width for i in rep.index]
        ax.bar(xs, rep["f1-score"], width=width, label=row["Model"])
    ax.set(xlabel="Class ID", ylabel="F1 score", title="Per-class F1 on the test set",
           xticks=range(43), ylim=(0, 1.05))
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "per_class_f1_comparison.png", dpi=200)
    plt.close(fig)


def dataset_assets(root: Path, out: Path):
    train = pd.read_csv(root / "Train.csv")
    test = pd.read_csv(root / "Test.csv")
    counts = train.ClassId.value_counts().sort_index()
    table = pd.DataFrame([
        ("Dataset", "German Traffic Sign Recognition Benchmark (GTSRB)"),
        ("Task", "Single-image, 43-class classification"),
        ("Training images", f"{len(train):,}"),
        ("Test images", f"{len(test):,}"),
        ("Classes", str(train.ClassId.nunique())),
        ("Images per class (train)", f"{counts.min()} -- {counts.max()}"),
        ("Image size (px)",
         f'{int(train.Width.min())}x{int(train.Height.min())} to '
         f'{int(train.Width.max())}x{int(train.Height.max())}'
         if {"Width", "Height"}.issubset(train.columns) else "varies"),
        ("Format", "RGB PNG with sign bounding box (ROI) in CSV"),
        ("Source", "Stallkamp et al. (2011); Kaggle mirror"),
    ], columns=["Property", "Value"])
    table.to_csv(out / "dataset_table.csv", index=False)
    (out / "dataset_table.tex").write_text(
        df_to_latex(table, "Description of the GTSRB dataset.", "tab:dataset"))

    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.bar(counts.index, counts.values, color="#2b6cb0")
    ax.set(xlabel="Class ID", ylabel="Training images", xticks=range(43),
           title="Class distribution of the GTSRB training set")
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(out / "class_distribution.png", dpi=200)
    plt.close(fig)

    examples = train.groupby("ClassId").head(1).sort_values("ClassId")
    fig, axes = plt.subplots(4, 11, figsize=(11, 4.4))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, row) in zip(axes.flat, examples.iterrows()):
        with Image.open(root / row.Path) as img:
            ax.imshow(img.convert("RGB").resize((48, 48)))
        ax.set_title(str(row.ClassId), fontsize=8)
    fig.suptitle("One training example per class")
    fig.tight_layout()
    fig.savefig(out / "sample_images.png", dpi=200)
    plt.close(fig)


def methodology_figure(out: Path):
    steps = [
        ("GTSRB\nimages + CSV", "#e2e8f0"),
        ("Preprocess\nROI crop, resize,\nnormalise", "#bee3f8"),
        ("Split\ntrain / val (by track)\n+ official test", "#bee3f8"),
        ("Train models\nSmall CNN\nResNet-18 (pretrained)", "#c6f6d5"),
        ("Select best\nepoch on\nvalidation", "#c6f6d5"),
        ("Evaluate on test\naccuracy, F1,\nconfusion matrix", "#fefcbf"),
    ]
    fig, ax = plt.subplots(figsize=(12, 2.6))
    ax.set_xlim(0, len(steps) * 2)
    ax.set_ylim(0, 2)
    ax.axis("off")
    for i, (text, colour) in enumerate(steps):
        x = i * 2 + 0.15
        ax.add_patch(FancyBboxPatch((x, 0.35), 1.6, 1.3, boxstyle="round,pad=0.05",
                                    fc=colour, ec="#2d3748", lw=1.2))
        ax.text(x + 0.8, 1.0, text, ha="center", va="center", fontsize=9)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + 1.68, 1.0), (x + 2.07, 1.0),
                                         arrowstyle="-|>", mutation_scale=14, lw=1.4))
    ax.set_title("Methodology pipeline", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "methodology.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/report"))
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison(args.runs, args.output_dir)
    dataset_assets(args.data_root, args.output_dir)
    methodology_figure(args.output_dir)
    print(f"report assets written to {args.output_dir}/")


if __name__ == "__main__":
    main()
