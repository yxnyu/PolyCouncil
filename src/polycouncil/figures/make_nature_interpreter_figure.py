#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def add_box(
    ax,
    xy,
    w,
    h,
    title,
    body,
    fc="#f6f8fb",
    ec="#274c77",
    lw=1.2,
    title_size=10.5,
    body_size=9.0,
):
    box = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(box)
    x, y = xy
    ax.text(
        x + 0.02 * w,
        y + h - 0.24 * h,
        title,
        fontsize=title_size,
        fontweight="bold",
        color="#0f172a",
        va="top",
        ha="left",
    )
    ax.text(
        x + 0.02 * w,
        y + h - 0.42 * h,
        body,
        fontsize=body_size,
        color="#1f2937",
        va="top",
        ha="left",
        linespacing=1.3,
    )


def add_arrow(ax, p0, p1, color="#1d3557", lw=1.4):
    arrow = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=lw,
        color=color,
        connectionstyle="arc3,rad=0.0",
    )
    ax.add_patch(arrow)


def build_figure(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(13.5, 8.0), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.32, 1.0], hspace=0.18)

    # Panel A: workflow
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.text(
        0.0,
        1.02,
        "A  Interpreter workflow for structure-grounded mechanism discovery",
        fontsize=12.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="#0b132b",
    )

    w = 0.145
    h = 0.58
    y0 = 0.25
    x_positions = [0.01, 0.172, 0.334, 0.496, 0.658, 0.820]

    titles = [
        "1. Data + target",
        "2. Feature importance",
        "3. Structure mapping",
        "4. Prompt builder",
        "5. LLM council",
        "6. Postprocess + report",
    ]
    bodies = [
        "Input: merged_final.csv\nTargets: QY / λex / λem\nFeatures: Morgan bits + Init%",
        "Train XGBoost\nMode: gain or hybrid\n(hybrid = tree + SHAP)",
        "Bit -> fragment class\nSMILES/SMARTS anchors\nEnrichment + co-occurrence",
        "Build top-k mechanism prompt\nEvidence table + constraints\nTop-k controls context width",
        "Generator -> Judge(s)\nRAG judge -> correction\nFinal JSON + ranking",
        "Replace bit jargon\nAttach feature_context\nEmit readable .md report",
    ]
    fill_colors = ["#edf2f7", "#e8f1fa", "#edf7f5", "#f7f4ea", "#f8eef5", "#eef5ff"]

    for x, title, body, fc in zip(x_positions, titles, bodies, fill_colors, strict=False):
        add_box(ax1, (x, y0), w, h, title, body, fc=fc)

    # Flow arrows
    for i in range(len(x_positions) - 1):
        x0 = x_positions[i] + w
        x1 = x_positions[i + 1]
        add_arrow(ax1, (x0 + 0.008, y0 + 0.50 * h), (x1 - 0.008, y0 + 0.50 * h))

    # Evidence loop annotations
    ax1.text(
        0.685,
        0.12,
        "Iterative artifacts saved:\n00_evidence -> 01_generator -> ... -> 14_final_normalized",
        fontsize=8.7,
        color="#334155",
        ha="left",
        va="center",
    )

    # Panel B: how to use
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.text(
        0.0,
        1.02,
        "B  How to use the interpreter (reproducible command-line protocol)",
        fontsize=12.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="#0b132b",
    )

    # Left: command template
    add_box(
        ax2,
        (0.01, 0.12),
        0.62,
        0.76,
        "Run command (example)",
        "python run_council_pipeline.py \\\n"
        "  --target lex \\\n"
        "  --mode easy \\\n"
        "  --top-k 20 \\\n"
        "  --retrain-importance \\\n"
        "  --retrain-importance-method hybrid \\\n"
        "  --hybrid-shap-percent 50",
        fc="#f7fbff",
        ec="#1d4e89",
        title_size=10.8,
        body_size=9.2,
    )

    # Right: outputs and interpretation guidance
    add_box(
        ax2,
        (0.66, 0.12),
        0.33,
        0.76,
        "Expected outputs",
        "1) council_runs/*_council.json\n"
        "2) council_runs/*_final.json\n"
        "3) council_runs/*_report.md\n"
        "4) council_runs/iter_*/*.json\n\n"
        "Interpretation checklist:\n"
        "- Use gain as primary ranking\n"
        "- Use enrichment as direction aid\n"
        "- Verify structural anchors\n"
        "- Keep mechanism text causal",
        fc="#f5f9f5",
        ec="#2f6f3e",
        title_size=10.8,
        body_size=9.1,
    )

    # Connector
    add_arrow(ax2, (0.63, 0.50), (0.66, 0.50), color="#334155", lw=1.2)

    fig.text(
        0.01,
        0.01,
        "Figure | LLM-council interpreter for polymer photophysics. "
        "The system converts feature importance into structure-grounded hypotheses, "
        "then refines them through multi-agent review and readability-normalized reporting.",
        fontsize=8.5,
        color="#334155",
        ha="left",
    )

    pdf_path = out_dir / "nature_figure_interpreter_workflow.pdf"
    svg_path = out_dir / "nature_figure_interpreter_workflow.svg"
    png_path = out_dir / "nature_figure_interpreter_workflow.png"

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=600)
    plt.close(fig)

    print(f"OK wrote {pdf_path}")
    print(f"OK wrote {svg_path}")
    print(f"OK wrote {png_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the Nature-style interpreter figure.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path.cwd() / "outputs" / "figures",
        help="Directory to write PDF/SVG/PNG outputs (default: ./outputs/figures)",
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    build_figure(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
