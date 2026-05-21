#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Circle, ConnectionPatch
from rdkit import Chem
from rdkit.Chem import Draw


def safe_float(v, default=np.nan):
    try:
        f = float(v)
        if math.isnan(f):
            return default
        return f
    except Exception:
        return default


def enrich_to_plot(v, clip=4.5):
    f = safe_float(v, default=0.0)
    if f == float("inf"):
        return clip
    if f == float("-inf"):
        return -clip
    return float(np.clip(f, -clip, clip))


def to_mol(smiles: str, smarts: str):
    mol = None
    if isinstance(smiles, str) and smiles.strip() and smiles.strip().lower() != "nan":
        mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None and isinstance(smarts, str) and smarts.strip() and smarts.strip().lower() != "nan":
        mol = Chem.MolFromSmarts(smarts.strip())
    return mol


def build_slots(n: int):
    # Around perimeter in axes-fraction coordinates.
    base = [
        (0.07, 0.90),
        (0.20, 0.95),
        (0.34, 0.97),
        (0.50, 0.97),
        (0.66, 0.97),
        (0.80, 0.95),
        (0.93, 0.90),
        (0.97, 0.76),
        (0.98, 0.60),
        (0.97, 0.44),
        (0.94, 0.28),
        (0.87, 0.13),
        (0.72, 0.06),
        (0.56, 0.03),
        (0.40, 0.03),
        (0.24, 0.05),
        (0.10, 0.11),
        (0.04, 0.24),
        (0.02, 0.40),
        (0.02, 0.56),
        (0.03, 0.72),
    ]
    if n <= len(base):
        return base[:n]
    out = []
    for i in range(n):
        out.append(base[i % len(base)])
    return out


def make_figure(mapped_csv: Path, target_label: str, top_n: int, out_prefix: Path):
    df = pd.read_csv(mapped_csv).copy()
    if "gain" not in df.columns:
        raise ValueError("mapped csv missing gain column")

    df["gain"] = pd.to_numeric(df["gain"], errors="coerce").fillna(0.0)
    df["enrich_plot"] = df.get("enrichment_log2", 0.0).map(enrich_to_plot)
    df["gain_plot"] = np.log10(df["gain"] + 1.0)
    gp = df["gain_plot"].to_numpy()
    df["gain_plot_centered"] = (gp - gp.mean()) / (gp.std() + 1e-9)

    selected = df.sort_values("gain", ascending=False).head(top_n).copy().reset_index(drop=True)
    selected_bits = set(selected["bit"].dropna().astype(int).tolist())

    fig, ax = plt.subplots(figsize=(15, 10), dpi=300)
    fig.patch.set_facecolor("white")

    x_all = df["enrich_plot"].to_numpy(dtype=float)
    y_all = df["gain_plot_centered"].to_numpy(dtype=float)
    ax.scatter(
        x_all,
        y_all,
        s=28,
        c="#d4d8dd",
        edgecolors="none",
        alpha=0.85,
        label="All mapped features",
        zorder=1,
    )

    mask_sel = df["bit"].fillna(-1).astype(int).isin(selected_bits)
    ax.scatter(
        df.loc[mask_sel, "enrich_plot"],
        df.loc[mask_sel, "gain_plot_centered"],
        s=44,
        c="#1f4ed8",
        edgecolors="white",
        linewidths=0.5,
        alpha=0.95,
        label="Annotated top features",
        zorder=2,
    )

    ax.axvline(0.0, color="black", lw=1.8, alpha=0.8, zorder=0)
    ax.axhline(0.0, color="black", lw=1.8, alpha=0.8, zorder=0)
    ax.grid(ls="--", lw=0.5, alpha=0.25)
    ax.set_xlabel(f"Enrichment log2 (High {target_label} positive)", fontsize=11)
    ax.set_ylabel("Centered log10(gain + 1)", fontsize=11)
    ax.set_title(
        f"XGBoost Importance Structural Map ({target_label})",
        fontsize=15,
        weight="bold",
    )

    slots = build_slots(len(selected))

    for i, row in selected.iterrows():
        x = safe_float(row["enrich_plot"], 0.0)
        y = safe_float(row["gain_plot_centered"], 0.0)
        sx, sy = slots[i]

        con = ConnectionPatch(
            xyA=(x, y),
            xyB=(sx, sy),
            coordsA="data",
            coordsB="axes fraction",
            axesA=ax,
            axesB=ax,
            arrowstyle="-",
            lw=1.1,
            ls=(0, (3, 3)),
            color="#9ca3af",
            zorder=0,
        )
        ax.add_artist(con)

        # number badge
        badge = Circle(
            (sx, sy - 0.055),
            0.018,
            transform=ax.transAxes,
            facecolor="white",
            edgecolor="#1f4ed8",
            lw=1.7,
            zorder=4,
            clip_on=False,
        )
        ax.add_patch(badge)
        ax.text(
            sx,
            sy - 0.055,
            str(i + 1),
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=8.5,
            color="#1f4ed8",
            weight="bold",
            zorder=5,
            clip_on=False,
        )

        mol = to_mol(row.get("example_fragment_smiles", ""), row.get("example_fragment_smarts", ""))
        if mol is not None:
            img = Draw.MolToImage(mol, size=(280, 190))
            oi = OffsetImage(np.asarray(img), zoom=0.26)
            ab = AnnotationBbox(
                oi,
                (sx, sy),
                xycoords=ax.transAxes,
                frameon=False,
                box_alignment=(0.5, 0.5),
                pad=0.0,
            )
            ax.add_artist(ab)
        else:
            txt = f"bit {int(row['bit']) if pd.notna(row['bit']) else '?'}\n{row.get('substructure_class', 'Unknown')}"
            ax.text(
                sx,
                sy,
                txt,
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=7.5,
                color="#111827",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#9ca3af", lw=0.8),
                zorder=4,
            )

    for s in ax.spines.values():
        s.set_alpha(0.4)

    ax.legend(loc="upper left", fontsize=9, frameon=False)
    fig.text(
        0.01,
        0.02,
        f"Source: {mapped_csv.name} | top_n={top_n} | "
        "x: enrichment_log2 (clipped), y: centered log10(gain+1)",
        fontsize=8.5,
        color="#374151",
    )

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png = out_prefix.with_suffix(".png")
    pdf = out_prefix.with_suffix(".pdf")
    svg = out_prefix.with_suffix(".svg")
    fig.savefig(png, dpi=600, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    print(f"OK wrote {png}")
    print(f"OK wrote {pdf}")
    print(f"OK wrote {svg}")


def main():
    ap = argparse.ArgumentParser(description="Create a Nature-style xgboost importance structural layout figure.")
    ap.add_argument("--mapped", default="data/importance/xgb_qy_feature_importance_mapped.csv")
    ap.add_argument("--target-label", default="QY")
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--out-prefix", default="outputs/figures/xgb_qy_importance_layout")
    args = ap.parse_args()

    make_figure(
        mapped_csv=Path(args.mapped),
        target_label=args.target_label,
        top_n=args.top_n,
        out_prefix=Path(args.out_prefix),
    )


if __name__ == "__main__":
    main()
