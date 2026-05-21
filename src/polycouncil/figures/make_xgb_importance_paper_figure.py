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
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

RDLogger.DisableLog("rdApp.*")


def _to_float(v, default=0.0):
    try:
        f = float(v)
        if math.isnan(f):
            return default
        return f
    except Exception:
        return default


def _clip_enrichment(v, lim=4.0):
    f = _to_float(v, default=0.0)
    if f == float("inf"):
        return lim
    if f == float("-inf"):
        return -lim
    return float(np.clip(f, -lim, lim))


def _prep(
    df: pd.DataFrame,
    jitter_sigma: float = 0.0,
    jitter_band: float = 0.0,
    jitter_seed: int = 0,
    x_jitter_sigma: float = 0.0,
    x_jitter_zero_band: float = 0.0,
    x_jitter_edge_band: float = 0.0,
    enrich_clip_lim: float = 4.0,
) -> pd.DataFrame:
    out = df.copy()
    out["gain"] = pd.to_numeric(out.get("gain", 0.0), errors="coerce").fillna(0.0)
    out["x"] = out.get("enrichment_log2", 0.0).map(lambda v: _clip_enrichment(v, lim=enrich_clip_lim))
    g = out["gain"].to_numpy(dtype=float)
    g_pos = g[g > 0]
    if g_pos.size > 0:
        eps = max(float(np.min(g_pos)) * 0.5, 1e-12)
    else:
        eps = 1e-12
    y = np.log10(g + eps)
    y_med = float(np.median(y))
    y_iqr = float(np.percentile(y, 75) - np.percentile(y, 25))
    if y_iqr < 1e-5:
        # If distribution collapses (many exact zeros), use rank spread to avoid
        # artificial horizontal lines at the clipping boundary.
        ranks = pd.Series(y).rank(method="average", pct=True).to_numpy(dtype=float)
        y_scaled = (ranks - 0.5) * 7.0
    else:
        y_scaled = (y - y_med) / (y_iqr + 1e-9)
    y_scaled = np.clip(y_scaled, -3.6, 3.6)
    x_vals = out["x"].to_numpy(dtype=float).copy()
    rng = np.random.default_rng(jitter_seed)
    if jitter_sigma > 0 and jitter_band > 0:
        mask = np.abs(y_scaled) <= jitter_band
        if np.any(mask):
            y_scaled[mask] = y_scaled[mask] + rng.normal(0.0, jitter_sigma, int(mask.sum()))
            y_scaled = np.clip(y_scaled, -3.6, 3.6)
    if x_jitter_sigma > 0:
        # Spread points stacked around x=0.
        if x_jitter_zero_band > 0:
            mask_zero = np.abs(x_vals) <= x_jitter_zero_band
            if np.any(mask_zero):
                x_vals[mask_zero] = x_vals[mask_zero] + rng.normal(0.0, x_jitter_sigma, int(mask_zero.sum()))
        # Spread points clipped to +/- enrich_clip_lim (often due +/-inf enrichment).
        if x_jitter_edge_band > 0:
            mask_pos_edge = np.abs(x_vals - enrich_clip_lim) <= x_jitter_edge_band
            mask_neg_edge = np.abs(x_vals + enrich_clip_lim) <= x_jitter_edge_band
            if np.any(mask_pos_edge):
                x_vals[mask_pos_edge] = x_vals[mask_pos_edge] + rng.normal(0.0, x_jitter_sigma, int(mask_pos_edge.sum()))
            if np.any(mask_neg_edge):
                x_vals[mask_neg_edge] = x_vals[mask_neg_edge] + rng.normal(0.0, x_jitter_sigma, int(mask_neg_edge.sum()))
        x_vals = np.clip(x_vals, -enrich_clip_lim - 0.2, enrich_clip_lim + 0.2)
    out["y"] = y_scaled
    out["x"] = x_vals
    return out


def _slot_pool(n_points: int):
    # Dense ring around the plot, intentionally outside axes for cleaner readability.
    n_slots = max(36, n_points * 3)
    center_x, center_y = 0.5, 0.5
    radius_x, radius_y = 0.58, 0.51
    angles = np.linspace(np.deg2rad(155), np.deg2rad(-205), n_slots, endpoint=False)
    slots = []
    for a in angles:
        sx = center_x + radius_x * math.cos(a)
        sy = center_y + radius_y * math.sin(a)
        sx = float(np.clip(sx, -0.03, 1.03))
        sy = float(np.clip(sy, -0.03, 1.03))
        slots.append((sx, sy))
    return slots


def _assign_slots_by_angle(points_xy: np.ndarray, slots):
    # Monotonic angle mapping to reduce connector crossing.
    px = points_xy[:, 0]
    py = points_xy[:, 1]
    p_ang = np.arctan2(py, px)

    sx = np.array([s[0] - 0.5 for s in slots], dtype=float)
    sy = np.array([s[1] - 0.5 for s in slots], dtype=float)
    s_ang = np.arctan2(sy, sx)

    p_order = np.argsort(p_ang)
    s_order = np.argsort(s_ang)

    out = [None] * len(points_xy)
    for p_idx, s_idx in zip(p_order, s_order, strict=False):
        out[p_idx] = slots[s_idx]
    return out


def _to_mol(smiles: str, smarts: str):
    mol = None
    if isinstance(smiles, str) and smiles.strip() and smiles.strip().lower() != "nan":
        mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None and isinstance(smarts, str) and smarts.strip() and smarts.strip().lower() != "nan":
        mol = Chem.MolFromSmarts(smarts.strip())
    return mol


def _point_color(enrich: float):
    if enrich >= 0.45:
        return "#0f4eb3"
    if enrich <= -0.45:
        return "#58a7ff"
    return "#8b9fbe"


def _badge_offset(slot_xy):
    vx = slot_xy[0] - 0.5
    vy = slot_xy[1] - 0.5
    norm = math.sqrt(vx * vx + vy * vy) + 1e-9
    return (slot_xy[0] + 0.046 * vx / norm, slot_xy[1] + 0.046 * vy / norm)


def draw_figure(
    mapped_csv: Path,
    target_label: str,
    top_n: int,
    out_prefix: Path,
    highlight_gain_gt: float = 0.0,
    jitter_sigma: float = 0.0,
    jitter_band: float = 0.0,
    jitter_seed: int = 0,
    x_jitter_sigma: float = 0.0,
    x_jitter_zero_band: float = 0.0,
    x_jitter_edge_band: float = 0.0,
    enrich_clip_lim: float = 4.0,
):
    df = pd.read_csv(mapped_csv)
    df = _prep(
        df,
        jitter_sigma=jitter_sigma,
        jitter_band=jitter_band,
        jitter_seed=jitter_seed,
        x_jitter_sigma=x_jitter_sigma,
        x_jitter_zero_band=x_jitter_zero_band,
        x_jitter_edge_band=x_jitter_edge_band,
        enrich_clip_lim=enrich_clip_lim,
    ).sort_values("gain", ascending=False).reset_index(drop=True)
    selected = df.head(top_n).copy().reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(15.8, 10.6), dpi=320)
    fig.subplots_adjust(left=0.1, right=0.9, bottom=0.12, top=0.84)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f9fafb")

    ax.scatter(
        df["x"],
        df["y"],
        s=14,
        c="#ccd3df",
        alpha=0.56,
        edgecolors="none",
        zorder=1,
    )

    highlight_mask = df["gain"] > float(highlight_gain_gt)
    highlighted = df.loc[highlight_mask].copy()
    highlight_colors = [_point_color(v) for v in highlighted["x"].tolist()]
    ax.scatter(
        highlighted["x"],
        highlighted["y"],
        s=34,
        c=highlight_colors,
        edgecolors="white",
        linewidths=0.5,
        alpha=0.93,
        zorder=3,
    )

    ax.axhline(0.0, color="#111827", lw=1.9, alpha=0.85, zorder=0)
    ax.axvline(0.0, color="#111827", lw=1.9, alpha=0.85, zorder=0)
    ax.grid(axis="y", ls="--", lw=0.45, alpha=0.18)

    x_lim = max(2.5, float(np.quantile(np.abs(df["x"]), 0.98)) + 0.35)
    y_lim = max(2.2, float(np.quantile(np.abs(df["y"]), 0.98)) + 0.35)
    ax.set_xlim(-x_lim, x_lim)
    ax.set_ylim(-y_lim, y_lim)

    slot_pool = _slot_pool(len(selected))
    keep = np.linspace(0, len(slot_pool) - 1, len(selected), dtype=int)
    slots = [slot_pool[i] for i in keep]
    points_xy = selected[["x", "y"]].to_numpy(dtype=float)
    placed_slots = _assign_slots_by_angle(points_xy, slots)

    if top_n <= 14:
        zoom = 0.28
    elif top_n <= 20:
        zoom = 0.22
    else:
        zoom = 0.18

    for rank, row in selected.iterrows():
        x = _to_float(row["x"], 0.0)
        y = _to_float(row["y"], 0.0)
        sx, sy = placed_slots[rank]

        connector = ConnectionPatch(
            xyA=(x, y),
            coordsA="data",
            axesA=ax,
            xyB=(sx, sy),
            coordsB="axes fraction",
            axesB=ax,
            arrowstyle="-",
            linestyle=(0, (2.2, 2.8)),
            lw=0.95,
            color="#aeb7c7",
            alpha=0.95,
            zorder=2,
        )
        ax.add_artist(connector)

        mol = _to_mol(row.get("example_fragment_smiles", ""), row.get("example_fragment_smarts", ""))
        if mol is not None:
            img = Draw.MolToImage(mol, size=(360, 220))
            oi = OffsetImage(np.asarray(img), zoom=zoom)
            ab = AnnotationBbox(
                oi,
                (sx, sy),
                xycoords=ax.transAxes,
                frameon=True,
                box_alignment=(0.5, 0.5),
                pad=0.18,
                bboxprops=dict(boxstyle="round,pad=0.12", fc="white", ec="#dde2ec", lw=0.9, alpha=0.98),
                zorder=5,
            )
            ax.add_artist(ab)
        else:
            bit = int(row["bit"]) if pd.notna(row.get("bit")) else -1
            cls = str(row.get("substructure_class", "Unknown"))
            ax.text(
                sx,
                sy,
                f"bit {bit}\n{cls}",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=7.6,
                color="#1f2937",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c8ceda", lw=0.8),
                zorder=5,
            )

        bx, by = _badge_offset((sx, sy))
        circle = Circle(
            (bx, by),
            radius=0.017,
            transform=ax.transAxes,
            facecolor="#1d4ed8",
            edgecolor="white",
            lw=1.2,
            zorder=7,
            clip_on=False,
        )
        ax.add_patch(circle)
        ax.text(
            bx,
            by,
            f"{rank + 1}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=8.0,
            color="white",
            weight="bold",
            zorder=8,
            clip_on=False,
        )

    fig.suptitle(
        f"XGBoost Feature-Importance Structure Map ({target_label})",
        fontsize=19,
        weight="bold",
        y=0.965,
    )
    ax.set_xlabel(f"Enrichment log2 (High {target_label} side > 0)", fontsize=11.5)
    ax.set_ylabel("Scaled importance (log10 gain with epsilon)", fontsize=11.5)

    legend = [
        plt.Line2D([], [], marker="o", ls="", color="#0f4eb3", markersize=7, label=f"High-{target_label} enriched"),
        plt.Line2D([], [], marker="o", ls="", color="#58a7ff", markersize=7, label=f"Low-{target_label} enriched"),
        plt.Line2D([], [], marker="o", ls="", color="#ccd3df", markersize=7, label="Background mapped features"),
        plt.Line2D([], [], marker="o", ls="", color="#8b9fbe", markersize=7, label=f"Highlighted (gain > {highlight_gain_gt:g})"),
    ]
    ax.legend(
        handles=legend,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#e5e7eb",
        framealpha=0.95,
        fontsize=9,
    )

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_alpha(0.38)
    ax.spines["bottom"].set_alpha(0.38)
    ax.tick_params(axis="both", labelsize=10.5, colors="#374151")

    fig.text(
        0.012,
        0.012,
        f"Data: {mapped_csv.name} | top_n={top_n} | highlight_gain_gt={highlight_gain_gt:g} | connector layout: angle-matched perimeter slots",
        fontsize=8.6,
        color="#374151",
    )

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png = out_prefix.with_suffix(".png")
    pdf = out_prefix.with_suffix(".pdf")
    svg = out_prefix.with_suffix(".svg")
    fig.savefig(png, dpi=700, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    print(f"OK wrote {png}")
    print(f"OK wrote {pdf}")
    print(f"OK wrote {svg}")


def main():
    ap = argparse.ArgumentParser(description="Nature-like xgboost importance structure figure.")
    ap.add_argument("--mapped", default="data/importance/xgb_qy_feature_importance_mapped.csv")
    ap.add_argument("--target-label", default="QY")
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--highlight-gain-gt", type=float, default=0.0)
    ap.add_argument("--jitter-sigma", type=float, default=0.08)
    ap.add_argument("--jitter-band", type=float, default=0.12)
    ap.add_argument("--x-jitter-sigma", type=float, default=0.11)
    ap.add_argument("--x-jitter-zero-band", type=float, default=0.03)
    ap.add_argument("--x-jitter-edge-band", type=float, default=0.02)
    ap.add_argument("--enrich-clip-lim", type=float, default=4.0)
    ap.add_argument("--jitter-seed", type=int, default=0)
    ap.add_argument("--out-prefix", default="outputs/figures/xgb_qy_importance_paper")
    args = ap.parse_args()

    draw_figure(
        mapped_csv=Path(args.mapped),
        target_label=args.target_label,
        top_n=args.top_n,
        out_prefix=Path(args.out_prefix),
        highlight_gain_gt=args.highlight_gain_gt,
        jitter_sigma=args.jitter_sigma,
        jitter_band=args.jitter_band,
        jitter_seed=args.jitter_seed,
        x_jitter_sigma=args.x_jitter_sigma,
        x_jitter_zero_band=args.x_jitter_zero_band,
        x_jitter_edge_band=args.x_jitter_edge_band,
        enrich_clip_lim=args.enrich_clip_lim,
    )


if __name__ == "__main__":
    main()
