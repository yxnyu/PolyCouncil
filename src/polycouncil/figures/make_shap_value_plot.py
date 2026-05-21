#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from xgboost import XGBRegressor

try:
    import shap
except Exception:
    shap = None


@dataclass
class FPConfig:
    radius: int = 4
    n_bits: int = 2048


def mol_from_smiles(smiles: str) -> Chem.Mol | None:
    if smiles is None:
        return None
    s = str(smiles).strip()
    if not s or s.lower() == "nan":
        return None
    try:
        return Chem.MolFromSmiles(s)
    except Exception:
        return None


def morgan_fp(mol: Chem.Mol | None, cfg: FPConfig) -> np.ndarray:
    if mol is None:
        return np.zeros(cfg.n_bits, dtype=np.uint8)
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, cfg.radius, nBits=cfg.n_bits)
    arr = np.zeros((cfg.n_bits,), dtype=np.uint8)
    from rdkit.DataStructs import ConvertToNumpyArray

    ConvertToNumpyArray(bv, arr)
    return arr


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def train_test_split_idx(n: int, test_size: float = 0.2, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_test = int(round(n * test_size))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return train_idx, test_idx


def build_matrix(df: pd.DataFrame, cfg: FPConfig):
    num_col = "Initiator Percentage (%)"
    smi_col = "Initiator +anhydride+epoxy+[*]"
    if num_col not in df.columns:
        raise ValueError(f"Missing numeric column: {num_col}")
    if smi_col not in df.columns:
        raise ValueError(f"Missing smiles column: {smi_col}")

    num = safe_numeric(df[num_col]).fillna(0.0).to_numpy(dtype=float).reshape(-1, 1)
    smiles = df[smi_col].astype(str).tolist()
    fps = np.vstack([morgan_fp(mol_from_smiles(s), cfg) for s in smiles]).astype(float)
    X = np.hstack([num, fps])
    feature_names = [num_col] + [f"{smi_col}_FP_{i}" for i in range(cfg.n_bits)]
    return X, feature_names


def fit_and_shap(X: np.ndarray, y: np.ndarray, engine: str = "shap") -> np.ndarray:
    train_idx, _ = train_test_split_idx(len(y), test_size=0.2, seed=0)
    model = XGBRegressor(random_state=0)
    model.fit(X[train_idx], y[train_idx])
    if engine == "shap":
        if shap is None:
            raise RuntimeError("shap package is not available, use --engine xgb fallback.")
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[0]
        sv = np.asarray(sv, dtype=float)
        if sv.ndim != 2:
            raise RuntimeError(f"Unexpected SHAP shape from shap.TreeExplainer: {sv.shape}")
        return sv
    booster = model.get_booster()
    sv = booster.predict(xgb.DMatrix(X), pred_contribs=True)
    return sv[:, :-1]


def short_name(feature_name: str) -> str:
    if feature_name == "Initiator Percentage (%)":
        return "Initiator %"
    if "_FP_" in feature_name:
        return "substruct_" + feature_name.rsplit("_FP_", 1)[1]
    return feature_name


def rank_jitter(n: int, max_jitter: float = 0.36) -> np.ndarray:
    if n <= 1:
        return np.zeros(n, dtype=float)
    base = np.linspace(-max_jitter, max_jitter, n)
    return base


def make_beeswarm(
    shap_values: np.ndarray,
    X: np.ndarray,
    feature_names: list[str],
    top_n: int,
    title: str,
    out_prefix: Path,
    no_jitter: bool = True,
    point_size: float = 42.0,
    color_by: str = "shap",
    official_beeswarm: bool = False,
    hollow_points: bool = True,
):
    if official_beeswarm:
        if shap is None:
            raise RuntimeError("official_beeswarm requires shap package.")
        # Follow official SHAP plotting API/style.
        display_names = [short_name(f) for f in feature_names]
        exp = shap.Explanation(values=shap_values, data=X, feature_names=display_names)
        fig = plt.figure(figsize=(12.8, 8.5), dpi=320)
        shap.plots.beeswarm(
            exp,
            max_display=top_n,
            color=plt.get_cmap("coolwarm"),
            s=point_size,
            show=False,
            plot_size=None,
            color_bar=True,
            color_bar_label="Feature value",
        )
        ax = plt.gca()
        ax.set_title(title, fontsize=16.5, weight="bold", pad=10)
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

        mean_abs = np.abs(shap_values).mean(axis=0)
        top_idx = np.argsort(mean_abs)[::-1][:top_n]
        table = pd.DataFrame(
            {
                "rank": np.arange(1, len(top_idx) + 1),
                "feature": [feature_names[j] for j in top_idx],
                "feature_short": [short_name(feature_names[j]) for j in top_idx],
                "mean_abs_shap": mean_abs[top_idx],
            }
        )
        csv_path = out_prefix.with_name(out_prefix.name + "_top_features.csv")
        table.to_csv(csv_path, index=False)
        print(f"OK wrote {csv_path}")
        return

    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(12.8, 8.5), dpi=320)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fafbfc")

    cmap = plt.cm.coolwarm
    for pos, j in enumerate(top_idx):
        s = shap_values[:, j]
        f = X[:, j]
        ord_idx = np.argsort(s)
        s_ord = s[ord_idx]
        f_ord = f[ord_idx]

        if color_by == "shap":
            lo = np.quantile(s_ord, 0.02)
            hi = np.quantile(s_ord, 0.98)
            if hi <= lo:
                cval = np.full_like(s_ord, 0.5, dtype=float)
            else:
                cval = np.clip((s_ord - lo) / (hi - lo), 0.0, 1.0)
        else:
            # Feature-value color normalization per feature for readability.
            lo = np.quantile(f_ord, 0.05)
            hi = np.quantile(f_ord, 0.95)
            if hi <= lo:
                cval = np.full_like(f_ord, 0.5, dtype=float)
            else:
                cval = np.clip((f_ord - lo) / (hi - lo), 0.0, 1.0)

        if no_jitter:
            y = np.full(len(s_ord), top_n - 1 - pos, dtype=float)
        else:
            jitter = rank_jitter(len(s_ord), max_jitter=0.34)
            y = (top_n - 1 - pos) + jitter
        if hollow_points:
            edge_colors = cmap(cval)
            ax.scatter(
                s_ord,
                y,
                s=point_size,
                facecolors="none",
                edgecolors=edge_colors,
                linewidths=1.15,
                alpha=0.92,
                zorder=3,
            )
        else:
            ax.scatter(
                s_ord,
                y,
                c=cval,
                cmap=cmap,
                s=point_size,
                alpha=0.9,
                edgecolors="none",
                zorder=3,
            )

    ax.axvline(0.0, color="#111827", lw=1.6, alpha=0.9, zorder=1)
    ax.grid(axis="x", ls="--", lw=0.45, alpha=0.22)
    ax.set_yticks(np.arange(top_n))
    ax.set_yticklabels([short_name(feature_names[j]) for j in top_idx[::-1]], fontsize=9.2)
    ax.set_xlabel("SHAP value", fontsize=11.5)
    ax.set_ylabel("Feature", fontsize=11.5)
    ax.set_title(title, fontsize=16.5, weight="bold", pad=10)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.012, fraction=0.032)
    if color_by == "shap":
        cbar.set_label("SHAP value (low -> high)", fontsize=10)
    else:
        cbar.set_label("Feature value (low -> high)", fontsize=10)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_alpha(0.38)
    ax.spines["bottom"].set_alpha(0.38)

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

    table = pd.DataFrame(
        {
            "rank": np.arange(1, len(top_idx) + 1),
            "feature": [feature_names[j] for j in top_idx],
            "feature_short": [short_name(feature_names[j]) for j in top_idx],
            "mean_abs_shap": mean_abs[top_idx],
        }
    )
    csv_path = out_prefix.with_name(out_prefix.name + "_top_features.csv")
    table.to_csv(csv_path, index=False)
    print(f"OK wrote {csv_path}")


def find_target_col(df: pd.DataFrame, key: str) -> str:
    mapping = {
        "qy": ["QY"],
        "lex": ["λex", "lex", "Lambda_ex"],
        "lem": ["λem", "lem", "Lambda_em"],
    }
    for c in mapping[key]:
        if c in df.columns:
            return c
    raise ValueError(f"No column found for target {key}.")


def main():
    ap = argparse.ArgumentParser(description="Create classic SHAP value beeswarm plot (XGBoost native SHAP).")
    ap.add_argument("--data", default="data/merged_final.csv")
    ap.add_argument("--mode", choices=["qy", "lex", "lem", "weighted"], default="weighted")
    ap.add_argument("--fp-radius", type=int, default=4)
    ap.add_argument("--fp-n-bits", type=int, default=2048)
    ap.add_argument("--w-qy", type=float, default=0.34)
    ap.add_argument("--w-lex", type=float, default=0.34)
    ap.add_argument("--w-lem", type=float, default=0.34)
    ap.add_argument("--engine", choices=["shap", "xgb"], default="shap")
    ap.add_argument("--jitter", action="store_true", help="Enable y-jitter in beeswarm points.")
    ap.add_argument("--point-size", type=float, default=42.0)
    ap.add_argument("--color-by", choices=["shap", "feature"], default="shap")
    ap.add_argument("--official-beeswarm", action="store_true", help="Use shap.plots.beeswarm official rendering.")
    ap.add_argument("--filled-points", action="store_true", help="Use filled points instead of hollow points.")
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--out-prefix", default="outputs/figures/shap_weighted_034_qy_lex_lem")
    args = ap.parse_args()

    RDLogger.DisableLog("rdApp.warning")
    cfg = FPConfig(radius=args.fp_radius, n_bits=args.fp_n_bits)
    df = pd.read_csv(args.data)
    X_all, feature_names = build_matrix(df, cfg)

    if args.mode in ("qy", "lex", "lem"):
        target_col = find_target_col(df, args.mode)
        y = safe_numeric(df[target_col])
        mask = np.isfinite(y.to_numpy(dtype=float))
        X = X_all[mask]
        shap_values = fit_and_shap(X, y.to_numpy(dtype=float)[mask], engine=args.engine)
        title = f"SHAP Value Beeswarm ({args.mode.upper()})"
    else:
        col_qy = find_target_col(df, "qy")
        col_lex = find_target_col(df, "lex")
        col_lem = find_target_col(df, "lem")
        y_qy = safe_numeric(df[col_qy]).to_numpy(dtype=float)
        y_lex = safe_numeric(df[col_lex]).to_numpy(dtype=float)
        y_lem = safe_numeric(df[col_lem]).to_numpy(dtype=float)
        mask = np.isfinite(y_qy) & np.isfinite(y_lex) & np.isfinite(y_lem)
        X = X_all[mask]
        shap_qy = fit_and_shap(X, y_qy[mask], engine=args.engine)
        shap_lex = fit_and_shap(X, y_lex[mask], engine=args.engine)
        shap_lem = fit_and_shap(X, y_lem[mask], engine=args.engine)
        shap_values = args.w_qy * shap_qy + args.w_lex * shap_lex + args.w_lem * shap_lem
        title = f"SHAP Value Beeswarm (Weighted: {args.w_qy}QY+{args.w_lex}LEX+{args.w_lem}LEM)"

    make_beeswarm(
        shap_values=shap_values,
        X=X,
        feature_names=feature_names,
        top_n=args.top_n,
        title=title,
        out_prefix=Path(args.out_prefix),
        no_jitter=not args.jitter,
        point_size=args.point_size,
        color_by=args.color_by,
        official_beeswarm=args.official_beeswarm,
        hollow_points=not args.filled_points,
    )


if __name__ == "__main__":
    main()
