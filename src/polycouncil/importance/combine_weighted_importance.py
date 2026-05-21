#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _to_num(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default)


def _clip_enrich(series: pd.Series, lim: float = 4.0) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    s = s.replace(np.inf, lim).replace(-np.inf, -lim).fillna(0.0)
    return s.clip(-lim, lim)


def _choose_meta(base: pd.DataFrame, col: str) -> pd.Series:
    candidates = [f"{col}_qy", f"{col}_lex", f"{col}_lem"]
    out = pd.Series([""] * len(base), index=base.index, dtype=object)
    for c in candidates:
        if c in base.columns:
            v = base[c].astype(str).replace("nan", "")
            mask = out.eq("") & v.ne("")
            out.loc[mask] = v.loc[mask]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Combine qy/lex/lem mapped importances into one weighted map.")
    ap.add_argument("--input-dir", default="outputs/experiments/fp2048_hybrid50")
    ap.add_argument("--w-qy", type=float, default=0.34)
    ap.add_argument("--w-lex", type=float, default=0.34)
    ap.add_argument("--w-lem", type=float, default=0.34)
    ap.add_argument("--enrich-clip-lim", type=float, default=4.0)
    ap.add_argument("--out-csv", default="outputs/experiments/fp2048_hybrid50/xgb_weighted_034_qy_lex_lem_mapped.csv")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    qy = pd.read_csv(input_dir / "xgb_qy_feature_importance_mapped.csv")
    lex = pd.read_csv(input_dir / "xgb_lex_feature_importance_mapped.csv")
    lem = pd.read_csv(input_dir / "xgb_lem_feature_importance_mapped.csv")

    cols_meta = [
        "feature",
        "bit",
        "group",
        "source_column",
        "role",
        "substructure_class",
        "mechanism_hint",
        "example_fragment_smiles",
        "example_fragment_smarts",
        "example_smiles",
        "presence_count",
        "presence_ratio",
        "cooccur_cluster",
    ]
    keep_qy = [c for c in cols_meta if c in qy.columns] + ["gain", "enrichment_log2", "weight"]
    keep_lex = [c for c in cols_meta if c in lex.columns] + ["gain", "enrichment_log2", "weight"]
    keep_lem = [c for c in cols_meta if c in lem.columns] + ["gain", "enrichment_log2", "weight"]

    qy2 = qy[keep_qy].rename(columns={"gain": "gain_qy", "enrichment_log2": "enrich_qy", "weight": "weight_qy"})
    lex2 = lex[keep_lex].rename(columns={"gain": "gain_lex", "enrichment_log2": "enrich_lex", "weight": "weight_lex"})
    lem2 = lem[keep_lem].rename(columns={"gain": "gain_lem", "enrichment_log2": "enrich_lem", "weight": "weight_lem"})

    merged = qy2.merge(lex2, on="feature", how="outer", suffixes=("_qy", "_lex"))
    merged = merged.merge(lem2, on="feature", how="outer", suffixes=("", "_lem"))

    merged["gain_qy"] = _to_num(merged.get("gain_qy", pd.Series(dtype=float)))
    merged["gain_lex"] = _to_num(merged.get("gain_lex", pd.Series(dtype=float)))
    merged["gain_lem"] = _to_num(merged.get("gain_lem", pd.Series(dtype=float)))
    merged["enrich_qy"] = _clip_enrich(merged.get("enrich_qy", pd.Series(dtype=float)), args.enrich_clip_lim)
    merged["enrich_lex"] = _clip_enrich(merged.get("enrich_lex", pd.Series(dtype=float)), args.enrich_clip_lim)
    merged["enrich_lem"] = _clip_enrich(merged.get("enrich_lem", pd.Series(dtype=float)), args.enrich_clip_lim)
    merged["weight_qy"] = _to_num(merged.get("weight_qy", pd.Series(dtype=float))).astype(int)
    merged["weight_lex"] = _to_num(merged.get("weight_lex", pd.Series(dtype=float))).astype(int)
    merged["weight_lem"] = _to_num(merged.get("weight_lem", pd.Series(dtype=float))).astype(int)

    wq, wx, wm = float(args.w_qy), float(args.w_lex), float(args.w_lem)
    merged["gain"] = wq * merged["gain_qy"] + wx * merged["gain_lex"] + wm * merged["gain_lem"]
    merged["enrichment_log2"] = (
        wq * merged["enrich_qy"] + wx * merged["enrich_lex"] + wm * merged["enrich_lem"]
    )
    merged["weight"] = (merged[["weight_qy", "weight_lex", "weight_lem"]].max(axis=1)).astype(int)

    for c in cols_meta:
        if c == "feature":
            continue
        if c in ("bit", "presence_count", "cooccur_cluster"):
            merged[c] = pd.to_numeric(_choose_meta(merged, c), errors="coerce")
        else:
            merged[c] = _choose_meta(merged, c)

    merged["target_col"] = "weighted_0.34_qy_0.34_lex_0.34_lem"
    merged["weights_spec"] = f"qy={wq},lex={wx},lem={wm}"
    merged["gain_sum_weights"] = wq + wx + wm

    out_cols = [
        "feature",
        "gain",
        "weight",
        "group",
        "source_column",
        "bit",
        "role",
        "substructure_class",
        "mechanism_hint",
        "example_fragment_smiles",
        "example_fragment_smarts",
        "example_smiles",
        "presence_count",
        "presence_ratio",
        "enrichment_log2",
        "cooccur_cluster",
        "gain_qy",
        "gain_lex",
        "gain_lem",
        "enrich_qy",
        "enrich_lex",
        "enrich_lem",
        "weights_spec",
        "gain_sum_weights",
        "target_col",
    ]
    out_cols = [c for c in out_cols if c in merged.columns]
    out = merged[out_cols].sort_values("gain", ascending=False).reset_index(drop=True)

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    n_nonzero = int((out["gain"] > 0).sum())
    print(f"OK wrote {out_path}")
    print(f"rows={len(out)} nonzero_gain={n_nonzero} zero_gain={len(out)-n_nonzero}")
    print(f"weights: qy={wq} lex={wx} lem={wm} sum={wq+wx+wm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
