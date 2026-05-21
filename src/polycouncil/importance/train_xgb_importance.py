import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from xgboost import XGBRegressor

# Avoid potential leakage from dataset-origin labels (e.g., training vs rounds).
INCLUDE_TYPE_ONE_HOT = False


@dataclass
class FingerprintConfig:
    radius: int = 4
    n_bits: int = 4096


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


def morgan_fp(mol: Chem.Mol | None, cfg: FingerprintConfig) -> np.ndarray:
    if mol is None:
        return np.zeros(cfg.n_bits, dtype=np.uint8)
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, cfg.radius, nBits=cfg.n_bits)
    arr = np.zeros((cfg.n_bits,), dtype=np.uint8)
    # RDKit ExplicitBitVect -> numpy
    from rdkit.DataStructs import ConvertToNumpyArray

    ConvertToNumpyArray(bv, arr)
    return arr


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def train_test_split_idx(n: int, test_size: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_test = int(round(n * test_size))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return train_idx, test_idx


def normalize_importance(values: np.ndarray) -> np.ndarray:
    total = float(np.sum(values))
    if total <= 0:
        return np.zeros_like(values, dtype=float)
    return values / total


def extract_substructure_example(smiles_list: list[str], bit_index: int, cfg: FingerprintConfig) -> str | None:
    """Try to convert a Morgan fingerprint bit into a human-readable fragment SMILES.

    We pick the first molecule that has this bit, then reconstruct one environment for the bit.
    """
    for smi in smiles_list:
        mol = mol_from_smiles(smi)
        if mol is None:
            continue
        bit_info: dict[int, list[tuple[int, int]]] = {}
        _ = AllChem.GetMorganFingerprintAsBitVect(mol, cfg.radius, nBits=cfg.n_bits, bitInfo=bit_info)
        if bit_index not in bit_info:
            continue
        # Take the first (atom_id, radius) environment
        atom_id, radius = bit_info[bit_index][0]
        env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom_id)
        if not env:
            continue
        amap: dict[int, int] = {}
        submol = Chem.PathToSubmol(mol, env, atomMap=amap)
        try:
            frag = Chem.MolToSmiles(submol)
        except Exception:
            frag = None
        if frag:
            return frag
    return None


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train XGBoost and export feature importance.")
    ap.add_argument("--data", default="data/merged_final.csv")
    ap.add_argument(
        "--fp-radius",
        type=int,
        default=4,
        help="Morgan fingerprint radius.",
    )
    ap.add_argument(
        "--fp-n-bits",
        type=int,
        default=4096,
        help="Morgan fingerprint bit size.",
    )
    ap.add_argument(
        "--importance-method",
        choices=["gain", "hybrid"],
        default="gain",
        help="gain: tree gain only; hybrid: weighted sum of normalized gain and normalized SHAP.",
    )
    ap.add_argument(
        "--hybrid-shap-weight",
        type=float,
        default=0.5,
        help="Weight for SHAP in hybrid mode. Tree-gain weight is (1 - hybrid_shap_weight).",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    if not 0.0 <= args.hybrid_shap_weight <= 1.0:
        raise ValueError("--hybrid-shap-weight must be in [0, 1].")
    if args.fp_radius < 0:
        raise ValueError("--fp-radius must be >= 0.")
    if args.fp_n_bits <= 0:
        raise ValueError("--fp-n-bits must be > 0.")

    # Reduce RDKit warning spam (e.g., MorganGenerator deprecation notices)
    RDLogger.DisableLog("rdApp.warning")

    df = pd.read_csv(args.data)

    target_candidates = ["QY", "λex", "λem", "lex", "lem", "Lambda_ex", "Lambda_em"]
    targets = [t for t in target_candidates if t in df.columns]
    if not targets:
        raise ValueError(
            "No target columns found. Expected one of: "
            + ", ".join(target_candidates)
            + f". Got columns: {df.columns.tolist()}"
        )

    # Base numeric features
    # User request: keep only Initiator Percentage (%) as numeric input
    numeric_cols = []
    for c in ["Initiator Percentage (%)"]:
        if c in df.columns:
            df[c] = safe_numeric(df[c])
            numeric_cols.append(c)

    # Categorical features (one-hot)
    # NOTE: By default we exclude 'Type' because it often encodes dataset origin
    # and can inflate importance without being chemically meaningful.
    cat_cols = []
    if INCLUDE_TYPE_ONE_HOT:
        for c in ["Type"]:
            if c in df.columns:
                cat_cols.append(c)

    df_cat = pd.get_dummies(df[cat_cols], prefix=cat_cols, dummy_na=True) if cat_cols else pd.DataFrame(index=df.index)

    # Fingerprints (computed once; subset per target to keep alignment)
    fp_cfg = FingerprintConfig(radius=args.fp_radius, n_bits=args.fp_n_bits)
    # User request: ONLY use the combined structure column as chemical input
    smiles_cols = [
        "Initiator +anhydride+epoxy+[*]",
    ]
    fps_all = {}
    for col in smiles_cols:
        if col not in df.columns:
            continue
        smiles = df[col].astype(str).tolist()
        mat = np.vstack([morgan_fp(mol_from_smiles(s), fp_cfg) for s in smiles])
        fps_all[col] = mat

    def feature_index(name: str) -> int:
        # xgboost uses f0,f1,... for feature indices
        return int(name[1:])

    def slug_for_target(t: str) -> str:
        mapping = {
            "QY": "qy",
            "λex": "lex",
            "λem": "lem",
            "lex": "lex",
            "lem": "lem",
            "Lambda_ex": "lex",
            "Lambda_em": "lem",
        }
        return mapping.get(t, t.lower().replace(" ", "_"))

    def group_of(feat: str, df_cat_cols: list[str]) -> str:
        if feat in numeric_cols:
            return "Numeric"
        if any(feat.startswith(f"{c}_") for c in df_cat_cols):
            return "Type(one-hot)"
        for col in smiles_cols:
            if feat.startswith(f"{col}_FP_"):
                return f"{col} fingerprint"
        return "Other"

    # Train one model per target
    for target_col in targets:
        dft = df.copy()
        dft[target_col] = safe_numeric(dft[target_col])
        dft = dft[np.isfinite(dft[target_col])].copy()

        # Align features to filtered rows
        parts = []
        feature_names: list[str] = []

        if numeric_cols:
            parts.append(dft[numeric_cols].to_numpy(dtype=float))
            feature_names.extend(numeric_cols)

        if not df_cat.empty:
            parts.append(df_cat.loc[dft.index].to_numpy(dtype=float))
            feature_names.extend(df_cat.columns.tolist())

        for col, mat in fps_all.items():
            parts.append(mat[dft.index, :].astype(float))
            feature_names.extend([f"{col}_FP_{i}" for i in range(mat.shape[1])])

        X = np.hstack(parts) if parts else np.empty((len(dft), 0))
        y = dft[target_col].to_numpy(dtype=float)

        train_idx, test_idx = train_test_split_idx(len(dft), test_size=0.2, seed=0)
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        model = XGBRegressor(random_state=0)
        model.fit(X_train, y_train)

        pred_train = model.predict(X_train)
        pred_test = model.predict(X_test)

        metrics = {
            "n_total": int(len(dft)),
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "rmse_train": rmse(y_train, pred_train),
            "rmse_test": rmse(y_test, pred_test),
            "r2_train": r2(y_train, pred_train),
            "r2_test": r2(y_test, pred_test),
        }

        booster = model.get_booster()
        score_gain = booster.get_score(importance_type="gain")
        score_weight = booster.get_score(importance_type="weight")

        n_features = len(feature_names)
        gain_raw = np.zeros(n_features, dtype=float)
        weight_raw = np.zeros(n_features, dtype=int)
        for f_name, gain in score_gain.items():
            idx = feature_index(f_name)
            if 0 <= idx < n_features:
                gain_raw[idx] = float(gain)
                weight_raw[idx] = int(score_weight.get(f_name, 0))

        gain_norm = normalize_importance(gain_raw)
        shap_abs_mean = np.zeros(n_features, dtype=float)
        shap_norm = np.zeros(n_features, dtype=float)

        if args.importance_method == "hybrid":
            dmat = xgb.DMatrix(X, label=y)
            shap_values = booster.predict(dmat, pred_contribs=True)
            if shap_values.ndim != 2 or shap_values.shape[1] < n_features + 1:
                raise RuntimeError("Unexpected SHAP contribution shape from booster.predict(pred_contribs=True).")
            # Last column is bias term and should be excluded.
            shap_abs_mean = np.abs(shap_values[:, :-1]).mean(axis=0)
            shap_norm = normalize_importance(shap_abs_mean)

        if args.importance_method == "hybrid":
            tree_weight = 1.0 - args.hybrid_shap_weight
            shap_weight = args.hybrid_shap_weight
            final_score = tree_weight * gain_norm + shap_weight * shap_norm
        else:
            tree_weight = 1.0
            shap_weight = 0.0
            # Keep legacy semantics in gain mode.
            final_score = gain_raw

        rows = []
        for idx, feat in enumerate(feature_names):
            rows.append(
                {
                    "feature": feat,
                    "f_index": idx,
                    "gain": float(final_score[idx]),
                    "weight": int(weight_raw[idx]),
                    "gain_raw": float(gain_raw[idx]),
                    "gain_norm": float(gain_norm[idx]),
                    "shap_abs_mean": float(shap_abs_mean[idx]),
                    "shap_norm": float(shap_norm[idx]),
                }
            )

        imp = pd.DataFrame(rows).sort_values("gain", ascending=False).reset_index(drop=True)
        imp["group"] = imp["feature"].apply(lambda f: group_of(f, df_cat.columns.tolist()))
        group_gain = imp.groupby("group")["gain"].sum().sort_values(ascending=False)

        slug = slug_for_target(target_col)
        imp_path = f"xgb_{slug}_feature_importance.csv"
        rep_path = f"xgb_{slug}_importance_report.txt"
        imp.to_csv(imp_path, index=False)

        # Substructure hints for top fingerprint bits
        substructure_hints = {}
        for col in [c for c in smiles_cols if c in fps_all and c in dft.columns]:
            top_bits = (
                imp[imp["feature"].str.startswith(f"{col}_FP_")].head(5)["feature"].tolist()
            )
            smiles_list = dft[col].astype(str).tolist()
            hints = []
            for feat in top_bits:
                bit = int(feat.split("_")[-1])
                frag = extract_substructure_example(smiles_list, bit, fp_cfg)
                hints.append({"feature": feat, "bit": bit, "example_fragment_smiles": frag})
            substructure_hints[col] = hints

        report_lines = []
        if args.importance_method == "hybrid":
            mode_desc = (
                f"hybrid importance (tree_gain={tree_weight:.3f}, shap={shap_weight:.3f})"
            )
        else:
            mode_desc = "gain-only importance"
        report_lines.append(
            f"XGBoost ({mode_desc}) for {target_col} on {args.data} "
            f"[fp_radius={fp_cfg.radius}, fp_n_bits={fp_cfg.n_bits}]\n\n"
        )
        report_lines.append(f"Rows: {metrics['n_total']} (train={metrics['n_train']} test={metrics['n_test']})\n")
        report_lines.append(
            "Metrics:\n"
            f"  RMSE(train)={metrics['rmse_train']:.3f}  R2(train)={metrics['r2_train']:.3f}\n"
            f"  RMSE(test) ={metrics['rmse_test']:.3f}  R2(test) ={metrics['r2_test']:.3f}\n"
        )

        if args.importance_method == "hybrid":
            report_lines.append("\nGroup importance by total score (higher = more important):\n")
        else:
            report_lines.append("\nGroup importance by total gain (higher = more important):\n")
        for g, v in group_gain.items():
            report_lines.append(f"  {g}: {v:.6f}\n")

        if args.importance_method == "hybrid":
            report_lines.append("\nTop 20 features by score:\n")
        else:
            report_lines.append("\nTop 20 features by gain:\n")
        if args.importance_method == "hybrid":
            cols = ["feature", "gain", "gain_norm", "shap_norm", "weight", "group"]
        else:
            cols = ["feature", "gain", "weight", "group"]
        report_lines.append(imp.head(20)[cols].to_string(index=False))
        report_lines.append("\n")

        report_lines.append("\nSubstructure hints (example fragment SMILES for top fingerprint bits):\n")
        report_lines.append(json.dumps(substructure_hints, indent=2, ensure_ascii=False))
        report_lines.append("\n")

        with open(rep_path, "w", encoding="utf-8") as f:
            f.writelines(report_lines)

        print(f"Wrote {rep_path} and {imp_path}")
        print("Top groups:\n" + group_gain.to_string())
        print("\nTop features:\n" + imp.head(10)[["feature", "gain", "group"]].to_string(index=False))


if __name__ == "__main__":
    main()
