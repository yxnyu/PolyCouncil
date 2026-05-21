from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RADIUS = 4
N_BITS = 4096
USE_CHIRALITY = False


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


def bit_info_for_smiles(smiles: str):
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None, {}
    info = {}
    _ = AllChem.GetMorganFingerprintAsBitVect(
        mol, radius=RADIUS, nBits=N_BITS, useChirality=USE_CHIRALITY, bitInfo=info
    )
    return mol, info


def extract_fragment(mol: Chem.Mol, bit_info) -> tuple[str | None, str | None]:
    try:
        atom_id, radius = bit_info
        if radius < 0:
            return None, None

        # Radius-0 Morgan bits are valid atom-center invariants and have no bond env.
        if radius == 0:
            atom_ids = [int(atom_id)]
            bond_ids = []
        else:
            bond_ids = list(Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom_id))
            if not bond_ids:
                return None, None
            atom_set = {int(atom_id)}
            for bidx in bond_ids:
                b = mol.GetBondWithIdx(int(bidx))
                atom_set.add(int(b.GetBeginAtomIdx()))
                atom_set.add(int(b.GetEndAtomIdx()))
            atom_ids = sorted(atom_set)

        try:
            smi = Chem.MolFragmentToSmiles(
                mol,
                atomsToUse=atom_ids,
                bondsToUse=bond_ids,
                isomericSmiles=False,
                canonical=True,
            )
            if smi == "":
                smi = None
        except Exception:
            smi = None
        try:
            sma = Chem.MolFragmentToSmarts(
                mol,
                atomsToUse=atom_ids,
                bondsToUse=bond_ids,
                isomericSmarts=False,
            )
            if sma == "":
                sma = None
        except Exception:
            sma = None

        # Fallback for edge cases where fragment conversion fails.
        if smi is None and sma is None and bond_ids:
            try:
                submol = Chem.PathToSubmol(mol, bond_ids)
                smi = Chem.MolToSmiles(submol)
                sma = Chem.MolToSmarts(submol)
            except Exception:
                return None, None
        return smi, sma
    except Exception:
        return None, None


def build_bit_maps(df: pd.DataFrame, col: str) -> tuple[dict[int, int], dict[int, dict], int]:
    """Return (bit_counts, bit_example, total_valid_smiles)."""
    bit_counts: dict[int, int] = {}
    bit_example: dict[int, dict] = {}
    total = 0
    for smi in df[col].astype(str).tolist():
        mol, info = bit_info_for_smiles(smi)
        if mol is None:
            continue
        total += 1
        for bit_id, atoms in info.items():
            bit_counts[bit_id] = bit_counts.get(bit_id, 0) + 1
            ex = bit_example.get(bit_id, {})
            has_frag = bool(ex.get("example_fragment_smiles")) or bool(ex.get("example_fragment_smarts"))
            # Keep trying until we get at least one decodable fragment for each bit.
            if bit_id not in bit_example or not has_frag:
                frag_smi, frag_sma = extract_fragment(mol, atoms[0])
                if frag_smi or frag_sma or bit_id not in bit_example:
                    bit_example[bit_id] = {
                        "example_fragment_smiles": frag_smi,
                        "example_fragment_smarts": frag_sma,
                        "example_smiles": smi,
                    }
    return bit_counts, bit_example, total


def parse_feature_name(feature: str):
    if "_FP_" not in feature:
        return None, None
    col, bit = feature.rsplit("_FP_", 1)
    try:
        return col, int(bit)
    except ValueError:
        return col, None


def classify_fragment(frag: str, source_col: str) -> tuple[str, str, str]:
    """Return (role, class_label, mechanism_hint).

    mechanism_hint is always empty — let downstream LLM infer mechanisms
    from structure + enrichment data instead of hardcoded guesses.
    """
    if not frag or frag == "None":
        role = "Init" if source_col == "Initiator" else "Main"
        return role, "Unknown", ""

    f = frag
    if "[P+]" in f or "P+" in f or "P[+]" in f:
        return "Init", "P-Ph3/Phosphonium", ""
    if "[N+]" in f or "N+" in f or "N[+]" in f:
        return "Init", "Ammonium/Amine", ""

    role = "Init" if source_col == "Initiator" else "Main"

    # Radius-0 atom-center fragments (single-atom SMILES) are still informative.
    m = mol_from_smiles(f)
    if m is not None and m.GetNumAtoms() == 1:
        a = m.GetAtomWithIdx(0)
        sym = a.GetSymbol()
        if a.GetIsAromatic():
            return role, "Aromatic(atom-center)", ""
        return role, f"Atom-center({sym})", ""

    if re.search(r"[cn]", f):
        return role, "Aromatic", ""
    if "C(=O)O" in f or "OC(=O)" in f:
        return role, "Ester/Carbonyl", ""
    if "O" in f:
        return role, "Ether/Alcohol", ""
    if "C=C" in f:
        return role, "Alkene/Unsat", ""

    return role, "Alkyl/Chain", ""


def bit_presence_matrix(df: pd.DataFrame, smiles_col: str, bits: list[int]) -> pd.DataFrame:
    """Return DataFrame (rows=df.index, cols=bits) with 0/1 presence."""
    bit_cols = [str(b) for b in bits]
    mat = []
    for smi in df[smiles_col].astype(str).tolist():
        mol = mol_from_smiles(smi)
        if mol is None:
            mat.append([0] * len(bits))
            continue
        bv = AllChem.GetMorganFingerprintAsBitVect(
            mol, radius=RADIUS, nBits=N_BITS, useChirality=USE_CHIRALITY
        )
        on_bits = set(bv.GetOnBits())
        mat.append([1 if b in on_bits else 0 for b in bits])
    return pd.DataFrame(mat, columns=bit_cols, index=df.index)


def compute_enrichment(
    df: pd.DataFrame,
    presence: pd.DataFrame,
    target_col: str,
    q_low: float,
    q_high: float,
) -> dict[int, dict]:
    """Compute high/low enrichment per bit."""
    y = pd.to_numeric(df[target_col], errors="coerce")
    mask_valid = y.notna()
    y = y[mask_valid]
    presence = presence.loc[mask_valid]

    low_thr = y.quantile(q_low)
    high_thr = y.quantile(q_high)

    low_mask = y <= low_thr
    high_mask = y >= high_thr

    n_low = int(low_mask.sum())
    n_high = int(high_mask.sum())

    result: dict[int, dict] = {}
    for bit_str in presence.columns:
        bit = int(bit_str)
        col = presence[bit_str]
        n_low_hit = int(col[low_mask].sum())
        n_high_hit = int(col[high_mask].sum())
        low_ratio = n_low_hit / n_low if n_low > 0 else 0.0
        high_ratio = n_high_hit / n_high if n_high > 0 else 0.0
        if low_ratio > 0:
            enrich = high_ratio / low_ratio
            enrich_log2 = float(np.log2(enrich)) if enrich > 0 else 0.0
        else:
            enrich = float("inf") if high_ratio > 0 else 0.0
            enrich_log2 = float("inf") if high_ratio > 0 else 0.0
        result[bit] = {
            "high_ratio": high_ratio,
            "low_ratio": low_ratio,
            "enrichment_ratio": enrich,
            "enrichment_log2": enrich_log2,
            "n_high": n_high_hit,
            "n_low": n_low_hit,
            "n_high_total": n_high,
            "n_low_total": n_low,
        }
    return result


def cluster_bits(presence: pd.DataFrame, bits: list[int], jaccard_threshold: float = 0.3) -> dict[int, int]:
    """Return bit -> cluster_id using Jaccard threshold graph components."""
    if not bits:
        return {}
    # Compute counts and co-occurrence
    X = presence[[str(b) for b in bits]].to_numpy(dtype=int)
    counts = X.sum(axis=0)
    co = X.T @ X

    # Union-Find
    parent = list(range(len(bits)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(len(bits)):
        for j in range(i + 1, len(bits)):
            denom = counts[i] + counts[j] - co[i, j]
            if denom == 0:
                continue
            jacc = co[i, j] / denom
            if jacc >= jaccard_threshold:
                union(i, j)

    # Assign compact cluster ids
    cluster_map = {}
    next_id = 1
    bit_to_cluster = {}
    for idx, bit in enumerate(bits):
        root = find(idx)
        if root not in cluster_map:
            cluster_map[root] = next_id
            next_id += 1
        bit_to_cluster[bit] = cluster_map[root]
    return bit_to_cluster


def main() -> int:
    ap = argparse.ArgumentParser(description="Map XGBoost feature importance bits to substructures.")
    ap.add_argument("--data", default="data/merged_final.csv", help="Data CSV containing SMILES.")
    ap.add_argument("--fp-radius", type=int, default=4, help="Morgan fingerprint radius used in training.")
    ap.add_argument("--fp-n-bits", type=int, default=4096, help="Morgan fingerprint bit size used in training.")
    ap.add_argument(
        "--importance",
        nargs="+",
        default=[
            "data/importance/xgb_qy_feature_importance.csv",
            "data/importance/xgb_lex_feature_importance.csv",
            "data/importance/xgb_lem_feature_importance.csv",
        ],
        help="One or more xgb_*_feature_importance.csv files.",
    )
    ap.add_argument("--top-k", type=int, default=30, help="Top K features to map.")
    ap.add_argument("--out-dir", default="data/importance", help="Output directory.")
    ap.add_argument("--target-col", default="QY", help="Target column for enrichment (default QY).")
    ap.add_argument("--q-low", type=float, default=0.25, help="Low quantile for enrichment.")
    ap.add_argument("--q-high", type=float, default=0.75, help="High quantile for enrichment.")
    ap.add_argument("--jaccard", type=float, default=0.3, help="Jaccard threshold for co-occurrence clustering.")
    args = ap.parse_args()
    if args.fp_radius < 0:
        raise ValueError("--fp-radius must be >= 0.")
    if args.fp_n_bits <= 0:
        raise ValueError("--fp-n-bits must be > 0.")

    global RADIUS, N_BITS
    RADIUS = int(args.fp_radius)
    N_BITS = int(args.fp_n_bits)

    RDLogger.DisableLog("rdApp.warning")

    df = pd.read_csv(args.data)
    smiles_cols = [
        "Initiator",
        "Anhydride",
        "Epoxy",
        "Initiator +anhydride+epoxy+[*]",
    ]
    # Build bit maps per column
    bit_maps = {}
    for col in smiles_cols:
        if col not in df.columns:
            continue
        bit_counts, bit_example, total = build_bit_maps(df, col)
        bit_maps[col] = {
            "counts": bit_counts,
            "example": bit_example,
            "total": total,
        }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    for imp_path in args.importance:
        imp_full = pd.read_csv(imp_path)
        imp_full = imp_full.sort_values("gain", ascending=False).reset_index(drop=True)
        imp_df = imp_full.head(args.top_k).copy()
        imp_df["forced_inclusion"] = False

        # Force include Initiator Percentage (%) if present but outside top-k
        mask_init = imp_full["feature"] == "Initiator Percentage (%)"
        if mask_init.any() and not (imp_df["feature"] == "Initiator Percentage (%)").any():
            init_row = imp_full[mask_init].head(1).copy()
            init_row["forced_inclusion"] = True
            imp_df = pd.concat([imp_df, init_row], ignore_index=True)

        # Enrichment + clustering are computed only if target column exists
        enrichment = {}
        cluster_map = {}
        if args.target_col in df.columns:
            # collect bits for this importance file from the combined structure column
            bits_for_cluster = []
            for feat in imp_df["feature"].tolist():
                col, bit = parse_feature_name(feat)
                if col == "Initiator +anhydride+epoxy+[*]" and bit is not None:
                    bits_for_cluster.append(bit)
            bits_for_cluster = sorted(set(bits_for_cluster))
            if bits_for_cluster:
                presence = bit_presence_matrix(df, "Initiator +anhydride+epoxy+[*]", bits_for_cluster)
                enrichment = compute_enrichment(df, presence, args.target_col, args.q_low, args.q_high)
                cluster_map = cluster_bits(presence, bits_for_cluster, jaccard_threshold=args.jaccard)

        rows = []
        for _, r in imp_df.iterrows():
            feat = r["feature"]
            gain = float(r["gain"])
            weight = int(r.get("weight", 0))
            group = r.get("group", "")
            forced = bool(r.get("forced_inclusion", False))
            source_col, bit = parse_feature_name(feat)

            if source_col is None or bit is None:
                rows.append(
                    {
                        "feature": feat,
                        "gain": gain,
                        "weight": weight,
                        "group": group,
                        "forced_inclusion": forced,
                        "source_column": "",
                        "bit": "",
                        "role": "",
                        "substructure_class": "",
                        "mechanism_hint": "",
                        "example_fragment_smiles": "",
                        "example_fragment_smarts": "",
                        "example_smiles": "",
                        "presence_count": "",
                        "presence_ratio": "",
                    }
                )
                continue

            bm = bit_maps.get(source_col, {})
            count = bm.get("counts", {}).get(bit, 0)
            total = bm.get("total", 0) or 0
            ratio = (count / total) if total > 0 else 0.0
            ex = bm.get("example", {}).get(bit, {})
            frag_smiles = ex.get("example_fragment_smiles", "")
            frag_smarts = ex.get("example_fragment_smarts", "")
            frag_for_class = frag_smiles or frag_smarts
            role, cls, mech = classify_fragment(str(frag_for_class), source_col)

            enrich_info = enrichment.get(bit, {})
            cluster_id = cluster_map.get(bit, "")

            rows.append(
                {
                    "feature": feat,
                    "gain": gain,
                    "weight": weight,
                    "group": group,
                    "forced_inclusion": forced,
                    "source_column": source_col,
                    "bit": bit,
                    "role": role,
                    "substructure_class": cls,
                    "mechanism_hint": mech,
                    "example_fragment_smiles": frag_smiles,
                    "example_fragment_smarts": frag_smarts,
                    "example_smiles": ex.get("example_smiles", ""),
                    "presence_count": count,
                    "presence_ratio": ratio,
                    "high_qy_ratio": enrich_info.get("high_ratio", ""),
                    "low_qy_ratio": enrich_info.get("low_ratio", ""),
                    "high_target_ratio": enrich_info.get("high_ratio", ""),
                    "low_target_ratio": enrich_info.get("low_ratio", ""),
                    "target_col": args.target_col,
                    "enrichment_ratio": enrich_info.get("enrichment_ratio", ""),
                    "enrichment_log2": enrich_info.get("enrichment_log2", ""),
                    "n_high": enrich_info.get("n_high", ""),
                    "n_low": enrich_info.get("n_low", ""),
                    "n_high_total": enrich_info.get("n_high_total", ""),
                    "n_low_total": enrich_info.get("n_low_total", ""),
                    "cooccur_cluster": cluster_id,
                }
            )

        out_csv = out_dir / (Path(imp_path).stem + "_mapped.csv")
        pd.DataFrame(rows).to_csv(out_csv, index=False)

        # Also write a short text summary
        out_txt = out_dir / (Path(imp_path).stem + "_mapped.txt")
        lines = []
        lines.append(f"Mapped feature importance: {imp_path}")
        lines.append(f"Data: {args.data}")
        lines.append(f"Enrichment target: {args.target_col} (q_low={args.q_low}, q_high={args.q_high})")
        lines.append(f"Co-occurrence clustering: Jaccard >= {args.jaccard}")
        lines.append("")
        for row in rows:
            if row["bit"] == "":
                lines.append(
                    f"- {row['feature']} | gain={row['gain']:.4f} | group={row['group']}"
                )
            else:
                lines.append(
                    f"- {row['feature']} | gain={row['gain']:.4f} | "
                    f"role={row['role']} | class={row['substructure_class']} | "
                    f"source={row['source_column']} | bit={row['bit']} | "
                    f"freq={row['presence_count']}/{int(bit_maps[row['source_column']]['total'])} "
                    f"({row['presence_ratio']:.3f}) | "
                    f"smarts={row['example_fragment_smarts'] or ''} | "
                    f"smiles={row['example_fragment_smiles']} | "
                    f"high_{args.target_col}={row['high_qy_ratio']:.3f} low_{args.target_col}={row['low_qy_ratio']:.3f} "
                    f"enrich={row['enrichment_ratio']} cluster={row['cooccur_cluster']}"
                )
        out_txt.write_text("\n".join(lines), encoding="utf-8")

        print(f"OK: wrote {out_csv} and {out_txt}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
