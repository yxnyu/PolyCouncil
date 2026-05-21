from __future__ import annotations

import argparse
import re
from pathlib import Path

# Simple heuristics for fragment classification. If you want more precise labels,
# consider mapping Morgan bits back to SMARTS with RDKit environments.
import pandas as pd


def classify_fragment(frag: str, source_col: str) -> tuple[str, str, str]:
    """Return (prefix, label, mechanism_hint).

    mechanism_hint is always empty — let downstream LLM infer mechanisms
    from structure + enrichment data instead of hardcoded guesses.
    """
    if not frag or frag == "None":
        prefix = "Init" if source_col == "Initiator" else "Main"
        return (prefix, "Unknown", "")

    f = frag

    # Initiator-like (charged)
    if "[P+]" in f or "P+" in f or "P[+]" in f:
        return ("Init", "P-Ph3/Phosphonium", "")
    if "[N+]" in f or "N+" in f or "N[+]" in f:
        return ("Init", "Ammonium/Amine", "")

    # If source column is Initiator, keep Init prefix even if fragment looks neutral
    prefix = "Init" if source_col == "Initiator" else "Main"

    # Aromatic
    if re.search(r"[cn]", f):
        return (prefix, "Aromatic", "")

    # Carbonyl / ester
    if "C(=O)O" in f or "OC(=O)" in f:
        return (prefix, "Ester/Carbonyl", "")

    # Ether / alcohol
    if "O" in f:
        return (prefix, "Ether/Alcohol", "")

    # Alkenes / conjugation
    if "C=C" in f:
        return (prefix, "Alkene/Unsat", "")

    # Aliphatic default
    return (prefix, "Alkyl/Chain", "")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate mechanism-analysis prompt from feature importance.")
    ap.add_argument("--importance", default="data/importance/xgb_qy_feature_importance_mapped.csv")
    ap.add_argument("--target", default="QY")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--out-md", default="prompts/importance_mechanism_prompt.md")
    ap.add_argument(
        "--force-initiator-pct",
        action="store_true",
        default=True,
        help="Force-include Initiator Percentage (%) even if not in top-k.",
    )
    args = ap.parse_args()
    target_label = str(args.target).strip() or "QY"
    high_target = f"High {target_label}"
    low_target = f"Low {target_label}"

    df_all = pd.read_csv(args.importance)
    df_all = df_all.sort_values("gain", ascending=False).reset_index(drop=True)

    rank_map = {feat: i + 1 for i, feat in enumerate(df_all["feature"].tolist())}
    raw_rank_map = {}
    imp_path = Path(args.importance)
    if imp_path.name.endswith("_mapped.csv"):
        raw_path = imp_path.with_name(imp_path.name.replace("_mapped.csv", ".csv"))
        if raw_path.exists():
            raw_df = pd.read_csv(raw_path).sort_values("gain", ascending=False).reset_index(drop=True)
            raw_rank_map = {feat: i + 1 for i, feat in enumerate(raw_df["feature"].tolist())}

    df = df_all.head(args.top_k).copy()
    df["forced_inclusion"] = False

    forced_rank_note = ""
    if args.force_initiator_pct:
        mask_init = df_all["feature"] == "Initiator Percentage (%)"
        if mask_init.any() and not (df["feature"] == "Initiator Percentage (%)").any():
            init_row = df_all[mask_init].head(1).copy()
            init_row["forced_inclusion"] = True
            df = pd.concat([df, init_row], ignore_index=True)
            rank_val = raw_rank_map.get("Initiator Percentage (%)") or rank_map.get("Initiator Percentage (%)", "?")
            forced_rank_note = f"Initiator Percentage (%) original gain rank: {rank_val}."
    gain_sum = df["gain"].sum()
    df["gain_norm"] = df["gain"] / gain_sum if gain_sum else df["gain"]

    def fmt_num(val, digits: int = 3) -> str:
        try:
            if pd.isna(val):
                return ""
            return f"{float(val):.{digits}f}"
        except Exception:
            return ""

    rows = []
    for _i, r in df.iterrows():
        feature = r.get("feature", "")
        gain_norm = r.get("gain_norm", 0.0)
        frag_smiles = r.get("example_fragment_smiles", "")
        frag_smarts = r.get("example_fragment_smarts", "")
        source_col = r.get("source_column", "") or ""
        forced = bool(r.get("forced_inclusion", False))

        if feature == "Initiator Percentage (%)":
            label = "Init% (Numeric*)"
            mech = ""
            rows.append((label, gain_norm, mech))
            continue

        # parse bit
        bit = ""
        if "_FP_" in feature:
            bit = feature.split("_FP_")[-1]

        frag_for_class = frag_smiles if frag_smiles and frag_smiles != "None" else frag_smarts
        prefix, cls, mech = classify_fragment(str(frag_for_class), source_col)
        label = f"{prefix}-{bit} ({cls})" if bit else f"{prefix} ({cls})"
        rows.append((label, gain_norm, mech))

    # Build LaTeX snippet
    latex_lines = []
    latex_lines.append("\\begin{tabular}{r l l}")
    latex_lines.append("\\toprule")
    latex_lines.append("Rank & Feature (substructure) & Importance \\\\")
    latex_lines.append("\\midrule")
    for idx, (label, score, _mech) in enumerate(rows, start=1):
        latex_lines.append(f"{idx} & {label} & {score:.4f} \\\\")
    latex_lines.append("\\bottomrule")
    latex_lines.append("\\end{tabular}")

    # Build enrichment/co-occurrence table (markdown)
    evidence_rows = []
    for _idx, r in df.iterrows():
        feature = r.get("feature", "")
        gain_norm = r.get("gain_norm", 0.0)
        frag_smiles = r.get("example_fragment_smiles", "")
        frag_smarts = r.get("example_fragment_smarts", "")
        source_col = r.get("source_column", "") or ""
        forced = bool(r.get("forced_inclusion", False))
        bit = ""
        if "_FP_" in feature:
            bit = feature.split("_FP_")[-1]

        if feature == "Initiator Percentage (%)":
            label = "Init% (Numeric*)"
        else:
            frag_for_class = frag_smiles if frag_smiles and frag_smiles != "None" else frag_smarts
            prefix, cls, _ = classify_fragment(str(frag_for_class), source_col)
            label = f"{prefix}-{bit} ({cls})" if bit else f"{prefix} ({cls})"

        smarts = ""
        if isinstance(frag_smarts, str) and frag_smarts and frag_smarts != "nan":
            smarts = frag_smarts
        elif isinstance(frag_smiles, str) and frag_smiles and frag_smiles != "nan":
            smarts = frag_smiles

        evidence_rows.append(
            {
                "label": label,
                "gain_norm": gain_norm,
                "smarts": smarts,
                "presence_ratio": r.get("presence_ratio", ""),
                "high_qy_ratio": r.get("high_target_ratio", r.get("high_qy_ratio", "")),
                "low_qy_ratio": r.get("low_target_ratio", r.get("low_qy_ratio", "")),
                "enrichment_log2": r.get("enrichment_log2", ""),
                "cooccur_cluster": r.get("cooccur_cluster", ""),
                "forced": forced,
            }
        )

    cluster_map = {}
    for er in evidence_rows:
        cid = er.get("cooccur_cluster")
        if cid == "" or pd.isna(cid):
            continue
        try:
            cid_int = int(cid)
        except Exception:
            continue
        cluster_map.setdefault(cid_int, []).append(er["label"])

    md_lines = []
    md_lines.append("# Mechanism Prompt (from Feature Importance)")
    md_lines.append("")
    md_lines.append("**NOTE:** This table is auto-generated from the CSV below. It is **not** a hand-written example.")
    md_lines.append("")
    md_lines.append(f"Target: **{args.target}**")
    md_lines.append(f"Source: `{args.importance}`")
    md_lines.append("")
    md_lines.append("**Context:** Polymer photoluminescence prediction for photoconversion films.")
    md_lines.append(
        "Assume alternating epoxy/anhydride polyester backbones; mechanisms must be consistent with this system."
    )
    md_lines.append("")
    md_lines.append("## LaTeX Table (Top Features)")
    md_lines.append("```latex")
    md_lines.extend(latex_lines)
    md_lines.append("```")
    md_lines.append("")
    md_lines.append("## Feature Evidence (SMARTS + Enrichment + Co-occurrence)")
    md_lines.append(
        f"| Rank | Feature | Gain(norm) | Example SMARTS | Presence | {high_target} | {low_target} | Enrich log2 | Cluster |"
    )
    md_lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for i, er in enumerate(evidence_rows, start=1):
        cells = [
            str(i),
            str(er["label"]),
            fmt_num(er["gain_norm"], 4),
            str(er["smarts"] or ""),
            fmt_num(er["presence_ratio"], 3),
            fmt_num(er["high_qy_ratio"], 3),
            fmt_num(er["low_qy_ratio"], 3),
            fmt_num(er["enrichment_log2"], 3),
            str(er["cooccur_cluster"] or ""),
        ]
        md_lines.append("| " + " | ".join(cells) + " |")
    md_lines.append("")
    md_lines.append("Notes:")
    md_lines.append("- Presence = fraction of samples containing the bit.")
    md_lines.append(f"- {high_target}/{low_target} ratios computed from target quantiles in the data.")
    md_lines.append(
        f"- Enrich log2 > 0 indicates enrichment in {high_target}; < 0 indicates enrichment in {low_target}."
    )
    md_lines.append("- Cluster id groups bits that co-occur based on Jaccard similarity.")
    if forced_rank_note:
        md_lines.append(f"- * = forced inclusion. {forced_rank_note}")
    md_lines.append("")
    if cluster_map:
        md_lines.append("## Co-occurrence Clusters (by Feature Label)")
        for cid in sorted(cluster_map):
            labels = ", ".join(cluster_map[cid])
            md_lines.append(f"- Cluster {cid}: {labels}")
        md_lines.append("")
    md_lines.append("## Constraints for Copilot")
    md_lines.append("- You must only use the features listed in the table above. Do not invent new features.")
    md_lines.append("- Output exactly **1 main hypothesis** and **5 supporting mechanisms**.")
    md_lines.append("- Each mechanism must reference **one or more features** (by label).")
    md_lines.append("- Explain **why** each feature could be important (connect to chemistry/physics).")
    md_lines.append("- Mention that importance comes from **XGBoost gain** trained on `merged_final.csv` using:")
    md_lines.append("  - `Initiator +anhydride+epoxy+[*]` Morgan fingerprint bits")
    md_lines.append("  - `Initiator Percentage (%)` numeric input")
    md_lines.append("- Importance values in the table are **normalized gain** within the top-K features.")
    md_lines.append("- Clearly separate speculation from evidence (mark speculative if weak).")
    md_lines.append("- Example allowed mechanism framing (if relevant to `Init%`): ionic Stark-like effect.")
    md_lines.append("- Example stylistic mechanism snippet (for guidance only):")
    md_lines.append(
        "  Heavy-atom-associated red shift. Sulfur-containing motifs are repeatedly highlighted (e.g., Main-x, S-ester; Main-x, thioether). "
        "Relative to oxygen analogs, the dominance of sulfur features is consistent with higher polarizability and heavy-atom-associated "
        "perturbations of excited-state electronic structure, which can favor longer-wavelength emission and facilitate n→π* transitions "
        "in relevant local motifs."
    )
    md_lines.append("- Mechanism 2 and Mechanism 5 must cite **RAG literature** (do not fabricate).")
    md_lines.append(
        f"- For each mechanism, provide **{high_target}** and **{low_target}** interpretations (paired contrast)."
    )
    md_lines.append("- Mechanisms must be **purely explanatory** (no validation conditions, no “if/only if/otherwise/verify”).")
    md_lines.append("- Avoid shallow statements like “statistical importance implies RIM”. You must explain **how** structure drives behavior.")
    md_lines.append("- Consider covering multiple important features to avoid a narrow view; do not hard‑code a fixed feature list.")
    md_lines.append("- Mechanism themes should be as diverse as possible (avoid being locked into a single prior theme).")
    md_lines.append("- If similar papers exist, list them in a short **Related Literature** list (from RAG).")
    md_lines.append("")
    md_lines.append("## Output Format")
    md_lines.append("1. **Main Hypothesis**: ...")
    md_lines.append("2. **Mechanism 1**: ...")
    md_lines.append("3. **Mechanism 2**: ...")
    md_lines.append("4. **Mechanism 3**: ...")
    md_lines.append("5. **Mechanism 4**: ...")
    md_lines.append("6. **Mechanism 5**: ...")

    Path(args.out_md).write_text("\n".join(md_lines), encoding="utf-8")
    print(f"OK: wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
