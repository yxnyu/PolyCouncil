import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

bit_re = re.compile(r"(?:位点|Bit-)(\d+)")  # matches new English "Bit-N" and legacy Chinese "位点N"
# Also match English-style references: Main-125, Init-74, FP_790
bit_re_en = re.compile(r"(?:Main|Init)-?(\d+)|FP_(\d+)")


def _json_default(obj):
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def build_bit_map(mapped_csv: Path):
    df = pd.read_csv(mapped_csv)
    bit_map = {}
    structure_map = {}
    for _, r in df.iterrows():
        bit = r.get("bit")
        if pd.isna(bit):
            continue
        try:
            bit = int(bit)
        except Exception:
            continue
        if bit in bit_map:
            continue
        cls = str(r.get("substructure_class", "")).strip() or "Unknown"
        smarts = str(r.get("example_fragment_smarts", "")).strip()
        smiles = str(r.get("example_fragment_smiles", "")).strip()
        frag = smiles if smiles and smiles.lower() != "nan" else smarts
        frag = frag if frag and frag.lower() != "nan" else ""
        bit_map[bit] = {
            "class": cls,
            "frag": frag,
        }
        structure_map[str(bit)] = {
            "class": cls,
            "fragment_smiles": smiles if smiles.lower() != "nan" else "",
            "fragment_smarts": smarts if smarts.lower() != "nan" else "",
            "source_column": str(r.get("source_column", "")),
        }
    return bit_map, structure_map


def replace_fp(text: str, bit_map: dict[int, dict]) -> str:
    if not isinstance(text, str):
        return text

    def repl(match):
        bit = int(match.group(1))
        info = bit_map.get(bit)
        if info:
            cls = info.get("class", "Unknown")
            frag = info.get("frag", "")
            if frag:
                return f"Bit-{bit} ({cls}, fragment: {frag})"
            return f"Bit-{bit} ({cls})"
        return f"Bit-{bit}"

    # Replace full prefixed tokens first (fixed regex: use proper \s* not double-escaped)
    text = re.sub(r"Initiator\s*\+anhydride\+epoxy\+\[\*\]_FP_(\d+)", repl, text)
    # Clean already-replaced tokens that kept prefix (new English "Bit-" form + legacy Chinese "位点")
    text = re.sub(r"Initiator\s*\+anhydride\+epoxy\+\[\*\]_Bit-", "Bit-", text)
    text = re.sub(r"Initiator\s*\+anhydride\+epoxy\+\[\*\]_位点", "位点", text)
    text = text.replace("Initiator +anhydride+epoxy+[*]_Bit-", "Bit-")
    text = text.replace("Initiator +anhydride+epoxy+[*]_位点", "位点")
    # Replace remaining FP_### tokens
    text = re.sub(r"FP_(\d+)", repl, text)
    # Also replace English-style Main-XXX / Init-XXX patterns commonly output by LLMs
    def repl_label(match):
        bit = int(match.group(2))
        info = bit_map.get(bit)
        if info:
            cls = info.get("class", "Unknown")
            frag = info.get("frag", "")
            if frag:
                return f"Bit-{bit} ({cls}, fragment: {frag})"
            return f"Bit-{bit} ({cls})"
        return match.group(0)  # keep original if bit not found
    text = re.sub(r"(Main|Init)-?(\d+)", repl_label, text)
    return text


def process_mechanism(mech: dict, bit_map: dict) -> dict:
    for key in ["title", "text", "high_qy", "low_qy", "high_target", "low_target", "about_qy"]:
        if key in mech:
            mech[key] = replace_fp(mech[key], bit_map)
    return mech


def merge_about_qy(mech: dict, about_label: str = "QY") -> dict:
    if "high_qy" in mech or "low_qy" in mech or "high_target" in mech or "low_target" in mech:
        high = mech.pop("high_qy", mech.pop("high_target", ""))
        low = mech.pop("low_qy", mech.pop("low_target", ""))
        if high or low:
            # Minimal merge, avoid extra interpretation
            mech["about_qy"] = f"High {about_label}: {high}; Low {about_label}: {low}".strip("; ")
    return mech


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="outputs/council_runs/polycouncil_final.json")
    ap.add_argument("--mapped", default="data/importance/xgb_qy_feature_importance_mapped.csv")
    ap.add_argument("--about-label", default="QY", help="Label used when merging high_qy/low_qy into about_qy.")
    ap.add_argument(
        "--merge-about-qy",
        choices=["none", "final_summary", "all"],
        default="all",
        help="Merge high/low into about_qy.",
    )
    args = ap.parse_args()

    bit_map, structure_map = build_bit_map(Path(args.mapped))
    mapped_df = pd.read_csv(Path(args.mapped))
    if "gain" in mapped_df.columns:
        mapped_df["gain"] = pd.to_numeric(mapped_df["gain"], errors="coerce").fillna(0.0)
    data = json.loads(Path(args.json).read_text())

    def row_to_ctx(rr: pd.Series, matched_by: str = "") -> dict:
        bit_val = rr.get("bit")
        if pd.isna(bit_val):
            bit = None
        else:
            try:
                bit = int(bit_val)
            except Exception:
                bit = None
        return {
            "feature": str(rr.get("feature", "")),
            "bit": bit,
            "class": str(rr.get("substructure_class", "")),
            "mechanism_hint": str(rr.get("mechanism_hint", "")),
            "gain": rr.get("gain", ""),
            "weight": rr.get("weight", ""),
            "presence_ratio": rr.get("presence_ratio", ""),
            "enrichment_log2": rr.get("enrichment_log2", ""),
            "cooccur_cluster": rr.get("cooccur_cluster", ""),
            "matched_by": matched_by,
        }

    mapped_sorted = mapped_df.sort_values("gain", ascending=False).reset_index(drop=True)
    by_bit: dict[int, pd.Series] = {}
    by_feature: dict[str, pd.Series] = {}
    for _, rr in mapped_sorted.iterrows():
        feat = str(rr.get("feature", "")).strip()
        if feat and feat not in by_feature:
            by_feature[feat] = rr
        bit_val = rr.get("bit")
        if pd.isna(bit_val):
            continue
        try:
            bit = int(bit_val)
        except Exception:
            continue
        if bit not in by_bit:
            by_bit[bit] = rr

    def enrich_ctx_item(item: dict) -> dict:
        if not isinstance(item, dict):
            return item

        rr = None
        bit_val = item.get("bit")
        if bit_val is not None:
            try:
                bit = int(bit_val)
                rr = by_bit.get(bit)
            except Exception:
                rr = None

        if rr is None:
            feat = str(item.get("feature", "")).strip()
            if feat:
                rr = by_feature.get(feat)

        if rr is None:
            return item

        merged = dict(item)
        # Keep existing values unless missing/empty.
        for src, dst in [
            ("substructure_class", "class"),
            ("mechanism_hint", "mechanism_hint"),
            ("gain", "gain"),
            ("weight", "weight"),
            ("presence_ratio", "presence_ratio"),
            ("enrichment_log2", "enrichment_log2"),
            ("cooccur_cluster", "cooccur_cluster"),
        ]:
            if (dst not in merged) or (str(merged.get(dst, "")).strip() == ""):
                merged[dst] = rr.get(src, "")

        if "feature" not in merged or str(merged.get("feature", "")).strip() == "":
            merged["feature"] = str(rr.get("feature", ""))
        if merged.get("bit") is None and not pd.isna(rr.get("bit")):
            try:
                merged["bit"] = int(rr.get("bit"))
            except Exception:
                pass

        return merged

    def enrich_feature_context_list(ctx_list):
        if not isinstance(ctx_list, list):
            return ctx_list
        out = []
        for c in ctx_list:
            out.append(enrich_ctx_item(c))
        return out

    # Track bits already assigned across mechanisms for diversity enforcement
    _global_used_bits: set[int] = set()

    def gather_feature_context(text, title: str = "", about_qy: str = "", max_ctx: int = 5):
        text = text if isinstance(text, str) else ""
        title = title if isinstance(title, str) else ""
        about_qy = about_qy if isinstance(about_qy, str) else ""
        blob = f"{title} {text} {about_qy}".lower()
        # Extract bits from both Chinese (位点XXX) and English (Main-XXX, Init-XXX, FP_XXX) patterns
        bits = set(int(b) for b in bit_re.findall(text))
        for m_en in bit_re_en.finditer(text):
            b_en = m_en.group(1) or m_en.group(2)
            if b_en:
                bits.add(int(b_en))
        # Also scan title and about_qy for bit references
        for extra_text in [title, about_qy]:
            bits.update(int(b) for b in bit_re.findall(extra_text))
            for m_en in bit_re_en.finditer(extra_text):
                b_en = m_en.group(1) or m_en.group(2)
                if b_en:
                    bits.add(int(b_en))

        ctx = []
        used_keys: set[tuple] = set()

        def add_row(rr: pd.Series, matched_by: str):
            bit_val = rr.get("bit")
            if pd.isna(bit_val):
                bit = None
            else:
                try:
                    bit = int(bit_val)
                except Exception:
                    bit = None
            key = (bit, str(rr.get("feature", "")))
            if key in used_keys:
                return
            ctx.append(row_to_ctx(rr, matched_by))
            used_keys.add(key)

        # Helper: get bit from a row
        def _row_bit(rr: pd.Series):
            bv = rr.get("bit")
            if pd.isna(bv):
                return None
            try:
                return int(bv)
            except Exception:
                return None

        # 1) Exact bit references in mechanism text (highest priority).
        #    Limit reused (globally shared) bit_refs to max 1 per mechanism
        #    to leave room for unique evidence.
        reused_bitref_count = 0
        _MAX_REUSED_BITREFS = 1
        for b in sorted(bits):
            row = mapped_df[mapped_df["bit"] == b].head(1)
            if row.empty:
                continue
            if b in _global_used_bits:
                reused_bitref_count += 1
                if reused_bitref_count > _MAX_REUSED_BITREFS:
                    continue  # skip this reused bit_ref, let keyword step find unique ones
            add_row(row.iloc[0], "bit_ref")
            if len(ctx) >= max_ctx:
                break

        # 2) Keyword-based: infer additional structures from mechanism wording.
        #    Prefer bits NOT yet used by other mechanisms (diversity).
        #    Cap reused (used_rows) entries to max 1 per keyword rule.
        if len(ctx) < max_ctx and blob.strip():
            kw_rules = [
                (
                    ("芳香", "aromatic", "pi-", "π", "excimer", "aggregate", "共轭"),
                    lambda rr: "aromatic" in str(rr.get("substructure_class", "")).lower()
                    or "π" in str(rr.get("mechanism_hint", "")).lower()
                    or "aromatic" in str(rr.get("mechanism_hint", "")).lower(),
                    "keyword_aromatic",
                ),
                (
                    ("磷鎓", "磷", "phosphonium", "p-ph3", "triphenylphosphonium"),
                    lambda rr: "phosphonium" in str(rr.get("substructure_class", "")).lower()
                    or "#15+" in str(rr.get("example_fragment_smarts", "")).lower()
                    or "[p+]" in str(rr.get("example_fragment_smarts", "")).lower(),
                    "keyword_phosphonium",
                ),
                (
                    ("硫", "sulfur", "thio"),
                    lambda rr: "#16" in str(rr.get("example_fragment_smarts", "")).lower()
                    or "s" in str(rr.get("example_fragment_smiles", "")).lower(),
                    "keyword_sulfur",
                ),
                (
                    ("酯", "羰基", "ester", "carbonyl", "极性", "polar"),
                    lambda rr: "ester" in str(rr.get("substructure_class", "")).lower()
                    or "carbonyl" in str(rr.get("substructure_class", "")).lower(),
                    "keyword_ester",
                ),
                (
                    ("烷基", "chain", "疏水", "mobility"),
                    lambda rr: "alkyl/chain" in str(rr.get("substructure_class", "")).lower(),
                    "keyword_alkyl_chain",
                ),
                (
                    ("铵", "amine", "ammonium", "阳离子"),
                    lambda rr: "ammonium/amine" in str(rr.get("substructure_class", "")).lower(),
                    "keyword_ammonium",
                ),
                (
                    ("引发剂", "initiator", "init%", "stark", "浓度"),
                    lambda rr: "initiator percentage" in str(rr.get("feature", "")).lower()
                    or str(rr.get("role", "")).lower() == "init",
                    "keyword_initiator",
                ),
            ]

            for kws, pred, tag in kw_rules:
                if not any(k in blob for k in kws):
                    continue
                cand = mapped_df[mapped_df.apply(pred, axis=1)].sort_values("gain", ascending=False)
                # Diversity: try unused bits first, then allow max 1 shared bit per rule
                unused_rows = []
                used_rows = []
                for _, rr in cand.iterrows():
                    b = _row_bit(rr)
                    if b is not None and b in _global_used_bits:
                        used_rows.append((rr, tag))
                    else:
                        unused_rows.append((rr, tag))
                # Add all unused bits from this keyword rule.
                # Do NOT add reused bits — if all bits of a class are exhausted,
                # skip this rule entirely to avoid redundant evidence in the report.
                for rr, t in unused_rows:
                    add_row(rr, t)
                    if len(ctx) >= max_ctx:
                        break
                if len(ctx) >= max_ctx:
                    break

        # 3) Last fallback: prefer bits not yet used globally.
        if len(ctx) == 0:
            all_bits = mapped_df[mapped_df["bit"].notna()].sort_values("gain", ascending=False)
            unused = all_bits[~all_bits["bit"].apply(lambda b: int(b) in _global_used_bits if pd.notna(b) else False)]
            fallback = unused if len(unused) >= max_ctx else all_bits
            for _, rr in fallback.head(max_ctx).iterrows():
                add_row(rr, "fallback_top_gain")

        # Re-sort ctx: unique bits first (not in _global_used_bits), then shared,
        # each group sorted by gain descending.  This ensures the report's top-3
        # display prioritizes this mechanism's unique contributions.
        def _sort_key(c):
            bv = c.get("bit")
            is_shared = 1 if (bv is not None and int(bv) in _global_used_bits) else 0
            gain = c.get("gain", 0) or 0
            return (is_shared, -gain)
        ctx.sort(key=_sort_key)

        # Register used bits globally for diversity across mechanisms
        for c in ctx:
            bv = c.get("bit")
            if bv is not None:
                _global_used_bits.add(int(bv))

        return ctx

    # attach structure_map for traceability
    if "structure_map" not in data:
        data["structure_map"] = structure_map

    # Replace FP_xxx everywhere in final_hypotheses
    fh = data.get("final_hypotheses", {})
    if isinstance(fh, dict):
        hyps = fh.get("hypotheses", [])
    else:
        hyps = fh if isinstance(fh, list) else []
    for h in hyps:
        for k in ["title", "text", "main_hypothesis"]:
            if k in h:
                h[k] = replace_fp(h[k], bit_map)
        mechs = h.get("mechanisms", [])
        for mech in mechs:
            process_mechanism(mech, bit_map)
            if args.merge_about_qy == "all":
                merge_about_qy(mech, args.about_label)
            # feature_context — always regenerate to apply diversity tracking
            ctx = gather_feature_context(
                mech.get("text", ""),
                title=mech.get("title", ""),
                about_qy=mech.get("about_qy", ""),
            )
            mech["feature_context"] = enrich_feature_context_list(ctx)

    # Reset diversity tracker for final_summary (independent from hypotheses detail)
    _global_used_bits.clear()

    # final_summary merge
    fs = data.get("final_summary", {})
    if isinstance(fs, dict):
        if "main_hypothesis" in fs:
            fs["main_hypothesis"] = replace_fp(fs["main_hypothesis"], bit_map)
        for mech in fs.get("mechanisms", []):
            process_mechanism(mech, bit_map)
            if args.merge_about_qy in ("final_summary", "all"):
                merge_about_qy(mech, args.about_label)
            # Always regenerate to apply diversity tracking
            ctx = gather_feature_context(
                mech.get("text", ""),
                title=mech.get("title", ""),
                about_qy=mech.get("about_qy", ""),
            )
            mech["feature_context"] = enrich_feature_context_list(ctx)

    # Process debate_summary text fields (may contain FP_xxx references)
    ds = data.get("debate_summary")
    if isinstance(ds, dict):
        for key in ("agreed", "disagreed", "revised"):
            items = ds.get(key, [])
            if isinstance(items, list):
                ds[key] = [replace_fp(x, bit_map) if isinstance(x, str) else x for x in items]

    Path(args.json).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=_json_default)
    )
    print(f"OK: updated {args.json}")


if __name__ == "__main__":
    main()
