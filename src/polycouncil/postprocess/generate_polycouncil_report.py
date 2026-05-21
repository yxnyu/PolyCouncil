import argparse
import json
import math
import re
from pathlib import Path

CLASS_CN = {
    "Aromatic": "aromatic fragment",
    "P-Ph3/Phosphonium": "phosphonium cation fragment",
    "Ammonium/Amine": "ammonium/amine fragment",
    "Ester/Carbonyl": "ester/carbonyl fragment",
    "Alkyl/Chain": "alkyl chain segment",
    "Numeric(Initiator %)": "initiator loading",
}

CLASS_HINT = {
    "Aromatic": "Typically associated with stronger pi-pi stacking and electron delocalization, which can lower the excitation energy through through-space interaction.",
    "P-Ph3/Phosphonium": "Typically corresponds to a highly polarized cationic center that can suppress non-radiative relaxation through through-space charge transfer (TSCT).",
    "Ammonium/Amine": "Typically corresponds to local tuning of ionic end groups, affecting the end-group/ester through-space coupling geometry and chain-segment viscosity.",
    "Ester/Carbonyl": "Typically corresponds to a high-dipole microenvironment that tends to stabilize excited states with through-space charge transfer character.",
    "Alkyl/Chain": "Typically corresponds to changes in chain flexibility and the continuity of through-space coupling clusters, affecting the local electronic organization and conformational freedom.",
    "Numeric(Initiator %)": "Directly corresponds to changes in initiator concentration, modulating the probability of end-group/ester through-space coupling and the continuity of delocalization.",
}

def _safe_float(v):
    try:
        f = float(v)
        if f != f:  # NaN
            return None
        return f
    except Exception:
        return None


def _fmt_float(v, digits: int = 3) -> str:
    f = _safe_float(v)
    if f is None:
        return ""
    return f"{f:.{digits}f}"


def _coerce_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        # Prefer human-readable fields when upstream returns structured objects.
        for k in ("title", "statement", "text", "summary", "hypothesis", "main_hypothesis"):
            x = v.get(k)
            if isinstance(x, str) and x.strip():
                return x.strip()
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        parts = [_coerce_text(x).strip() for x in v]
        parts = [x for x in parts if x]
        return "; ".join(parts)
    return str(v)


def _short_frag(frag: str, max_len: int = 36) -> str:
    if not isinstance(frag, str):
        return ""
    frag = frag.strip()
    if len(frag) <= max_len:
        return frag
    return frag[: max_len - 3] + "..."


def _clean_qy_text(text: str, target_label: str = "QY") -> str:
    if not isinstance(text, str):
        return ""
    # Tokens include both new English forms and legacy Chinese forms (高/低)
    # for backward compatibility with older LLM outputs.
    tokens = [
        "High QY",
        "Low QY",
        "高QY",
        "低QY",
        "高Qy",
        "低Qy",
        "High-QY",
        "Low-QY",
        f"High {target_label}",
        f"Low {target_label}",
        f"High-{target_label}",
        f"Low-{target_label}",
        f"高{target_label}",
        f"低{target_label}",
    ]
    for token in tokens:
        text = text.replace(token, "")
    text = text.strip()
    text = text.lstrip("：:;；-–— ")
    text = re.sub(r"[；;]\s*[:：]\s*", "；", text)
    return text


def about_qy_from(mech: dict, target_label: str = "QY") -> str:
    raw = mech.get("about_qy")
    if isinstance(raw, str) and raw.strip():
        text = raw.strip()
        # Bilingual regex: matches both new English ("High/Low") and legacy Chinese ("高/低") output.
        pat = (
            rf"(?:高|High)\s*{re.escape(target_label)}\s*[:：]\s*(.*?)\s*[；;]\s*"
            rf"(?:低|Low)\s*{re.escape(target_label)}\s*[:：]\s*(.*)"
        )
        m = re.search(pat, text)
        if m:
            high = _clean_qy_text(m.group(1), target_label)
            low = _clean_qy_text(m.group(2), target_label)
            return f"High {target_label}: {high}; Low {target_label}: {low}"
        return _clean_qy_text(text, target_label)

    high = _clean_qy_text(mech.get("high_qy", mech.get("high_target", "")), target_label)
    low = _clean_qy_text(mech.get("low_qy", mech.get("low_target", "")), target_label)
    if high or low:
        return f"High {target_label}: {high}; Low {target_label}: {low}".strip("; ")
    return ""


def _friendly_class(cls: str) -> str:
    c = (cls or "").strip()
    if c in CLASS_CN:
        return CLASS_CN[c]
    if c.startswith("Atom-center("):
        atom = c.removeprefix("Atom-center(").removesuffix(")")
        return f"{atom} atom-centered local environment (low resolution)"
    if c in {"Unknown", "", "nan", "None"}:
        return "unidentified fragment"
    return c


def _is_low_specificity_class(cls: str) -> bool:
    c = (cls or "").strip()
    return c.startswith("Atom-center(") or c in {"Unknown", "", "nan", "None"}


def _class_hint(cls: str) -> str:
    c = (cls or "").strip()
    if c in CLASS_HINT:
        return CLASS_HINT[c]
    if c.startswith("Atom-center("):
        return "This site only reflects changes in the local atomic environment; it cannot independently support a full mechanism and must be interpreted jointly with high-resolution fragments."
    if c in {"Unknown", "", "nan", "None"}:
        return "This site has not yet been resolved to a stable fragment; it must be interpreted together with other sites."
    return "This category may affect the excited state by modifying the local electronic structure, polarity, or chain-segment motion."


def _pct(v) -> str:
    f = _safe_float(v)
    if f is None:
        return ""
    return f"{f*100:.1f}%"


def _enrich_side(enr: float | None, threshold: float = 0.3) -> str:
    if enr is None:
        return "neutral"
    if enr > threshold:
        return "high"
    if enr < -threshold:
        return "low"
    return "neutral"


def _normalize_anchor(c: dict, structure_map: dict) -> dict:
    bit = c.get("bit")
    try:
        bit = int(bit) if bit is not None else None
    except Exception:
        bit = None

    feature = str(c.get("feature", "")).strip()
    cls_raw = str(c.get("class", "")).strip()
    if cls_raw.lower() in {"", "nan", "none"}:
        if "initiator percentage" in feature.lower() or "init%" in feature.lower():
            cls = "Numeric(Initiator %)"
        else:
            cls = "Unknown"
    else:
        cls = cls_raw

    frag = ""
    if bit is not None:
        info = structure_map.get(str(bit), {})
        frag = str(info.get("fragment_smiles") or info.get("fragment_smarts") or "").strip()
    frag = _short_frag(frag)

    enr = _safe_float(c.get("enrichment_log2"))
    if enr is not None and not math.isfinite(enr):
        enr_txt = "+∞" if enr > 0 else "-∞"
    else:
        enr_txt = "" if enr is None else f"{enr:+.2f}"
    gain = _safe_float(c.get("gain"))
    gain_txt = _fmt_float(gain, 4) if gain is not None else ""
    weight = _safe_float(c.get("weight"))
    return {
        "bit": bit,
        "feature": feature,
        "class": cls,
        "class_cn": _friendly_class(cls),
        "frag": frag,
        "gain": gain,
        "gain_txt": gain_txt,
        "weight": weight,
        "presence": _safe_float(c.get("presence_ratio")),
        "presence_txt": _pct(c.get("presence_ratio")),
        "enrich": enr,
        "enrich_txt": enr_txt,
        "side": _enrich_side(enr),
        "matched_by": str(c.get("matched_by", "")).strip(),
    }


def _frag_traits(frag: str) -> str:
    if not frag:
        return ""
    traits = []
    if "S" in frag:
        traits.append("sulfur bridge")
    if "[P+]" in frag or "P+" in frag:
        traits.append("phosphonium center")
    if "c" in frag:
        traits.append("aromatic fragment")
    if "C(=O)O" in frag or "OC(=O)" in frag:
        traits.append("ester/carbonyl dipole")
    if len(traits) > 2:
        traits = traits[:2]
    return ", ".join(traits)


def _anchor_hint(a: dict, target_label: str) -> str:
    cls = a.get("class", "")
    side = a.get("side", "neutral")
    trait = _frag_traits(a.get("frag", ""))
    is_qy = target_label.upper().replace("Λ", "λ").strip() == "QY"

    if cls == "Ester/Carbonyl":
        if side == "high":
            if is_qy:
                text = f"This site aligns with high {target_label}, indicating that the ester/carbonyl neighborhood can serve as an effective acceptor enhancing the TSCT radiative transition."
            else:
                text = f"This site aligns with high {target_label}, indicating that the ester/carbonyl neighborhood is more likely to provide effective dipolar stabilization."
        elif side == "low":
            if is_qy:
                text = f"This site aligns with low {target_label}, suggesting that a loose conformation around the ester/carbonyl neighborhood may introduce non-radiative decay channels."
            else:
                text = f"This site aligns with low {target_label}, suggesting that the ester/carbonyl neighborhood may introduce unfavorable conformations or couplings."
        else:
            text = "This site is direction-neutral, reflecting the presence of background functional groups rather than a single-site main driver."
    elif cls == "Aromatic":
        if side == "high":
            if is_qy:
                text = f"This site aligns with high {target_label}; favorable pi-pi stacking can enhance the radiative transition and suppress conformational relaxation."
            else:
                text = f"This site aligns with high {target_label}, tending to support more effective delocalization or stacking."
        elif side == "low":
            if is_qy:
                text = f"This site aligns with low {target_label}; an unfavorable stacking geometry may increase non-radiative decay."
            else:
                text = f"This site aligns with low {target_label}, possibly corresponding to an unfavorable stacking geometry or an elevated energy level."
        else:
            text = "This site is direction-neutral, indicating that the aromatic backbone itself is not a one-way determining factor."
    elif cls in {"P-Ph3/Phosphonium", "Ammonium/Amine"}:
        if side == "high":
            if is_qy:
                text = f"This site aligns with high {target_label}; ionic anchoring can rigidify the local conformation and suppress non-radiative decay."
            else:
                text = f"This site aligns with high {target_label}, pointing to more favorable ionic local-field stabilization."
        elif side == "low":
            if is_qy:
                text = f"This site aligns with low {target_label}; unfavorable ionic arrangements may introduce quenching channels."
            else:
                text = f"This site aligns with low {target_label}, possibly corresponding to stronger shielding or a poorer ionic geometry."
        else:
            text = "This site is direction-neutral, suggesting that the contribution of the ionic environment must be judged jointly with other sites."
    elif cls == "Alkyl/Chain":
        if side == "high":
            if is_qy:
                text = f"This site aligns with high {target_label}; the chain segment may restrict conformational freedom and thus suppress vibrational relaxation."
            else:
                text = f"This site aligns with high {target_label}, possibly reflecting more favorable chain-segment packing or kinematic constraints."
        elif side == "low":
            if is_qy:
                text = f"This site aligns with low {target_label}; excessive flexibility may increase vibrational relaxation and lead to non-radiative losses."
            else:
                text = f"This site aligns with low {target_label}, possibly corresponding to excessive flexibility or an unfavorable phase distribution."
        else:
            text = "This site is direction-neutral; the role of the chain segment is more likely background modulation rather than a main driver."
    else:
        text = _class_hint(cls)

    if trait:
        text += f" (fragment features: {trait})"
    return text


def _fmt_hist_ref(item) -> str:
    if isinstance(item, dict):
        title = str(item.get("title", "")).strip()
        year = str(item.get("year", "")).strip()
        doi = str(item.get("doi", "")).strip()
        url = str(item.get("url", "")).strip()
        parts = []
        if title:
            parts.append(title)
        if year:
            parts.append(year)
        if doi:
            parts.append(f"DOI:{doi}")
        if url:
            parts.append(url)
        return " | ".join(parts)
    return str(item).strip()


def _historical_lines_from_mech(mech: dict, target_label: str) -> list[str]:
    raw = mech.get("historical_context", {})
    refs = []
    bridge = ""
    if isinstance(raw, dict):
        raw_refs = raw.get("references", [])
        if isinstance(raw_refs, list):
            refs = [_fmt_hist_ref(x) for x in raw_refs if _fmt_hist_ref(x)]
        elif isinstance(raw_refs, str) and raw_refs.strip():
            refs = [raw_refs.strip()]
        bridge = str(raw.get("bridge", "")).strip()
    elif isinstance(raw, list):
        refs = [_fmt_hist_ref(x) for x in raw if _fmt_hist_ref(x)]
    elif isinstance(raw, str) and raw.strip():
        bridge = raw.strip()

    if not refs:
        rl = mech.get("related_literature", [])
        if isinstance(rl, list):
            refs = [str(x).strip() for x in rl if str(x).strip()]

    if not refs and not bridge:
        return []

    lines = []
    lines.append("- Historical literature mirror (council-generated):")
    for i, r in enumerate(refs[:2], 1):
        lines.append(f"{i}. {r}")
    if bridge:
        lines.append(f"- Relation to this mechanism: {bridge}")
    elif refs:
        lines.append(f"- Relation to this mechanism: combine the historical leads above with the current site evidence to interpret the {target_label} trend.")
    return lines


def _render_about_qy(lines: list[str], mech: dict, target_label: str):
    # Try direct high_qy / low_qy fields first (before about_qy merge)
    high_raw = mech.get("high_qy", mech.get("high_target", ""))
    low_raw = mech.get("low_qy", mech.get("low_target", ""))

    # If fields exist and are non-trivial, use them directly
    if isinstance(high_raw, str) and isinstance(low_raw, str) and (len(high_raw.strip()) > 5 or len(low_raw.strip()) > 5):
        high_clean = _clean_qy_text(high_raw, target_label)
        low_clean = _clean_qy_text(low_raw, target_label)
        if high_clean:
            lines.append(f"- High-{target_label} side explanation: {high_clean}")
        if low_clean:
            lines.append(f"- Low-{target_label} side explanation: {low_clean}")
        if high_clean or low_clean:
            return

    # Fall back to about_qy (pre-merged field)
    about = about_qy_from(mech, target_label)
    if not about:
        return

    # Bilingual regex: split about_qy from both new English ("High/Low") and legacy Chinese ("高/低") forms.
    split_pat = (
        rf"(?:高|High)\s*{re.escape(target_label)}\s*[:：]\s*(.*?)\s*[；;]\s*"
        rf"(?:低|Low)\s*{re.escape(target_label)}\s*[:：]\s*(.*)"
    )
    m = re.search(split_pat, about)
    if m:
        high_clean = _clean_qy_text(m.group(1), target_label)
        low_clean = _clean_qy_text(m.group(2), target_label)
        if high_clean:
            lines.append(f"- High-{target_label} side explanation: {high_clean}")
        if low_clean:
            lines.append(f"- Low-{target_label} side explanation: {low_clean}")
    else:
        # Try English split: High XXX: ... ; Low XXX: ...
        en_pat = rf"High\s*{re.escape(target_label)}\s*:?\s*(.*?)\s*[;；]\s*Low\s*{re.escape(target_label)}\s*:?\s*(.*)"
        m_en = re.search(en_pat, about, re.IGNORECASE)
        if m_en:
            lines.append(f"- High-{target_label} side explanation: {m_en.group(1).strip()}")
            lines.append(f"- Low-{target_label} side explanation: {m_en.group(2).strip()}")
        else:
            lines.append(f"- Trend comparison: {about}")


def _feature_anchor_lines(mech: dict, structure_map: dict, target_label: str, max_rows: int = 5) -> list[str]:
    ctx = mech.get("feature_context")
    if not isinstance(ctx, list) or not ctx:
        return [
            "- Structural evidence: no usable anchors were extracted for this mechanism.",
            "- Interpretation boundary: this mechanism is currently inferred primarily from text; review mapped.csv to supplement with site-level evidence.",
        ]

    def _score(x: dict):
        gain = _safe_float(x.get("gain")) or 0.0
        enrich_abs = abs(_safe_float(x.get("enrichment_log2")) or 0.0)
        return (gain, enrich_abs)

    ranked = sorted(ctx, key=_score, reverse=True)[:max_rows]
    anchors = [_normalize_anchor(c, structure_map) for c in ranked]

    # Re-order for readability: high-side -> low-side -> neutral.
    ordered = [a for a in anchors if a["side"] == "high"]
    ordered += [a for a in anchors if a["side"] == "low"]
    ordered += [a for a in anchors if a["side"] == "neutral"]

    classes = []
    for a in ordered:
        if a["class_cn"] not in classes:
            classes.append(a["class_cn"])
    class_txt = ", ".join(classes[:4]) if classes else "unidentified structural categories"

    # --- Weak-evidence warning ---
    _directional = [a for a in ordered if a["side"] in ("high", "low")]
    _total_gain = sum(_safe_float(a.get("gain_txt")) or 0.0 for a in ordered)
    _is_weak = len(ordered) <= 1 and len(_directional) == 0

    lines = []
    if _is_weak:
        lines.append(
            f"- **Evidence-strength warning**: this mechanism has only {len(ordered)} anchor(s) and is direction-neutral"
            f" (total gain={_total_gain:.4f}); the evidence is insufficient to independently support a mechanistic conclusion."
            f" Consider merging with other mechanisms or downgrading to an auxiliary hypothesis."
        )
    lines.append(f"- Structural backbone: this mechanism is mainly driven jointly by {class_txt}.")
    if len(classes) == 1:
        has_high = any(a["side"] == "high" for a in ordered)
        has_low = any(a["side"] == "low" for a in ordered)
        if has_high and has_low:
            lines.append(
                f"- Direction clarification: although all entries belong to \"{class_txt}\", the sites encode different neighborhoods and substitution patterns; the direction is determined by \"site + neighborhood\", not by the functional-group category alone."
            )
    lines.append("- Structural evidence (spec view):")

    for idx, a in enumerate(ordered, 1):
        if a["bit"] is not None:
            anchor_name = f"Bit {a['bit']}"
        else:
            anchor_name = a["feature"] or "unnamed feature"

        piece = f"{idx}. {anchor_name} corresponds to {a['class_cn']}"
        if a["frag"]:
            piece += f" (example fragment `{a['frag']}`)"
        if a["gain_txt"]:
            piece += f", importance (gain)={a['gain_txt']}"
        if a["presence_txt"]:
            piece += f", sample occurrence rate ~{a['presence_txt']}"

        if a["enrich"] is not None:
            if a["side"] == "high":
                piece += f", more enriched on the high-{target_label} side (log2={a['enrich_txt']})"
            elif a["side"] == "low":
                piece += f", more enriched on the low-{target_label} side (log2={a['enrich_txt']})"
            else:
                piece += f", weak two-sided difference (log2={a['enrich_txt']})"
        else:
            piece += ", no stable enrichment statistics are available"

        piece += f". {_anchor_hint(a, target_label)}"
        lines.append(piece)

    high_anchors = [a for a in ordered if a["side"] == "high"]
    low_anchors = [a for a in ordered if a["side"] == "low"]
    if high_anchors or low_anchors:
        high_txt = ", ".join(
            [
                (f"Bit {a['bit']} (gain={a['gain_txt']})" if a["bit"] is not None else f"{a['feature']} (gain={a['gain_txt']})")
                for a in high_anchors[:3]
            ]
        ) or "no clear high-side anchors"
        low_txt = ", ".join(
            [
                (f"Bit {a['bit']} (gain={a['gain_txt']})" if a["bit"] is not None else f"{a['feature']} (gain={a['gain_txt']})")
                for a in low_anchors[:3]
            ]
        ) or "no clear low-side anchors"
        lines.append(
            f"- Comparison conclusion: the high-{target_label} side is mainly pulled by {high_txt}, and the low-{target_label} side is mainly pulled by {low_txt}."
        )
    else:
        lines.append(
            f"- Comparison conclusion: the current anchors show no clear one-sided enrichment, looking more like multi-structural cooperative continuous modulation of {target_label}."
        )

    def _uniq_classes(items: list[dict]) -> str:
        seq = []
        for x in items:
            if x["class_cn"] not in seq:
                seq.append(x["class_cn"])
        return ", ".join(seq[:3]) if seq else "the current anchors"

    if high_anchors:
        high_names = ", ".join(
            [f"Bit {x['bit']}" if x["bit"] is not None else x["feature"] for x in high_anchors[:3]]
        )
        tl = target_label.upper().replace("Λ", "λ").strip()
        if tl == "QY":
            high_explain = (
                f"- High-{target_label} mechanistic explanation: in high-{target_label} samples, "
                f"structures related to {high_names} appear more frequently, indicating that the presence of {_uniq_classes(high_anchors)} "
                f"raises the quantum yield through specific photophysical channels (please specify in the mechanism whether the main effect is on k_r or k_nr)."
            )
        else:
            high_explain = (
                f"- High-{target_label} mechanistic explanation: in high-{target_label} samples, "
                f"structures related to {high_names} appear more frequently, indicating that {_uniq_classes(high_anchors)} "
                f"are more likely to form a local environment favorable for excited-state stabilization (such as stronger donor-acceptor coupling, more effective "
                f"pi-pi stacking, or a more constrained conformation), thereby pushing the spectrum toward the high-{target_label} side."
            )
        lines.append(high_explain)
    if low_anchors:
        low_names = ", ".join(
            [f"Bit {x['bit']}" if x["bit"] is not None else x["feature"] for x in low_anchors[:3]]
        )
        tl = target_label.upper().replace("Λ", "λ").strip()
        if tl == "QY":
            low_explain = (
                f"- Low-{target_label} mechanistic explanation: in low-{target_label} samples, "
                f"structures related to {low_names} appear more frequently, suggesting that these structural combinations lower the quantum yield through specific photophysical channels "
                f"(please specify in the mechanism whether the main effect is a decrease in k_r or an increase in k_nr)."
            )
        else:
            low_explain = (
                f"- Low-{target_label} mechanistic explanation: in low-{target_label} samples, "
                f"structures related to {low_names} appear more frequently, suggesting that these structural combinations tend to "
                f"weaken donor-acceptor coupling or reduce local stabilization effects, keeping the system at a higher excitation energy "
                f"and ultimately landing on the low-{target_label} side."
            )
        lines.append(low_explain)

    low_spec = [a for a in ordered if _is_low_specificity_class(a["class"])]
    if low_spec:
        names = ", ".join(
            [f"Bit {a['bit']}" if a["bit"] is not None else a["feature"] for a in low_spec[:3]]
        )
        lines.append(
            f"- Interpretation boundary: {names} are low-resolution or unresolved sites; interpret them jointly with high-resolution fragment sites to avoid drawing single-site conclusions."
        )

    lines.extend(_historical_lines_from_mech(mech, target_label))

    return lines


def _render_mechanism(lines: list[str], mech: dict, target_label: str, structure_map: dict):
    lines.append(f"**{mech.get('id','')} {mech.get('title','')}**")
    lines.append(_coerce_text(mech.get("text", mech.get("mechanism", ""))))
    _render_about_qy(lines, mech, target_label)

    if mech.get("evidence_ids"):
        lines.append(f"- Evidence: {', '.join(mech['evidence_ids'])}")

    lines.extend(_feature_anchor_lines(mech, structure_map, target_label))
    lines.append("")


def main():
    ap = argparse.ArgumentParser(description="Generate a readable council report.")
    ap.add_argument("--json", default="outputs/council_runs/polycouncil_final.json")
    ap.add_argument("--out", default="outputs/council_runs/polycouncil_report.md")
    ap.add_argument("--target-label", default="QY")
    args = ap.parse_args()

    p = Path(args.json)
    data = json.loads(p.read_text(encoding="utf-8"))

    fh = data.get("final_hypotheses", {})
    if isinstance(fh, dict):
        hyps = fh.get("hypotheses", [])
    else:
        hyps = fh if isinstance(fh, list) else []

    summary = data.get("final_summary", {})
    # If final_summary is a string (LLM didn't return structured JSON), regenerate
    # from the best hypothesis so the report can still render properly.
    if isinstance(summary, str) or (isinstance(summary, dict) and not summary.get("mechanisms")):
        if hyps:
            lr_temp = data.get("likelihood_ranking", {})
            best_hyp = hyps[0]
            if isinstance(lr_temp, dict) and lr_temp.get("order"):
                best_id = lr_temp["order"][0]
                for h in hyps:
                    if h.get("id") == best_id:
                        best_hyp = h
                        break
            best_mechs = best_hyp.get("mechanisms", [])[:5]
            summary = {
                "main_hypothesis": best_hyp.get("main_hypothesis", best_hyp.get("text", "")),
                "mechanisms": [{**m, "id": f"M{i+1}"} for i, m in enumerate(best_mechs)],
            }
        else:
            summary = {}

    # Auto-extract hypothesis titles if missing
    for h in hyps:
        if not h.get("title"):
            mh = h.get("main_hypothesis", "")
            if isinstance(mh, str) and mh:
                title_cand = mh.split("\u3002")[0].split(". ")[0].strip()
                if len(title_cand) > 80:
                    title_cand = title_cand[:80] + "\u2026"
                h["title"] = title_cand

    likelihood = data.get("likelihood_ranking", {})
    structure_map = data.get("structure_map", {})

    lines = []
    lines.append(f"# {args.target_label} Mechanism Council Report")
    lines.append("")
    lines.append("## Overview")
    lines.append(f"- Hypotheses: {len(hyps)}")
    lines.append(f"- Final summary mechanisms: {len(summary.get('mechanisms', [])) if isinstance(summary, dict) else 0}")
    lines.append("")

    lines.append("## Reading Guide")
    lines.append("- `Bit XXX` is the Morgan fingerprint bit index, not a sample ID or an atom index.")
    lines.append("- Each section first gives the mechanism text, then the \"Structural evidence (spec view)\"; each piece of evidence is primarily sorted by importance (gain), with enrichment direction used only as a secondary cue.")
    lines.append("- If the council mechanism provides `historical_context`, the report displays the \"historical literature mirror\" verbatim (~20%) to connect historical observations with the current structural evidence.")
    lines.append("- If \"atom-centered local environment (low resolution)\" appears, the site only provides a directional lead and cannot alone serve as a mechanistic conclusion.")
    lines.append("")

    lines.append("## Likelihood Ranking (Numeric)")
    score_items = []
    if isinstance(likelihood, dict):
        scores_obj = likelihood.get("scores")
        if isinstance(scores_obj, list):
            score_items = scores_obj
        elif isinstance(scores_obj, dict):
            ordered_ids = [
                str(x)
                for x in likelihood.get("order", [])
                if isinstance(x, (str, int))
            ]
            seen = set()
            for hid in ordered_ids:
                v = scores_obj.get(hid)
                if isinstance(v, dict):
                    item = dict(v)
                    item.setdefault("hypothesis_id", hid)
                    score_items.append(item)
                    seen.add(hid)
                elif v is not None:
                    score_items.append({"hypothesis_id": hid, "score": v})
                    seen.add(hid)
            for hid, v in scores_obj.items():
                sid = str(hid)
                if sid in seen:
                    continue
                if isinstance(v, dict):
                    item = dict(v)
                    item.setdefault("hypothesis_id", sid)
                    score_items.append(item)
                else:
                    score_items.append({"hypothesis_id": sid, "score": v})

    if score_items:
        for item in score_items:
            hid = item.get("id") or item.get("hypothesis_id") or "H?"
            score = item.get("score")
            reason = item.get("reason", "")
            hist_align = _safe_float(item.get("historical_alignment"))
            if hist_align is not None:
                lines.append(f"- {hid}: {score}（historical_alignment={hist_align:.2f}） — {reason}")
            else:
                lines.append(f"- {hid}: {score} — {reason}")
    else:
        lines.append("- (No numeric scores)")
    lines.append("")

    # Render multi-dimensional scores if present
    dim_scores = data.get("dimension_scores")
    if isinstance(dim_scores, dict) and dim_scores:
        lines.append("## Multi-Dimensional Evaluation")
        dim_labels = {
            "evidence_support": "Evidence support",
            "internal_consistency": "Internal consistency",
            "testability": "Testability",
            "novelty": "Novelty",
            "chemical_plausibility": "Chemical plausibility",
        }
        for hyp_id, dims in dim_scores.items():
            if not isinstance(dims, dict):
                continue
            dim_parts = []
            for dk, dv in dims.items():
                label = dim_labels.get(dk, dk)
                dim_parts.append(f"{label}={dv}")
            lines.append(f"- {hyp_id}: {', '.join(dim_parts)}")
        lines.append("")

    # Render debate summary if present
    debate_summary = data.get("debate_summary")
    if isinstance(debate_summary, dict) and debate_summary:
        lines.append("## Judge Debate Summary")
        for key, label in [("agreed", "Points of agreement"), ("disagreed", "Points of disagreement"), ("revised", "Points revised")]:
            items = debate_summary.get(key, [])
            if isinstance(items, list) and items:
                lines.append(f"**{label}:**")
                for item in items:
                    lines.append(f"- {_coerce_text(item)}")
        lines.append("")

    lines.append("## Final Summary (1 Hypothesis + 5 Mechanisms)")
    if isinstance(summary, dict):
        main_h = summary.get("main_hypothesis") or summary.get("hypothesis")
        if main_h:
            lines.append("**Main Hypothesis**")
            if isinstance(main_h, dict):
                mh_title = _coerce_text(main_h.get("title"))
                mh_statement = _coerce_text(main_h.get("statement") or main_h.get("text"))
                if mh_title:
                    lines.append(mh_title)
                if mh_statement:
                    lines.append(mh_statement)
                if not mh_title and not mh_statement:
                    lines.append(_coerce_text(main_h))
            else:
                lines.append(_coerce_text(main_h))
            lines.append("")
        for mech in summary.get("mechanisms", []):
            _render_mechanism(lines, mech, args.target_label, structure_map)
    else:
        lines.append("(No final_summary)")
        lines.append("")

    lines.append("## Hypotheses Detail (2 Hypotheses + 8 Mechanisms)")
    for h in hyps:
        hid = h.get("id") or h.get("hypothesis_id") or "H?"
        htitle = _coerce_text(h.get("title") or h.get("name"))
        htext = _coerce_text(h.get("text") or h.get("summary"))
        lines.append(f"### {hid} — {htitle}")
        if htext:
            lines.append(htext)
        lines.append("")
        for mech in h.get("mechanisms", []):
            _render_mechanism(lines, mech, args.target_label, structure_map)

    if structure_map:
        lines.append("## Structure Map (Bit -> Fragment)")
        for bit, info in list(structure_map.items())[:15]:
            frag = info.get("fragment_smiles") or info.get("fragment_smarts") or ""
            cls = info.get("class", "")
            cls_cn = _friendly_class(str(cls))
            if str(cls).startswith("Atom-center("):
                lines.append(f"- Bit {bit}: {cls_cn} | {frag} | Note: low-resolution anchor")
            elif str(cls) in {"Unknown", "", "nan", "None"}:
                lines.append(f"- Bit {bit}: {cls_cn} | {frag} | Note: review the mapping and sample distribution")
            else:
                lines.append(f"- Bit {bit}: {cls_cn} ({cls}) | {frag}")
        if len(structure_map) > 15:
            lines.append(f"- ... ({len(structure_map)-15} more)")
        lines.append("")

    # Final safety: guarantee all entries are strings before join.
    lines = [_coerce_text(x) for x in lines]
    out_path = Path(args.out)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"OK wrote {out_path}")


if __name__ == "__main__":
    main()
