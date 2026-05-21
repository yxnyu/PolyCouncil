#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path

_USE_COPILOT_CLI = True  # Default: copilot CLI. --use-api switches to direct SDK.


def _run_copilot_cli(prompt: str, model: str, allow_all: bool) -> str:
    cmd = [os.environ.get("COPILOT_BIN", "copilot"), "-p", prompt]
    if model:
        cmd += ["--model", model]
    if allow_all:
        cmd += ["--allow-all-tools", "--allow-all-paths", "--allow-all-urls"]
    for attempt in range(2):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return res.stdout.strip()
        err = (res.stderr.strip() or res.stdout.strip()).lower()
        if "missing finish_reason" in err and attempt == 0:
            continue
        if "invalid_request_body" in err and attempt == 0:
            continue
        raise RuntimeError(res.stderr.strip() or res.stdout.strip())
    raise RuntimeError("copilot failed after retries")


def run_copilot(prompt: str, model: str, allow_all: bool) -> str:
    if _USE_COPILOT_CLI:
        return _run_copilot_cli(prompt, model, allow_all)
    from llm_backend import call_llm
    return call_llm(prompt, model=model)


def strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def prune_anchor_lists(md: str, keep_n: int = 3) -> str:
    lines = md.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        # Marker matches both the new English form and the legacy Chinese form
        # produced by older versions of generate_polycouncil_report.py.
        stripped = line.strip()
        if stripped.startswith("- Structural evidence (spec view):") or \
           stripped.startswith("- 结构证据（说明书版）:"):
            i += 1
            items: list[str] = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s", lines[i]):
                items.append(lines[i])
                i += 1
            out.extend(items[:keep_n])
            if len(items) > keep_n:
                out.append(f"- (the remaining {len(items) - keep_n} anchors are collapsed; see the raw report)")
            continue
        i += 1
    return "\n".join(out)


def validate_polished(src: str, polished: str) -> tuple[bool, str]:
    required_headers = [
        "## Overview",
        "## Likelihood Ranking (Numeric)",
        "## Final Summary (1 Hypothesis + 5 Mechanisms)",
        "## Hypotheses Detail (2 Hypotheses + 8 Mechanisms)",
    ]
    for h in required_headers:
        if h not in polished:
            return False, f"missing section header: {h}"

    # Check all evidence ID formats: LIT-xxx, crossref:xxx, s2:xxx
    _eid_re = r"\b(?:LIT-[A-Za-z0-9._-]+|crossref:[A-Za-z0-9./_-]+|s2:[A-Za-z0-9._-]+)\b"
    src_ids = set(re.findall(_eid_re, src))
    out_ids = set(re.findall(_eid_re, polished))
    if src_ids and not src_ids.issubset(out_ids):
        missing = sorted(src_ids - out_ids)[:5]
        return False, f"missing evidence ids: {missing}"

    # Bilingual: match new English "Bit-N" and legacy Chinese "位点N"
    _bit_pat = r"(?:位点|Bit-)(\d+)"
    src_bits = set(re.findall(_bit_pat, src))
    out_bits = set(re.findall(_bit_pat, polished))
    if src_bits:
        coverage = len(src_bits & out_bits) / max(1, len(src_bits))
        if coverage < 0.8:
            return False, f"bit coverage too low: {coverage:.2f}"

    if len(polished) < max(3000, int(len(src) * 0.35)):
        return False, "polished text too short"
    return True, "ok"


def build_prompt(target_label: str, text: str) -> str:
    tl = target_label.upper().replace("Λ", "λ").strip()

    # --- target-specific domain checks ---
    if tl == "QY":
        domain_checks = """
8) **QY-specific review (extremely important)**:
   - Every mechanism's causal chain must terminate in "quantum-yield change", not "λ_em shift / red-shift / blue-shift".
     If a mechanism's endpoint is a λ_em shift, rewrite it as a QY change (k_r / k_nr competition).
   - QY mechanisms should discuss the competition between the radiative rate k_r (e.g. TSCT
     oscillator strength, donor–acceptor orbital overlap) and the non-radiative rate k_nr
     (e.g. vibrational relaxation, intersystem crossing ISC, conformational flexibility).
   - Sulfur-containing structures must discuss both sides: "high polarisability enhances TSCT"
     AND "heavy-atom effect promotes ISC".
   - **Dominant-channel attribution**: review each QY mechanism. If it claims to affect both
     k_r and k_nr without distinguishing the dominant channel, rewrite it to mark which
     channel is dominant. Rules:
     a) If the structure mainly affects oscillator strength / orbital overlap → tag "dominant k_r".
     b) If the structure mainly affects conformational rigidity / vibrational relaxation / ISC
        → tag "dominant k_nr".
     c) Only when the structure genuinely acts on both channels (e.g. sulfur-containing groups)
        may both be discussed, and you must still mark which dominates.
     Do not allow every mechanism to fall back on a one-size-fits-all "both raises k_r and
     suppresses k_nr" sentence."""
    elif tl in {"LEM", "λ_EM"}:
        domain_checks = """
8) **λ_em-specific review**: mechanism endpoints should be "continuous emission-wavelength shift",
   discussing TSCT-state energy modulation."""
    else:
        domain_checks = ""

    return f"""
You are a paper-polishing editor and photophysics-domain expert. Polish the report below into a
version ready for direct reading by an advisor or reviewer.

Hard constraints (mandatory):
1) Polishing only — do not invent new facts and do not change numerical conclusions.
2) All evidence IDs (LIT-..., crossref:..., s2:...) must be preserved.
3) Do not delete the top-level section headers:
   - Overview
   - Likelihood Ranking (Numeric)
   - Final Summary (1 Hypothesis + 5 Mechanisms)
   - Hypotheses Detail (2 Hypotheses + 8 Mechanisms)
4) Remove repetitive boilerplate and template sentences; rewrite into smooth causal prose.
   In particular for the "High/Low {target_label} mechanistic explanation" sections — if
   multiple mechanisms use almost identical generic sentences, rewrite each one into a
   differentiated explanation matched to that mechanism's specific content.
5) Each mechanism's "Structural evidence (spec view)" has been pre-collapsed; preserve its
   list items and numbering unchanged.
6) Output in English. Use {target_label} for the target label.
7) Output the markdown body only — do not explain what you did.
{domain_checks}
9) **Terminology-normalisation review**:
   - The following non-standard terms are forbidden (replace if present):
     spatial electronic coupling region → donor-acceptor coupling region
     effective coupling domain → chromophore cluster
     through-space interaction network → TSCT pathway
     coupling manifold / super-nodes / network dead ends → delete or replace with standard photophysics terminology
     configuration drift → conformational relaxation
     radiative recombination centers → emissive sites / luminescent centers
   - Prefer standard photophysics terms: k_r, k_nr, ISC, RIM, TSCT, AIE, chromophore cluster, etc.

Report source:
{text}
""".strip()


def main() -> int:
    ap = argparse.ArgumentParser(description="Polish council markdown report with a final LLM editor.")
    ap.add_argument("--in", dest="in_path", required=True, help="Input report markdown")
    ap.add_argument("--out", dest="out_path", required=True, help="Output polished markdown")
    ap.add_argument("--target-label", default="QY")
    ap.add_argument("--model", default="gpt-5.2")
    ap.add_argument("--copilot-allow-all", action="store_true")
    ap.add_argument("--use-api", action="store_true",
                    help="Use direct API calls instead of copilot CLI.")
    ap.add_argument("--keep-raw-copy", default="", help="Optional path to save pre-polish reduced raw text")
    args = ap.parse_args()

    global _USE_COPILOT_CLI
    _USE_COPILOT_CLI = not args.use_api

    src_path = Path(args.in_path)
    out_path = Path(args.out_path)
    src = src_path.read_text(encoding="utf-8")
    reduced = prune_anchor_lists(src, keep_n=3)

    if args.keep_raw_copy:
        Path(args.keep_raw_copy).write_text(reduced, encoding="utf-8")

    try:
        prompt = build_prompt(args.target_label, reduced)
        raw = run_copilot(prompt, model=args.model, allow_all=args.copilot_allow_all)
        polished = strip_fences(raw)
        ok, why = validate_polished(reduced, polished)
        if not ok:
            print(f"WARN: polish validation failed ({why}); fallback to reduced raw.")
            polished = reduced
    except Exception as e:
        print(f"WARN: polish failed ({e}); fallback to reduced raw.")
        polished = reduced

    out_path.write_text(polished.strip() + "\n", encoding="utf-8")
    print(f"OK: wrote polished report {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
