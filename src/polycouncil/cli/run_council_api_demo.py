#!/usr/bin/env python3
"""API-only Council demo — pure-API replacement for the Copilot-CLI pipeline.

3-vendor mixture (per user's AskUserQuestion choice):
  - Generator : OpenAI       (default gpt-4o)
  - Judge A   : Anthropic    (default claude-sonnet-4-5)
  - Judge B   : Google       (default gemini-2.5-pro)
  - RAG-Judge : reuses Judge A
  - Finalizer : reuses Generator

RAG (toggleable):
  default       : real Semantic Scholar + Crossref (no key required)
  --mock-rag    : built-in placeholder docs

Outputs (same schema as outputs/council_runs/iter_*/):
  00_evidence.json          retrieved docs
  01_generator.json         initial hypotheses + 5 mechanisms
  02_judge_a.json           Judge A issues
  03_judge_b.json           Judge B issues
  05_rag_judge.json         corrections grounded in evidence
  14_final_normalized.json  final structured result
  polycouncil_report.md     human-readable Markdown

Entry point (after `pip install -e .`):
    polycouncil-api-demo --target QY --mock-rag --dry-run
Or via module:
    python -m polycouncil.cli.run_council_api_demo --target QY --mock-rag

Env vars (real runs only — --dry-run skips all LLM calls):
    OPENAI_API_KEY      Generator + Finalizer
    ANTHROPIC_API_KEY   Judge A + RAG-Judge
    GOOGLE_API_KEY      Judge B (or GEMINI_API_KEY)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from polycouncil import PROMPTS_DIR, RUNS_DIR
from polycouncil.core import call_llm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults (immutable)
# ---------------------------------------------------------------------------

DEFAULT_MODELS: dict[str, str] = {
    "generator": "gpt-4o",
    "judge_a": "claude-sonnet-4-5",
    "judge_b": "gemini-2.5-pro",
}

MOCK_DOCS: list[dict[str, Any]] = [
    {
        "id": "crossref:10.1039/d1sc05426k",
        "title": "Through-space charge transfer in clusteroluminescent non-conjugated polymers",
        "abstract": (
            "Carbonyl clustering in non-conjugated polyesters establishes a manifold of TSCT "
            "acceptor states. Radiative rate scales with C=O density and aromatic donor proximity."
        ),
        "year": 2023,
        "venue": "Chem. Sci.",
    },
    {
        "id": "crossref:10.1021/acsmacrolett.3c00549.s001",
        "title": "Hydrogen-bond rigidification suppresses non-radiative decay in linear polyesters",
        "abstract": (
            "Hydroxyl/ether networks form physical cross-links via H-bonding, locking conformations "
            "and reducing k_nr by limiting low-frequency vibrational modes."
        ),
        "year": 2024,
        "venue": "ACS Macro Lett.",
    },
    {
        "id": "s2:dfffa642a6fad95ffa291f59e20c5f3f1dd1a4af",
        "title": "Cation-pi modulation of TSCT oscillator strength via phosphonium initiators",
        "abstract": (
            "Triphenylphosphonium cations polarize adjacent aromatic donors, enhancing TSCT "
            "transition dipole moments by ~30% in model polyester systems."
        ),
        "year": 2024,
        "venue": "Angew. Chem. Int. Ed.",
    },
    {
        "id": "crossref:10.1039/d1py01104a",
        "title": "Heavy-atom-induced ISC quenching in sulfur-containing photopolymers",
        "abstract": (
            "Sulfur incorporation accelerates intersystem crossing to dark triplet states, "
            "reducing singlet quantum yield despite increased polarizability."
        ),
        "year": 2022,
        "venue": "Polym. Chem.",
    },
    {
        "id": "crossref:10.1016/j.eurpolymj.2024.112760",
        "title": "Alkyl spacer length controls foldamer geometry and emission efficiency",
        "abstract": (
            "C5-C8 alkyl spacers maximize backbone folding, bringing donor-acceptor pairs into "
            "TSCT-active through-space geometry."
        ),
        "year": 2024,
        "venue": "Eur. Polym. J.",
    },
]

GENERATOR_SCHEMA = (
    '{"hypotheses":[{"id":"H1","main_hypothesis":"...",'
    '"mechanisms":[{"id":"M1","title":"...","text":"...","high_qy":"...","low_qy":"...",'
    '"historical_context":{"references":[],"bridge":"..."},'
    '"evidence_ids":[],"speculative":false}]}]}'
)
JUDGE_SCHEMA = '{"issues":[{"target":"M1","severity":"low|med|high","comment":"..."}]}'
CORRECTIONS_SCHEMA = (
    '{"corrections":[{"mechanism_id":"M1","action":"replace|add_citation|mark_speculative",'
    '"new_text":"...","evidence_ids":["..."]}]}'
)
FINAL_SCHEMA = (
    '{"final_hypotheses":[{"id":"H1","main_hypothesis":"...",'
    '"mechanisms":[{"id":"M1","title":"...","text":"...","high_qy":"...","low_qy":"...",'
    '"historical_context":{"references":[],"bridge":"..."},'
    '"evidence_ids":[],"speculative":false}]}]}'
)


@dataclass(frozen=True)
class RunConfig:
    target: str
    prompt_path: Path
    out_dir: Path
    models: dict[str, str]
    mock_rag: bool
    dry_run: bool
    rag_query: str
    rag_k: int = 10


# ---------------------------------------------------------------------------
# JSON parsing (fence-stripping + brace-matching fallback)
# ---------------------------------------------------------------------------

def try_parse_json(text: str) -> dict | list | None:
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    for i, ch in enumerate(cleaned[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(cleaned[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


# ---------------------------------------------------------------------------
# RAG retrieval
# ---------------------------------------------------------------------------

def fetch_rag_mock(query: str, k: int = 10) -> list[dict]:
    logger.info("RAG mock: returning %d preset docs", min(k, len(MOCK_DOCS)))
    return MOCK_DOCS[:k]


def fetch_rag_real(query: str, k: int = 10) -> list[dict]:
    try:
        import requests
    except ImportError as e:
        raise ImportError("pip install requests  — RAG real mode requires requests") from e

    docs: list[dict] = []
    try:
        r = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": query, "limit": k, "fields": "title,abstract,year,venue"},
            timeout=20,
        )
        for p in (r.json() or {}).get("data", []) or []:
            docs.append({
                "id": "s2:" + (p.get("paperId") or ""),
                "title": p.get("title", "") or "",
                "abstract": p.get("abstract") or "",
                "year": p.get("year"),
                "venue": p.get("venue", "") or "",
            })
    except Exception as e:
        logger.warning("Semantic Scholar failed: %s", e)

    try:
        r = requests.get(
            "https://api.crossref.org/works",
            params={"query": query, "rows": k},
            timeout=20,
            headers={"User-Agent": "polycouncil-demo/0.1"},
        )
        for it in (r.json() or {}).get("message", {}).get("items", []) or []:
            title = (it.get("title") or [""])[0]
            year = ((it.get("issued", {}) or {}).get("date-parts") or [[None]])[0][0]
            venue = (it.get("container-title") or [""])[0]
            abstract = (it.get("abstract") or "")[:500]
            docs.append({
                "id": "crossref:" + (it.get("DOI") or ""),
                "title": title,
                "abstract": abstract,
                "year": year,
                "venue": venue,
            })
    except Exception as e:
        logger.warning("Crossref failed: %s", e)

    logger.info("RAG real: retrieved %d docs total", len(docs))
    return docs[:k]


def format_evidence(docs: list[dict]) -> str:
    lines: list[str] = []
    for d in docs:
        lines.append(f"- [{d['id']}] {d.get('title','')} ({d.get('year','?')}, {d.get('venue','')})")
        if d.get("abstract"):
            lines.append(f"  Abstract: {str(d['abstract'])[:300]}")
    return "\n".join(lines) if lines else "(no evidence retrieved)"


# ---------------------------------------------------------------------------
# LLM call (with dry-run stubs)
# ---------------------------------------------------------------------------

def llm_call(prompt: str, model: str, dry_run: bool, *, temperature: float = 0.5,
             max_tokens: int = 4096, role: str = "") -> str:
    if dry_run:
        return _dry_stub(role)
    return call_llm(prompt, model=model, temperature=temperature, max_tokens=max_tokens)


def _dry_stub(role: str) -> str:
    if role == "generator":
        return json.dumps({
            "hypotheses": [{
                "id": "H1",
                "main_hypothesis": "[DRY-RUN] TSCT-RIM balance drives QY.",
                "mechanisms": [
                    {
                        "id": f"M{i}",
                        "title": f"[DRY-RUN] Mechanism {i}",
                        "text": "Placeholder mechanism text [Main Effect: k_r enhancement]",
                        "high_qy": "Placeholder high-QY interpretation.",
                        "low_qy": "Placeholder low-QY interpretation.",
                        "historical_context": {"references": ["DRY-RUN ref"], "bridge": "Placeholder bridge."},
                        "evidence_ids": ["crossref:10.1039/d1sc05426k"],
                        "speculative": False,
                    } for i in range(1, 6)
                ],
            }]
        }, ensure_ascii=False)
    if role in {"judge_a", "judge_b"}:
        return json.dumps({"issues": [
            {"target": "M2", "severity": "med", "comment": "[DRY-RUN] missing citation"},
        ]}, ensure_ascii=False)
    if role == "rag_judge":
        return json.dumps({"corrections": [
            {"mechanism_id": "M2", "action": "add_citation",
             "new_text": "", "evidence_ids": ["crossref:10.1021/acsmacrolett.3c00549.s001"]},
        ]}, ensure_ascii=False)
    if role == "finalize":
        return json.dumps({
            "final_hypotheses": [{
                "id": "H1",
                "main_hypothesis": "[DRY-RUN FINAL] TSCT-RIM balance drives QY.",
                "mechanisms": [
                    {
                        "id": f"M{i}",
                        "title": f"[DRY-RUN] Mechanism {i}",
                        "text": "Finalized placeholder.",
                        "high_qy": "Finalized high.",
                        "low_qy": "Finalized low.",
                        "historical_context": {"references": ["DRY"], "bridge": ""},
                        "evidence_ids": ["crossref:10.1039/d1sc05426k"],
                        "speculative": False,
                    } for i in range(1, 6)
                ],
            }]
        }, ensure_ascii=False)
    return "{}"


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def stage_generator(cfg: RunConfig, prompt_md: str, evidence_md: str) -> dict:
    prompt = (
        prompt_md
        + "\n\n## Retrieved Evidence (RAG)\n" + evidence_md
        + "\n\n## Output Schema\nReturn JSON ONLY (no prose, no markdown fence):\n"
        + GENERATOR_SCHEMA
    )
    model = cfg.models["generator"]
    logger.info("[01_generator] calling %s ...", model)
    text = llm_call(prompt, model, cfg.dry_run, temperature=0.7, role="generator")
    parsed = try_parse_json(text) or {"raw": text}
    out = {"stage": "generator", "model": model, "raw": text, "parsed": parsed}
    (cfg.out_dir / "01_generator.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def stage_judge(cfg: RunConfig, gen: dict, role: str) -> dict:
    model_key = "judge_a" if role == "A" else "judge_b"
    model = cfg.models[model_key]
    prompt = (
        f"You are Judge {role}. Review the generator output for weak claims, "
        "missing citations, logical gaps, or over-confident statements. "
        "Be specific and cite mechanism ids.\n\n"
        f"## Generator output\n```json\n"
        f"{json.dumps(gen.get('parsed', gen), indent=2, ensure_ascii=False)}\n```\n\n"
        f"## Output Schema\nReturn JSON ONLY:\n{JUDGE_SCHEMA}"
    )
    logger.info("[%s_judge_%s] calling %s ...",
                "02" if role == "A" else "03", role.lower(), model)
    text = llm_call(prompt, model, cfg.dry_run, temperature=0.3,
                    max_tokens=2048, role=f"judge_{role.lower()}")
    parsed = try_parse_json(text) or {"raw": text}
    out = {"stage": f"judge_{role.lower()}", "model": model, "raw": text, "parsed": parsed}
    fname = "02_judge_a.json" if role == "A" else "03_judge_b.json"
    (cfg.out_dir / fname).write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def stage_rag_judge(cfg: RunConfig, gen: dict, judges: list[dict], evidence_md: str) -> dict:
    model = cfg.models["judge_a"]
    prompt = (
        "You are a fact-checker. Given the generator's hypotheses+mechanisms, the issues "
        "from two judges, and the retrieved evidence, output concrete corrections.\n\n"
        f"## Generator\n```json\n{json.dumps(gen.get('parsed', gen), indent=2, ensure_ascii=False)}\n```\n\n"
        f"## Judge A issues\n```json\n{json.dumps(judges[0].get('parsed', {}), indent=2, ensure_ascii=False)}\n```\n\n"
        f"## Judge B issues\n```json\n{json.dumps(judges[1].get('parsed', {}), indent=2, ensure_ascii=False)}\n```\n\n"
        f"## Evidence\n{evidence_md}\n\n"
        f"## Output Schema\nReturn JSON ONLY:\n{CORRECTIONS_SCHEMA}"
    )
    logger.info("[05_rag_judge] calling %s ...", model)
    text = llm_call(prompt, model, cfg.dry_run, temperature=0.3,
                    max_tokens=2048, role="rag_judge")
    parsed = try_parse_json(text) or {"raw": text}
    out = {"stage": "rag_judge", "model": model, "raw": text, "parsed": parsed}
    (cfg.out_dir / "05_rag_judge.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def stage_finalize(cfg: RunConfig, gen: dict, corrections: dict) -> dict:
    model = cfg.models["generator"]
    prompt = (
        "Apply the corrections to the generator output. Enforce schema: "
        "1-2 hypotheses, each with exactly 5 mechanisms. Each mechanism must reference "
        "≥1 feature label and include high_qy / low_qy / historical_context / evidence_ids.\n\n"
        f"## Original generator\n```json\n{json.dumps(gen.get('parsed', gen), indent=2, ensure_ascii=False)}\n```\n\n"
        f"## Corrections\n```json\n{json.dumps(corrections.get('parsed', {}), indent=2, ensure_ascii=False)}\n```\n\n"
        f"## Output Schema\nReturn JSON ONLY:\n{FINAL_SCHEMA}"
    )
    logger.info("[14_final_normalized] calling %s ...", model)
    text = llm_call(prompt, model, cfg.dry_run, temperature=0.3,
                    max_tokens=4096, role="finalize")
    parsed = try_parse_json(text) or {"raw": text}
    out = {"stage": "final", "model": model, "raw": text, "parsed": parsed}
    (cfg.out_dir / "14_final_normalized.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def render_markdown(cfg: RunConfig, final: dict, docs: list[dict]) -> str:
    parsed = final.get("parsed") or {}
    hyps = parsed.get("final_hypotheses") or parsed.get("hypotheses") or []
    lines: list[str] = []
    lines.append(f"# {cfg.target} Mechanism Council Report (API-demo)\n")
    lines.append("## Overview")
    lines.append(f"- Generator : {cfg.models['generator']} (OpenAI)")
    lines.append(f"- Judge A   : {cfg.models['judge_a']} (Anthropic)")
    lines.append(f"- Judge B   : {cfg.models['judge_b']} (Google)")
    lines.append(f"- RAG mode  : {'MOCK' if cfg.mock_rag else 'REAL (Semantic Scholar + Crossref)'}")
    lines.append(f"- Hypotheses: {len(hyps)}")
    lines.append(f"- RAG docs  : {len(docs)}\n")

    for h in hyps:
        lines.append(f"## {h.get('id','H?')} — Main Hypothesis")
        lines.append(h.get("main_hypothesis", "") + "\n")
        for m in h.get("mechanisms", []):
            lines.append(f"### {m.get('id','M?')} {m.get('title','')}")
            lines.append(m.get("text", "") + "\n")
            lines.append(f"- High {cfg.target}: {m.get('high_qy','')}")
            lines.append(f"- Low {cfg.target}: {m.get('low_qy','')}")
            ev = m.get("evidence_ids") or []
            if ev:
                lines.append(f"- Evidence: {', '.join(ev)}")
            hc = m.get("historical_context") or {}
            refs = hc.get("references") or []
            if refs:
                lines.append(f"- Historical: {', '.join(refs)}  — {hc.get('bridge','')}")
            lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _check_keys(models: dict[str, str], dry_run: bool) -> list[str]:
    if dry_run:
        return []
    missing: list[str] = []
    if not os.environ.get("OPENAI_API_KEY"):
        missing.append(f"OPENAI_API_KEY  (generator: {models['generator']})")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        missing.append(f"ANTHROPIC_API_KEY  (judge_a: {models['judge_a']})")
    if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        missing.append(f"GOOGLE_API_KEY|GEMINI_API_KEY  (judge_b: {models['judge_b']})")
    return missing


def _resolve_prompt_path(target: str, override: str | None) -> Path:
    if override:
        return Path(override)
    if target.upper() == "QY":
        return PROMPTS_DIR / "importance_mechanism_prompt.md"
    return PROMPTS_DIR / f"importance_mechanism_prompt_{target.lower()}.md"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="polycouncil-api-demo",
        description="API-only Council demo (3-vendor mixture, schema-compatible with council_runs/).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--target", default="QY", choices=["QY", "LEM", "LEX"])
    parser.add_argument("--prompt-md", default=None,
                        help="Override prompt md path (default: <PROMPTS_DIR>/importance_mechanism_prompt[_<target>].md)")
    parser.add_argument("--mock-rag", action="store_true",
                        help="Use built-in mock docs instead of real Semantic Scholar/Crossref")
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip all LLM calls; emit schema-valid placeholders. Useful for plumbing tests.")
    parser.add_argument("--model-generator", default=DEFAULT_MODELS["generator"])
    parser.add_argument("--model-judge-a", default=DEFAULT_MODELS["judge_a"])
    parser.add_argument("--model-judge-b", default=DEFAULT_MODELS["judge_b"])
    parser.add_argument("--rag-query", default=None,
                        help="Override RAG query (default: target-dependent boilerplate)")
    parser.add_argument("--rag-k", type=int, default=10)
    parser.add_argument("--out", default=None,
                        help="Output directory (default: <RUNS_DIR>/api_demo_<ts>)")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    prompt_path = _resolve_prompt_path(args.target, args.prompt_md)
    if not prompt_path.exists():
        logger.error("Prompt md not found: %s", prompt_path)
        return 2

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else RUNS_DIR / f"api_demo_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rag_query = args.rag_query or (
        f"polymer photoluminescence {args.target} through-space charge transfer "
        f"carbonyl aromatic donor restricted intramolecular motion"
    )

    cfg = RunConfig(
        target=args.target,
        prompt_path=prompt_path,
        out_dir=out_dir,
        models={
            "generator": args.model_generator,
            "judge_a": args.model_judge_a,
            "judge_b": args.model_judge_b,
        },
        mock_rag=args.mock_rag,
        dry_run=args.dry_run,
        rag_query=rag_query,
        rag_k=args.rag_k,
    )

    logger.info("=" * 60)
    logger.info("API-only Council Demo")
    logger.info("  Target    : %s", cfg.target)
    logger.info("  Prompt    : %s", cfg.prompt_path)
    logger.info("  Out       : %s", cfg.out_dir)
    logger.info("  Generator : %s (OpenAI)", cfg.models["generator"])
    logger.info("  Judge A   : %s (Anthropic)", cfg.models["judge_a"])
    logger.info("  Judge B   : %s (Google)", cfg.models["judge_b"])
    logger.info("  RAG mode  : %s", "MOCK" if cfg.mock_rag else "REAL")
    logger.info("  Dry-run   : %s", cfg.dry_run)
    logger.info("=" * 60)

    missing = _check_keys(cfg.models, cfg.dry_run)
    if missing:
        logger.error("Missing env vars:")
        for m in missing:
            logger.error("  - %s", m)
        logger.error("Hint: rerun with --dry-run to test plumbing without API keys.")
        return 1

    prompt_md = prompt_path.read_text(encoding="utf-8")

    logger.info("[00_evidence] RAG retrieval — query=%r", cfg.rag_query)
    t0 = time.time()
    fetcher: Callable[[str, int], list[dict]] = fetch_rag_mock if cfg.mock_rag else fetch_rag_real
    docs = fetcher(cfg.rag_query, cfg.rag_k)
    (cfg.out_dir / "00_evidence.json").write_text(
        json.dumps(docs, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("  retrieved %d docs in %.1fs", len(docs), time.time() - t0)
    evidence_md = format_evidence(docs)

    t0 = time.time()
    gen = stage_generator(cfg, prompt_md, evidence_md)
    logger.info("  generator done in %.1fs", time.time() - t0)

    t0 = time.time()
    jA = stage_judge(cfg, gen, role="A")
    logger.info("  judge_a done in %.1fs", time.time() - t0)

    t0 = time.time()
    jB = stage_judge(cfg, gen, role="B")
    logger.info("  judge_b done in %.1fs", time.time() - t0)

    t0 = time.time()
    rj = stage_rag_judge(cfg, gen, [jA, jB], evidence_md)
    logger.info("  rag_judge done in %.1fs", time.time() - t0)

    t0 = time.time()
    final = stage_finalize(cfg, gen, rj)
    logger.info("  finalize done in %.1fs", time.time() - t0)

    md_path = cfg.out_dir / "polycouncil_report.md"
    md_path.write_text(render_markdown(cfg, final, docs), encoding="utf-8")

    (cfg.out_dir / "99_log_snapshot.json").write_text(json.dumps({
        "timestamp": ts,
        "config": {
            "target": cfg.target,
            "models": cfg.models,
            "mock_rag": cfg.mock_rag,
            "dry_run": cfg.dry_run,
            "rag_query": cfg.rag_query,
            "rag_k": cfg.rag_k,
        },
        "stages": ["00_evidence", "01_generator", "02_judge_a", "03_judge_b",
                   "05_rag_judge", "14_final_normalized"],
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("=" * 60)
    logger.info("Done. Outputs in: %s", cfg.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
