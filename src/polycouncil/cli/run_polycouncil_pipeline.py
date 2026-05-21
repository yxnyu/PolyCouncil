#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # cli → polycouncil → src → project root
DATA_DIR = ROOT / "data"
IMPORTANCE_DATA_DIR = DATA_DIR / "importance"
PROMPTS_DIR = ROOT / "prompts"
OUTPUTS_DIR = ROOT / "outputs"
RUNS_DIR = OUTPUTS_DIR / "council_runs"

TARGET_CONFIG = {
    "qy": {
        "slug": "qy",
        "label": "QY",
        "default_query": "QY local patterns from Initiator Percentage and Initiator+anhydride+epoxy endgroup",
        "target_col_candidates": ["QY"],
    },
    "lex": {
        "slug": "lex",
        "label": "λex",
        "default_query": "λex local patterns from Initiator Percentage and Initiator+anhydride+epoxy endgroup",
        "target_col_candidates": ["λex", "lex", "Lambda_ex"],
    },
    "lem": {
        "slug": "lem",
        "label": "λem",
        "default_query": "λem local patterns from Initiator Percentage and Initiator+anhydride+epoxy endgroup",
        "target_col_candidates": ["λem", "lem", "Lambda_em"],
    },
}


def run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def ensure_cmd(name: str) -> None:
    if shutil.which(name) is None:
        raise SystemExit(f"Missing command: {name}. Please install or add to PATH.")


def first_existing_col(csv_path: Path, candidates: list[str]) -> str:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
    for c in candidates:
        if c in header:
            return c
    raise SystemExit(f"None of {candidates} found in {csv_path}.")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="One-click target-aware council pipeline runner.")
    ap.add_argument("--target", choices=["qy", "lex", "lem"], default="qy")
    ap.add_argument("--mode", choices=["easy", "hard"], default="hard")
    ap.add_argument("--query", default=None, help="RAG query. If omitted, uses a target-specific default.")
    ap.add_argument("--retrain-importance", action="store_true", help="Retrain XGB importance and regenerate mapped CSV before council.")
    ap.add_argument(
        "--retrain-importance-method",
        choices=["gain", "hybrid"],
        default="gain",
        help="Importance mode used when --retrain-importance is enabled.",
    )
    ap.add_argument(
        "--hybrid-shap-percent",
        type=float,
        default=50.0,
        help="When retrain method is hybrid: SHAP percentage (0-100). Tree gain uses the remaining percentage.",
    )
    ap.add_argument("--rules-file", default=None, help="Prompt markdown path. If omitted, uses a target-specific default.")
    ap.add_argument("--rules-col", default="rule")
    ap.add_argument("--mapped-csv", default=None, help="Mapped CSV path. If omitted, uses target-specific mapped CSV.")
    ap.add_argument("--importance-csv", default=None, help="Importance CSV used to generate prompt. If omitted, uses target-specific mapped CSV.")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--out-log", default=None, help="Council log path. If omitted, uses target-specific default in council_runs.")
    ap.add_argument("--out-final", default=None, help="Final JSON path. If omitted, uses target-specific default in council_runs.")
    ap.add_argument("--report", default=None, help="Report markdown path. If omitted, uses target-specific default in council_runs.")
    ap.add_argument("--model-generator", default="gemini-3-pro-preview")
    ap.add_argument("--model-judge-a", default="gpt-5.2")
    ap.add_argument("--model-judge-b", default="claude-sonnet-4.5")
    ap.add_argument("--model-rag-judge", default="gpt-5.2")
    ap.add_argument(
        "--historical-alignment-weight",
        type=float,
        default=0.25,
        help="Boost factor for adopting hypotheses that align with historical phenomena and have explicit bridge evidence.",
    )
    ap.add_argument("--disable-rag", action="store_true")
    ap.add_argument("--disable-serper", action="store_true")
    ap.add_argument("--disable-lens", action="store_true")
    ap.add_argument("--regen-prompt", dest="regen_prompt", action="store_true")
    ap.add_argument("--no-regen-prompt", dest="regen_prompt", action="store_false")
    ap.set_defaults(regen_prompt=True)
    ap.add_argument("--copilot-allow-all", dest="copilot_allow_all", action="store_true")
    ap.add_argument("--no-copilot-allow-all", dest="copilot_allow_all", action="store_false")
    ap.set_defaults(copilot_allow_all=True)
    ap.add_argument("--polish-report", dest="polish_report", action="store_true", help="Run a final LLM polishing step on report markdown.")
    ap.add_argument("--no-polish-report", dest="polish_report", action="store_false")
    ap.set_defaults(polish_report=True)
    ap.add_argument("--model-polisher", default="gpt-5.2", help="Model used by final report polisher.")

    # --- Council v2 flags (passed through to llm_council_rag.py) ---
    ap.add_argument("--enable-debate", action="store_true", help="Enable judge debate round.")
    ap.add_argument("--num-generator-samples", type=int, default=1, help="Self-consistency: run generator N times.")
    ap.add_argument("--enable-hyde", action="store_true", help="Use HyDE query expansion for RAG.")
    ap.add_argument("--enable-domain-filter", action="store_true", help="Filter off-topic literature.")
    ap.add_argument("--enable-semantic-dedup", action="store_true", help="TF-IDF semantic dedup of evidence.")
    ap.add_argument("--enable-reranking", action="store_true", help="LLM-based evidence reranking.")
    ap.add_argument("--enable-evidence-summary", action="store_true", help="LLM evidence summarization.")
    ap.add_argument("--enable-smart-round2", action="store_true", help="LLM-refined Round 2/3 queries.")
    ap.add_argument("--enable-info-synthesis", action="store_true", help="Structured judge info synthesis.")
    ap.add_argument("--rag-enhanced", action="store_true", help="Enable all RAG improvements at once.")
    ap.add_argument("--use-api", action="store_true",
                    help="Use direct API calls (openai/anthropic/google SDK) instead of copilot CLI.")
    return ap.parse_args()


def _strip_json_fences(text: str) -> str:
    """Remove markdown ```json ... ``` fences from a string."""
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def _fix_json_escapes(text: str) -> str:
    """Fix invalid JSON escape sequences produced by LLMs (e.g. LaTeX \\pi).

    Strategy: protect already-valid ``\\\\`` pairs with a placeholder,
    fix remaining lone ``\\X`` (invalid), then restore the placeholder.
    """
    import re
    _PH = "\x00__DBLBACK__\x00"
    # 1) protect valid \\\\ pairs
    t = text.replace("\\\\", _PH)
    # 2) fix remaining invalid \\X (X not a valid JSON escape char)
    t = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', t)
    # 3) restore valid \\\\ pairs
    t = t.replace(_PH, "\\\\")
    return t


def extract_final(log_path: Path, final_path: Path) -> dict:
    log = json.loads(log_path.read_text())
    final = log.get("final")
    if isinstance(final, str):
        cleaned = _fix_json_escapes(_strip_json_fences(final))
        try:
            final = json.loads(cleaned)
        except Exception as err:
            raise SystemExit("Unable to parse final JSON from log.") from err
    if not isinstance(final, dict):
        raise SystemExit("Missing final JSON object in log.")
    final_path.write_text(json.dumps(final, ensure_ascii=False, indent=2))
    return final


def update_log_final(log_path: Path, final: dict) -> None:
    log = json.loads(log_path.read_text())
    log["final"] = final
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2))


def main() -> int:
    args = parse_args()

    ensure_cmd("copilot")
    if args.retrain_importance_method == "hybrid" and not (0.0 <= args.hybrid_shap_percent <= 100.0):
        raise SystemExit("--hybrid-shap-percent must be between 0 and 100.")
    if args.historical_alignment_weight < 0:
        raise SystemExit("--historical-alignment-weight must be >= 0.")

    cfg = TARGET_CONFIG[args.target]
    target_slug = cfg["slug"]
    target_label = cfg["label"]
    query = args.query or cfg["default_query"]
    rules_file = args.rules_file or (
        "prompts/importance_mechanism_prompt.md" if target_slug == "qy"
        else f"prompts/importance_mechanism_prompt_{target_slug}.md"
    )
    importance_csv = args.importance_csv or f"data/importance/xgb_{target_slug}_feature_importance_mapped.csv"
    mapped_csv = args.mapped_csv or f"data/importance/xgb_{target_slug}_feature_importance_mapped.csv"
    out_log_arg = args.out_log or f"outputs/council_runs/{target_slug}_council.json"
    out_final_arg = args.out_final or f"outputs/council_runs/{target_slug}_council_final.json"
    report_arg = args.report or f"outputs/council_runs/{target_slug}_council_report.md"

    out_log = ROOT / out_log_arg
    out_final = ROOT / out_final_arg
    report_path = ROOT / report_arg
    rules_file_path = ROOT / rules_file
    importance_csv_path = ROOT / importance_csv
    mapped_csv_path = ROOT / mapped_csv
    train_data_path = DATA_DIR / "merged_final.csv"
    target_col = first_existing_col(train_data_path, cfg["target_col_candidates"])

    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_final.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rules_file_path.parent.mkdir(parents=True, exist_ok=True)
    importance_csv_path.parent.mkdir(parents=True, exist_ok=True)
    mapped_csv_path.parent.mkdir(parents=True, exist_ok=True)

    if args.retrain_importance:
        retrain_cmd = [
            sys.executable, "-m", "polycouncil.importance.train_xgb_importance",
            "--data", str(train_data_path),
            "--importance-method", args.retrain_importance_method,
        ]
        if args.retrain_importance_method == "hybrid":
            retrain_cmd += ["--hybrid-shap-weight", str(args.hybrid_shap_percent / 100.0)]
        run(retrain_cmd)

        run(
            [
                sys.executable, "-m", "polycouncil.importance.map_xgb_importance_to_substructures",
                "--data", str(train_data_path),
                "--importance", str(IMPORTANCE_DATA_DIR / f"xgb_{target_slug}_feature_importance.csv"),
                "--target-col", target_col,
                "--out-dir", str(IMPORTANCE_DATA_DIR),
            ]
        )
        generated_mapped = IMPORTANCE_DATA_DIR / f"xgb_{target_slug}_feature_importance_mapped.csv"
        if generated_mapped != importance_csv_path:
            shutil.copyfile(generated_mapped, importance_csv_path)
        if generated_mapped != mapped_csv_path:
            shutil.copyfile(generated_mapped, mapped_csv_path)

    if args.regen_prompt:
        run(
            [
                sys.executable, "-m", "polycouncil.importance.generate_importance_mechanism_md",
                "--importance",
                str(importance_csv_path),
                "--target",
                target_label,
                "--top-k",
                str(args.top_k),
                "--out-md",
                str(rules_file_path),
            ]
        )

    council_cmd = [
        sys.executable, "-m", "polycouncil.core.llm_council_rag",
        "--rules-file",
        str(rules_file_path),
        "--rules-col",
        args.rules_col,
        "--query",
        query,
        "--target-label",
        target_label,
        "--num-hypotheses",
        "2",
        "--num-novel",
        "1",
        "--model-generator",
        args.model_generator,
        "--model-judge-a",
        args.model_judge_a,
        "--model-judge-b",
        args.model_judge_b,
        "--model-rag-judge",
        args.model_rag_judge,
        "--historical-alignment-weight",
        str(args.historical_alignment_weight),
        "--mode",
        args.mode,
        "--out",
        str(out_log),
    ]
    # Bug 8 fix: pass prior hypotheses if a previous final JSON exists
    if out_final.exists():
        council_cmd += ["--prior-hypotheses", str(out_final)]
    if args.disable_rag:
        council_cmd.append("--disable-rag")
    if args.disable_serper:
        council_cmd.append("--disable-serper")
    if args.disable_lens:
        council_cmd.append("--disable-lens")
    if args.copilot_allow_all:
        council_cmd.append("--copilot-allow-all")

    # Council v2 flags
    if args.rag_enhanced:
        council_cmd.append("--rag-enhanced")
    if args.enable_debate:
        council_cmd.append("--enable-debate")
    if args.num_generator_samples > 1:
        council_cmd += ["--num-generator-samples", str(args.num_generator_samples)]
    if args.enable_hyde:
        council_cmd.append("--enable-hyde")
    if args.enable_domain_filter:
        council_cmd.append("--enable-domain-filter")
    if args.enable_semantic_dedup:
        council_cmd.append("--enable-semantic-dedup")
    if args.enable_reranking:
        council_cmd.append("--enable-reranking")
    if args.enable_evidence_summary:
        council_cmd.append("--enable-evidence-summary")
    if args.enable_smart_round2:
        council_cmd.append("--enable-smart-round2")
    if args.enable_info_synthesis:
        council_cmd.append("--enable-info-synthesis")
    if args.use_api:
        council_cmd.append("--use-api")

    run(council_cmd)

    extract_final(out_log, out_final)

    run(
        [
            sys.executable, "-m", "polycouncil.postprocess.postprocess_council_output",
            "--json",
            str(out_final),
            "--mapped",
            str(mapped_csv_path),
            "--about-label",
            target_label,
            "--merge-about-qy",
            "all",
        ]
    )

    updated_final = json.loads(out_final.read_text())
    update_log_final(out_log, updated_final)

    run(
        [
            sys.executable, "-m", "polycouncil.postprocess.generate_polycouncil_report",
            "--json",
            str(out_final),
            "--out",
            str(report_path),
            "--target-label",
            target_label,
        ]
    )

    if args.polish_report:
        raw_report_path = report_path.with_name(report_path.stem + "_raw.md")
        reduced_report_path = report_path.with_name(report_path.stem + "_reduced.md")
        shutil.copyfile(report_path, raw_report_path)
        polish_cmd = [
            sys.executable, "-m", "polycouncil.postprocess.polish_council_report",
            "--in",
            str(raw_report_path),
            "--out",
            str(report_path),
            "--target-label",
            target_label,
            "--model",
            args.model_polisher,
            "--keep-raw-copy",
            str(reduced_report_path),
        ]
        if args.copilot_allow_all:
            polish_cmd.append("--copilot-allow-all")
        if args.use_api:
            polish_cmd.append("--use-api")
        run(polish_cmd)

    print("OK: pipeline complete")
    print(f"- Target: {args.target} ({target_label}), enrichment_col={target_col}")
    print(f"- Log: {out_log}")
    print(f"- Final: {out_final}")
    print(f"- Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
