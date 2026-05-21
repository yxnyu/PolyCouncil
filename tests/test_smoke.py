"""Smoke tests: package importable, paths resolvable, CLIs runnable in --help mode."""
from __future__ import annotations

import subprocess
import sys

import pytest

# ---------------------------------------------------------------------------
# Package import + path constants
# ---------------------------------------------------------------------------

def test_package_importable():
    import polycouncil
    assert polycouncil.__version__ == "0.1.0"


def test_path_constants_resolve():
    from polycouncil import (
        DATA_DIR,
        IMPORTANCE_DATA_DIR,
        OUTPUTS_DIR,
        PROJECT_ROOT,
        PROMPTS_DIR,
        RUNS_DIR,
    )
    # All paths must point under PROJECT_ROOT
    assert DATA_DIR.parent == PROJECT_ROOT
    assert PROMPTS_DIR.parent == PROJECT_ROOT
    assert OUTPUTS_DIR.parent == PROJECT_ROOT
    assert RUNS_DIR.parent == OUTPUTS_DIR
    assert IMPORTANCE_DATA_DIR.parent == DATA_DIR


def test_data_files_present():
    """The repo ships sample importance CSVs + prompts; they must exist after restructure."""
    from polycouncil import DATA_DIR, IMPORTANCE_DATA_DIR, PROMPTS_DIR
    assert (DATA_DIR / "merged_final.csv").exists()
    assert (IMPORTANCE_DATA_DIR / "xgb_qy_feature_importance_mapped.csv").exists()
    assert (PROMPTS_DIR / "importance_mechanism_prompt.md").exists()


def test_core_call_llm_importable():
    from polycouncil.core import call_llm
    assert callable(call_llm)


# ---------------------------------------------------------------------------
# CLI entry points (via console_scripts after `pip install -e .`)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cmd", [
    "polycouncil-api-demo",
    "polycouncil-council",
])
def test_cli_entry_point_help(cmd: str):
    """Entry-point console_scripts must respond to --help."""
    result = subprocess.run([cmd, "--help"], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, f"{cmd} --help failed: {result.stderr}"
    assert "usage" in result.stdout.lower()


# ---------------------------------------------------------------------------
# Module-level execution (fallback for when console_scripts not installed)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("module", [
    "polycouncil.cli.run_council_api_demo",
    "polycouncil.cli.run_polycouncil_pipeline",
])
def test_module_run_help(module: str):
    """`python -m polycouncil.cli.xxx --help` must work."""
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, f"-m {module} --help failed: {result.stderr}"


def test_api_demo_dry_run(tmp_path):
    """Full pipeline plumbing test via --mock-rag --dry-run (no API key needed)."""
    out_dir = tmp_path / "demo_out"
    result = subprocess.run(
        [sys.executable, "-m", "polycouncil.cli.run_council_api_demo",
         "--target", "QY", "--mock-rag", "--dry-run",
         "--out", str(out_dir)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"dry-run failed: {result.stderr}"
    # All 6 stage files + report must be produced
    expected = [
        "00_evidence.json", "01_generator.json",
        "02_judge_a.json", "03_judge_b.json",
        "05_rag_judge.json", "14_final_normalized.json",
        "polycouncil_report.md",
    ]
    for fname in expected:
        assert (out_dir / fname).exists(), f"missing output: {fname}"
