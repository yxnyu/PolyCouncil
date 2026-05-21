"""polycouncil — Multi-LLM council pipeline for polymer mechanism reasoning.

Public path constants resolved relative to the installed package location.
Importing this module is side-effect free (no directory creation).
"""
from __future__ import annotations

from pathlib import Path

__version__ = "0.1.0"

PACKAGE_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = PACKAGE_DIR.parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
IMPORTANCE_DATA_DIR: Path = DATA_DIR / "importance"
PROMPTS_DIR: Path = PROJECT_ROOT / "prompts"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
RUNS_DIR: Path = OUTPUTS_DIR / "council_runs"
EXPERIMENTS_DIR: Path = OUTPUTS_DIR / "experiments"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"

__all__ = [
    "__version__",
    "PACKAGE_DIR",
    "PROJECT_ROOT",
    "DATA_DIR",
    "IMPORTANCE_DATA_DIR",
    "PROMPTS_DIR",
    "DOCS_DIR",
    "OUTPUTS_DIR",
    "RUNS_DIR",
    "EXPERIMENTS_DIR",
    "FIGURES_DIR",
]
