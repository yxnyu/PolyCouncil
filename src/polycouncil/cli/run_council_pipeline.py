#!/usr/bin/env python3
"""Semantic alias for ``polycouncil-council`` — invokes the same main()."""
from __future__ import annotations

from polycouncil.cli.run_polycouncil_pipeline import main

if __name__ == "__main__":
    raise SystemExit(main())
