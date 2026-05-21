# PolyCouncil

PolyCouncil is a Python toolkit for mechanism analysis of nontraditional fluorescent polymers. It combines XGBoost feature importance, substructure mapping, literature retrieval, and multi-model review to analyze quantum yield, excitation wavelength, and emission wavelength.

## Features

- Train XGBoost models and export feature importance
- Map molecular fingerprint bits to readable substructures
- Generate mechanism-analysis prompts for LLMs
- Run multi-model review and export JSON, Markdown, or PDF reports
- Create feature-importance figures for papers

## Install

```bash
cd polycouncil
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Optional extras:

```bash
pip install -e ".[llm]"   # LLM backends
pip install -e ".[ml]"    # training and substructure mapping
pip install -e ".[viz]"   # figures and PDF output
pip install -e ".[dev]"   # tests
```

## Quick Check

```bash
polycouncil-api-demo --target QY --mock-rag --dry-run
pytest
```

## Commands

| Command | Purpose |
| --- | --- |
| `polycouncil-api-demo` | Run a lightweight demo |
| `polycouncil-council` | Run the full review pipeline |
| `polycouncil-train` | Train XGBoost models |
| `polycouncil-map` | Map fingerprint bits to substructures |
| `polycouncil-gen-prompt` | Generate mechanism-analysis prompts |
| `polycouncil-report` | Convert result JSON to a report |
| `polycouncil-md2pdf` | Convert Markdown to PDF |

## LLM Backend

Copilot mode is the default path and does not need LLM API keys:

```bash
polycouncil-council --target qy --copilot-allow-all
```

Use API keys only if you want direct SDK calls:

```bash
export OPENAI_API_KEY=<your-openai-key>
export ANTHROPIC_API_KEY=<your-anthropic-key>
export GOOGLE_API_KEY=<your-google-key>

polycouncil-council --target qy --use-api
```

Optional retrieval keys:

```bash
export SEMANTIC_SCHOLAR_API_KEY=<your-semantic-scholar-key>
export SERPER_API_KEY=<your-serper-key>
export LENS_API_KEY=<your-lens-key>
```

## Codex Skill

This repo includes a Codex skill with the PolyCouncil workflow markdown:

```bash
mkdir -p ~/.codex/skills
cp -R skills/polycouncil ~/.codex/skills/
```

Then ask Codex to use `$polycouncil` for PolyCouncil mechanism work.

## Layout

```text
src/polycouncil/core/          multi-model review and retrieval
src/polycouncil/importance/    XGBoost and substructure mapping
src/polycouncil/postprocess/   cleanup and report generation
src/polycouncil/figures/       plotting scripts
src/polycouncil/cli/           command-line entry points
data/                          sample data and importance results
prompts/                       prompt templates
skills/polycouncil/             optional Codex skill
tests/                         smoke tests
```

`outputs/` stores runtime outputs and is ignored by git.

## Test

```bash
pip install -e ".[dev]"
pytest
```

## Citation

If you use PolyCouncil in your research, please cite it via the metadata in
[`CITATION.cff`](CITATION.cff) (GitHub renders this as a "Cite this repository"
button in the right-hand sidebar and generates BibTeX or APA on demand). For
direct BibTeX use:

```bibtex
@software{xu2026polycouncil,
  author       = {Xu, Yuzhi},
  title        = {{PolyCouncil}: Multi-{LLM} council pipeline for non-traditional
                  fluorescent polymer mechanism reasoning},
  year         = {2026},
  url          = {https://github.com/yxnyu/polycouncil},
  version      = {0.1.0},
  license      = {MIT},
}
```

A peer-reviewed paper describing the methodology is in preparation.

## License

MIT
