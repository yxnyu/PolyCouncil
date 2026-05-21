---
name: polycouncil
description: Use PolyCouncil domain workflow for nontraditional fluorescent polymer mechanism analysis, including ML interpretability to LLM council reasoning, RAG evidence, target-aware mechanism constraints for QY, λex, and λem, report generation, and validation. Use when the user asks for PolyCouncil, polymer photoluminescence council analysis, or mechanism reasoning from XGBoost and substructure evidence.
---
# Polymer Photoluminescence Prediction Pipeline — End-to-End Summary

## 1. System Goal

Provide **interpretable mechanistic predictions** of three photophysical properties for **non-traditional fluorescent polymers** (no classical chromophore; emission arises from through-space charge transfer, TSCT):

| Target | Physical meaning | Core causal chain |
|--------|------------------|-------------------|
| **QY** (quantum yield) | Emission efficiency (brightness) | k_r vs k_nr competition -> radiative vs non-radiative rates |
| **λex** (excitation wavelength) | Absorption-spectrum peak position | Continuous selective excitation across geometric sub-populations |
| **λem** (emission wavelength) | Emission color | TSCT-state energy-level depth modulation |

---

## 2. End-to-End Workflow (6 Stages)

```
┌─────────────────────────────────────────────────────────┐
│  STAGE 0: Data preparation & interpretability analysis  │
│  ┌───────────┐    ┌──────────────┐    ┌───────────────┐ │
│  │ SMILES    │───▶│ Morgan FP    │───▶│ XGBoost      │ │
│  │ + Init%   │    │ (r=2, 2048b) │    │ regression   │ │
│  │ + targets │    └──────────────┘    └──────┬────────┘ │
│  └───────────┘                               │          │
│         ┌────────────────────────────────────┘          │
│         ▼                                               │
│  ┌──────────────┐    ┌─────────────────┐                │
│  │ Feature Gain │───▶│ Bit -> substructure mapping │    │
│  │ + SHAP ranking│   │ + functional-group classes  │    │
│  └──────────────┘    └────────┬────────┘                │
│                               ▼                         │
│                   importance_mechanism_prompt.md         │
│                   (Top-K structural-feature rule table)  │
└─────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 1: RAG literature retrieval (3 iterative rounds) │
│                                                         │
│  Semantic Scholar + CrossRef + Serper/Lens               │
│       │                                                 │
│       ├── HyDE query expansion (optional)                │
│       ├── Domain filter (exclude biology / geophysics)   │
│       ├── Photophysical relevance scoring (TSCT/AIE/RIM) │
│       ├── Journal weighting (Nature/JACS x1.5)           │
│       └── Semantic deduplication + LLM re-ranking        │
│       ▼                                                 │
│  Each round: 8-12 highly relevant papers -> structured   │
│  evidence text                                           │
└─────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 2: LLM generator (hypothesis generation)         │
│                                                         │
│  Input: feature rule table + RAG evidence + terminology  │
│         constraints + forbidden-word blacklist           │
│  Output: 2 hypotheses x 8 sub-mechanisms                 │
│          each mechanism: text + high-end/low-end         │
│          explanation + literature citations              │
│          + historical_context (historical-framework      │
│          alignment)                                      │
└─────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 3: Dual judge review + debate                    │
│                                                         │
│  Judge A (GPT)  ──┬── 5-dimensional scoring             │
│  Judge B (Claude)─┘   (evidence / consistency /         │
│                       testability / novelty /           │
│                       chemical plausibility)            │
│                  ──── Improvement suggestions + alts    │
│                  ──── [optional] cross-judge debate     │
└─────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 4-5: RAG Judge (2 rounds of evidence + review)   │
│                                                         │
│  Round 2: target contested points -> precise retrieval  │
│           -> RAG Judge 1 review & correction            │
│  Round 3: further supplementation -> RAG Judge 2 final  │
│           calibration                                   │
│  Each round's input: all prior feedback + new evidence  │
└─────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 6: Final synthesis + quality guardrails          │
│                                                         │
│  The final generator synthesizes all feedback:          │
│  -> 2 final hypotheses x 8 mechanisms                   │
│     + 1 best hypothesis x 5 core mechanisms             │
│  -> Likelihood ranking (with historical-alignment       │
│     weight)                                             │
│                                                         │
│  Quality checks:                                        │
│  - Structural completeness (2H x 8M + summary 1H x 5M)  │
│  - Readability (>=80 chars/mechanism, >=3 sentences,    │
│    complete causal chain)                               │
│  - Citation traceability (drop hallucinated citations,  │
│    each paper <=2 times)                                │
│  - Forbidden-word scan (no pseudo-concepts such as      │
│    "reaction field" or "percolation")                   │
│  - On failure -> repair-and-rewrite loop (up to 2       │
│    rounds)                                              │
└─────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 7-9: Post-processing -> report generation ->     │
│             LLM polishing                               │
│                                                         │
│  7. Bit indices -> substructure labels (e.g., Bit 790   │
│     -> ester/carbonyl fragment CC(=O)OC)                │
│  8. JSON -> Markdown report (hypotheses / mechanisms /  │
│     evidence spec view)                                 │
│  9. LLM polishing (remove boilerplate sentences,        │
│     improve causal logic, preserve all structural       │
│     anchors)                                            │
│     -> final .md + .pdf output                          │
└─────────────────────────────────────────────────────────┘
```

---

## 3. Core Innovations

### 1. ML interpretability -> LLM mechanistic reasoning
Rather than using ML only for prediction, we feed **XGBoost feature importance + Morgan-FP substructure mapping** as a "structural-evidence rule table" to the LLM, so that the LLM, supported by the literature, generates **causal-chain mechanistic hypotheses**.

### 2. Multi-LLM council debate mechanism
- **Generator** (Gemini) proposes hypotheses
- **Dual judges** (GPT + Claude) perform cross-review
- **RAG judge** iteratively calibrates with new evidence
- 3 rounds of literature retrieval, 2 rounds of review, optional debate -> converge to the most robust mechanistic explanation

### 3. Target-aware terminology control
- QY: the causal chain must be k_r/k_nr competition, not a wavelength shift
- λem: the causal chain must be TSCT-state energy-level modulation
- λex: the causal chain must be selective excitation of geometric sub-populations
- A forbidden-word blacklist prevents the LLM from using physically unfounded "pseudo-concepts"

### 4. Citation-integrity guardrail
- All citation IDs must come from papers actually retrieved (no hallucinated citations)
- Each paper is cited at most 2 times (to encourage diversity)
- Mechanisms M2 and M5 are required to have >=2 citations (key mechanisms must be backed by the literature)

---

## 4. Key Findings for the Three Targets

### QY (quantum yield) -> "brightness knob"
**Core logic**: ester/carbonyl as electron acceptor + aromatic group as electron donor -> TSCT radiative rate k_r increases; hydrogen-bond network -> conformational rigidification -> non-radiative loss k_nr decreases.
- Main drivers: Bit 790 (ester/carbonyl, gain rank 1), Bit 125 (ether/alcohol), Bit 263 (aromatic)

### λex (excitation wavelength) -> "absorption-tuning knob"
**Core logic**: Init% (end-group density) + alkyl-chain rigidity -> continuous control of the geometric distribution of end-group/carbonyl close contacts -> different λex selectively excites different energy-level sub-populations.
- Main drivers: Bit 694 (alkyl chain, rank 1), Init% (rank 2), Bit 424 (phosphonium)

### λem (emission wavelength) -> "color knob"
**Core logic**: phosphonium end groups + aromatic fragments define the donor-acceptor coupling region -> Init% and the aromatic electronic character determine the TSCT-state energy-level depth -> directly mapped to the emission color.
- Main drivers: Bit 592 (sulfur-containing fragment, largest gain), Bit 694, Bit 424 (phosphonium)
