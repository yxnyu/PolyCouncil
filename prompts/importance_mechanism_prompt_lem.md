# Mechanism Prompt (from Feature Importance)

**NOTE:** This table is auto-generated from the CSV below. It is **not** a hand-written example.

Target: **λem**
Source: `data/importance/xgb_lem_feature_importance_mapped.csv`

**Context:** Polymer photoluminescence prediction for photoconversion films.
Assume alternating epoxy/anhydride polyester backbones; mechanisms must be consistent with this system.

## LaTeX Table (Top Features)
```latex
\begin{tabular}{r l l}
\toprule
Rank & Feature (substructure) & Importance \\
\midrule
1 & Main-45 (Ester/Carbonyl) & 0.2118 \\
2 & Main-2742 (Alkyl/Chain) & 0.1395 \\
3 & Init-424 (P-Ph3/Phosphonium) & 0.1295 \\
4 & Init-2807 (Ammonium/Amine) & 0.1272 \\
5 & Main-32 (Ester/Carbonyl) & 0.1038 \\
6 & Main-3067 (Alkyl/Chain) & 0.0682 \\
7 & Main-2938 (Alkyl/Chain) & 0.0623 \\
8 & Main-1135 (Ester/Carbonyl) & 0.0525 \\
9 & Init-916 (P-Ph3/Phosphonium) & 0.0466 \\
10 & Main-3798 (Aromatic) & 0.0440 \\
11 & Init% (Numeric*) & 0.0146 \\
\bottomrule
\end{tabular}
```

## Feature Evidence (SMARTS + Enrichment + Co-occurrence)
| Rank | Feature | Gain(norm) | Example SMARTS | Presence | High λem | Low λem | Enrich log2 | Cluster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Main-45 (Ester/Carbonyl) | 0.2118 | [#6]-[#6]-[#16]-[#6]-[#6](=[#8])-[#8]-[#0] | 0.086 | 0.257 | 0.000 | inf | 2.0 |
| 2 | Main-2742 (Alkyl/Chain) | 0.1395 | [#6] | 0.236 | 0.200 | 0.143 | 0.485 | 7.0 |
| 3 | Init-424 (P-Ph3/Phosphonium) | 0.1295 | [#15+]-[#6]-[#6](-[#6])-[#8]-[#6] | 0.336 | 0.571 | 0.057 | 3.322 | 4.0 |
| 4 | Init-2807 (Ammonium/Amine) | 0.1272 | [#7+](-[#6])(-[#6])(-[#6])-[#6]-[#6](-[#6])-[#8]-[#6](=[#8])-[#6] | 0.107 | 0.086 | 0.086 | 0.000 | 9.0 |
| 5 | Main-32 (Ester/Carbonyl) | 0.1038 | [#8]-[#6]-[#6]-[#6]-[#8]-[#6](=[#8])-[#6] | 0.014 | 0.029 | 0.029 | 0.000 | 1.0 |
| 6 | Main-3067 (Alkyl/Chain) | 0.0682 | [#6] | 0.207 | 0.029 | 0.371 | -3.700 | 10.0 |
| 7 | Main-2938 (Alkyl/Chain) | 0.0623 | [#6]-[#6]-[#6]-[#6]-[#6] | 0.079 | 0.029 | 0.143 | -2.322 | 10.0 |
| 8 | Main-1135 (Ester/Carbonyl) | 0.0525 | [#8]-[#6](=[#8])-[#6]=[#6](-[#6])-[#6](=[#8])-[#8]-[#0] | 0.114 | 0.171 | 0.000 | inf | 7.0 |
| 9 | Init-916 (P-Ph3/Phosphonium) | 0.0466 | [#15+]-[#6]-[#6](-[#6])-[#8]-[#6](=[#8])-[#6](:[#6]):[#6] | 0.193 | 0.457 | 0.029 | 4.000 | 4.0 |
| 10 | Main-3798 (Aromatic) | 0.0440 | [#6]:[#6]:[#6] | 0.464 | 0.571 | 0.400 | 0.515 | 4.0 |
| 11 | Init% (Numeric*) | 0.0146 |  |  |  |  |  | nan |

Notes:
- Presence = fraction of samples containing the bit.
- High λem/Low λem ratios computed from target quantiles in the data.
- Enrich log2 > 0 indicates enrichment in High λem; < 0 indicates enrichment in Low λem.
- Cluster id groups bits that co-occur based on Jaccard similarity.
- * = forced inclusion. Initiator Percentage (%) original gain rank: 2.

## Co-occurrence Clusters (by Feature Label)
- Cluster 1: Main-32 (Ester/Carbonyl)
- Cluster 2: Main-45 (Ester/Carbonyl)
- Cluster 4: Init-424 (P-Ph3/Phosphonium), Init-916 (P-Ph3/Phosphonium), Main-3798 (Aromatic)
- Cluster 7: Main-2742 (Alkyl/Chain), Main-1135 (Ester/Carbonyl)
- Cluster 9: Init-2807 (Ammonium/Amine)
- Cluster 10: Main-3067 (Alkyl/Chain), Main-2938 (Alkyl/Chain)

## Constraints for Copilot
- You must only use the features listed in the table above. Do not invent new features.
- Output exactly **1 main hypothesis** and **5 supporting mechanisms**.
- Each mechanism must reference **one or more features** (by label).
- Explain **why** each feature could be important (connect to chemistry/physics).
- Mention that importance comes from **XGBoost gain** trained on `merged_final.csv` using:
  - `Initiator +anhydride+epoxy+[*]` Morgan fingerprint bits
  - `Initiator Percentage (%)` numeric input
- Importance values in the table are **normalized gain** within the top-K features.
- Clearly separate speculation from evidence (mark speculative if weak).
- Example allowed mechanism framing (if relevant to `Init%`): ionic Stark-like effect.
- Example stylistic mechanism snippet (for guidance only):
  Heavy-atom-associated red shift. Sulfur-containing motifs are repeatedly highlighted (e.g., Main-x, S-ester; Main-x, thioether). Relative to oxygen analogs, the dominance of sulfur features is consistent with higher polarizability and heavy-atom-associated perturbations of excited-state electronic structure, which can favor longer-wavelength emission and facilitate n→π* transitions in relevant local motifs.
- Mechanism 2 and Mechanism 5 must cite **RAG literature** (do not fabricate).
- For each mechanism, provide **High λem** and **Low λem** interpretations (paired contrast).
- Mechanisms must be **purely explanatory** (no validation conditions, no “if/only if/otherwise/verify”).
- Avoid shallow statements like “statistical importance implies RIM”. You must explain **how** structure drives behavior.
- Consider covering multiple important features to avoid a narrow view; do not hard‑code a fixed feature list.
- Mechanism themes should be as diverse as possible (avoid being locked into a single prior theme).
- If similar papers exist, list them in a short **Related Literature** list (from RAG).

## Output Format
1. **Main Hypothesis**: ...
2. **Mechanism 1**: ...
3. **Mechanism 2**: ...
4. **Mechanism 3**: ...
5. **Mechanism 4**: ...
6. **Mechanism 5**: ...