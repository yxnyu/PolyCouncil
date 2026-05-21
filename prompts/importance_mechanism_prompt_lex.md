# Mechanism Prompt (from Feature Importance)

**NOTE:** This table is auto-generated from the CSV below. It is **not** a hand-written example.

Target: **λex**
Source: `data/importance/xgb_lex_feature_importance_mapped.csv`

**Context:** Polymer photoluminescence prediction for photoconversion films.
Assume alternating epoxy/anhydride polyester backbones; mechanisms must be consistent with this system.

## LaTeX Table (Top Features)
```latex
\begin{tabular}{r l l}
\toprule
Rank & Feature (substructure) & Importance \\
\midrule
1 & Init-617 (P-Ph3/Phosphonium) & 0.1948 \\
2 & Main-2742 (Alkyl/Chain) & 0.1697 \\
3 & Init-424 (P-Ph3/Phosphonium) & 0.1214 \\
4 & Main-32 (Ester/Carbonyl) & 0.0989 \\
5 & Main-1150 (Ester/Carbonyl) & 0.0925 \\
6 & Main-2787 (Alkyl/Chain) & 0.0735 \\
7 & Init-1016 (P-Ph3/Phosphonium) & 0.0682 \\
8 & Init-1143 (P-Ph3/Phosphonium) & 0.0564 \\
9 & Main-4039 (Aromatic) & 0.0517 \\
10 & Main-1325 (Alkyl/Chain) & 0.0499 \\
11 & Init% (Numeric*) & 0.0230 \\
\bottomrule
\end{tabular}
```

## Feature Evidence (SMARTS + Enrichment + Co-occurrence)
| Rank | Feature | Gain(norm) | Example SMARTS | Presence | High λex | Low λex | Enrich log2 | Cluster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Init-617 (P-Ph3/Phosphonium) | 0.1948 | [#15+](-[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]:1)(-[#6](:[#6]:[#6]):[#6]:[#6])(-[#6](:[#6]:[#6]):[#6]:[#6])-[#6]-[#6](-[#6])-[#8] | 0.036 | 0.029 | 0.000 | inf | 10.0 |
| 2 | Main-2742 (Alkyl/Chain) | 0.1697 | [#6] | 0.236 | 0.200 | 0.095 | 1.070 | 17.0 |
| 3 | Init-424 (P-Ph3/Phosphonium) | 0.1214 | [#15+]-[#6]-[#6](-[#6])-[#8]-[#6] | 0.336 | 0.743 | 0.167 | 2.156 | 8.0 |
| 4 | Main-32 (Ester/Carbonyl) | 0.0989 | [#8]-[#6]-[#6]-[#6]-[#8]-[#6](=[#8])-[#6] | 0.014 | 0.000 | 0.024 | 0.000 | 3.0 |
| 5 | Main-1150 (Ester/Carbonyl) | 0.0925 | [#6]-[#6](-[#6])-[#8]-[#6](=[#8])-[#6]-[#6]-[#6](=[#8])-[#8]-[#0] | 0.079 | 0.029 | 0.024 | 0.263 | 9.0 |
| 6 | Main-2787 (Alkyl/Chain) | 0.0735 | [#6]-[#6]-[#6] | 0.164 | 0.029 | 0.238 | -3.059 | 18.0 |
| 7 | Init-1016 (P-Ph3/Phosphonium) | 0.0682 | [#15+](-[#6])(-[#6])(-[#6])-[#6]-[#6](-[#6])-[#8]-[#6](=[#8])-[#6] | 0.057 | 0.200 | 0.000 | inf | 12.0 |
| 8 | Init-1143 (P-Ph3/Phosphonium) | 0.0564 | [#15+](-[#6](:[#6]):[#6])(-[#6](:[#6]):[#6])(-[#6](:[#6]):[#6])-[#6]-[#6] | 0.207 | 0.400 | 0.095 | 2.070 | 8.0 |
| 9 | Main-4039 (Aromatic) | 0.0517 | [#6]-[#6](:[#6]):[#6] | 0.314 | 0.629 | 0.333 | 0.915 | 8.0 |
| 10 | Main-1325 (Alkyl/Chain) | 0.0499 | [#6]-[#6]-[#6] | 0.079 | 0.029 | 0.143 | -2.322 | 13.0 |
| 11 | Init% (Numeric*) | 0.0230 |  |  |  |  |  | nan |

Notes:
- Presence = fraction of samples containing the bit.
- High λex/Low λex ratios computed from target quantiles in the data.
- Enrich log2 > 0 indicates enrichment in High λex; < 0 indicates enrichment in Low λex.
- Cluster id groups bits that co-occur based on Jaccard similarity.
- * = forced inclusion. Initiator Percentage (%) original gain rank: 1.

## Co-occurrence Clusters (by Feature Label)
- Cluster 3: Main-32 (Ester/Carbonyl)
- Cluster 8: Init-424 (P-Ph3/Phosphonium), Init-1143 (P-Ph3/Phosphonium), Main-4039 (Aromatic)
- Cluster 9: Main-1150 (Ester/Carbonyl)
- Cluster 10: Init-617 (P-Ph3/Phosphonium)
- Cluster 12: Init-1016 (P-Ph3/Phosphonium)
- Cluster 13: Main-1325 (Alkyl/Chain)
- Cluster 17: Main-2742 (Alkyl/Chain)
- Cluster 18: Main-2787 (Alkyl/Chain)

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
- For each mechanism, provide **High λex** and **Low λex** interpretations (paired contrast).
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