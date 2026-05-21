# Mechanism Prompt (from Feature Importance)

**NOTE:** This table is auto-generated from the CSV below. It is **not** a hand-written example.

Target: **QY**
Source: `data/importance/xgb_qy_feature_importance_mapped.csv`

**Context:** Polymer photoluminescence prediction for photoconversion films.
Assume alternating epoxy/anhydride polyester backbones; mechanisms must be consistent with this system.

## LaTeX Table (Top Features)
```latex
\begin{tabular}{r l l}
\toprule
Rank & Feature (substructure) & Importance \\
\midrule
1 & Main-2173 (Ether/Alcohol) & 0.2048 \\
2 & Init-435 (P-Ph3/Phosphonium) & 0.1388 \\
3 & Main-3247 (Aromatic) & 0.1269 \\
4 & Main-3067 (Alkyl/Chain) & 0.1122 \\
5 & Main-4040 (Ether/Alcohol) & 0.0999 \\
6 & Main-3489 (Ester/Carbonyl) & 0.0956 \\
7 & Main-1220 (Ester/Carbonyl) & 0.0844 \\
8 & Init-339 (P-Ph3/Phosphonium) & 0.0556 \\
9 & Main-1034 (Ether/Alcohol) & 0.0431 \\
10 & Main-2327 (Aromatic) & 0.0381 \\
11 & Init% (Numeric*) & 0.0005 \\
\bottomrule
\end{tabular}
```

## Feature Evidence (SMARTS + Enrichment + Co-occurrence)
| Rank | Feature | Gain(norm) | Example SMARTS | Presence | High QY | Low QY | Enrich log2 | Cluster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Main-2173 (Ether/Alcohol) | 0.2048 | [#6]-[#6](-[#6])-[#8] | 0.214 | 0.306 | 0.086 | 1.834 | 11.0 |
| 2 | Init-435 (P-Ph3/Phosphonium) | 0.1388 | [#15+](-[#6](:[#6]:[#6]):[#6]:[#6])(-[#6](:[#6]:[#6]):[#6]:[#6])(-[#6](:[#6]:[#6]):[#6]:[#6])-[#6]-[#6](-[#6])-[#8]-[#6](=[#8])-[#6] | 0.093 | 0.361 | 0.000 | inf | 3.0 |
| 3 | Main-3247 (Aromatic) | 0.1269 | [#6]:[#6]:[#6]:[#6]:[#6] | 0.486 | 0.611 | 0.286 | 1.097 | 3.0 |
| 4 | Main-3067 (Alkyl/Chain) | 0.1122 | [#6] | 0.207 | 0.139 | 0.171 | -0.304 | 15.0 |
| 5 | Main-4040 (Ether/Alcohol) | 0.0999 | [#6]-[#8]-[#6] | 0.064 | 0.083 | 0.000 | inf | 3.0 |
| 6 | Main-3489 (Ester/Carbonyl) | 0.0956 | [#6]-[#8]-[#6](=[#8])-[#6]-[#6] | 0.136 | 0.139 | 0.029 | 2.281 | 16.0 |
| 7 | Main-1220 (Ester/Carbonyl) | 0.0844 | [#6]-[#6](-[#6])-[#8]-[#6](=[#8])-[#6]1=[#6](-[#6]-[#6]-[#6]-[#6]-1)-[#6](=[#8])-[#8]-[#0] | 0.036 | 0.111 | 0.000 | inf | 7.0 |
| 8 | Init-339 (P-Ph3/Phosphonium) | 0.0556 | [#15+](-[#6](:[#6]):[#6])(-[#6](:[#6]):[#6])(-[#6](:[#6]):[#6])-[#6]-[#6](-[#6])-[#8]-[#6](=[#8])-[#6](:[#6]):[#6] | 0.100 | 0.389 | 0.000 | inf | 3.0 |
| 9 | Main-1034 (Ether/Alcohol) | 0.0431 | [#6]-[#6]-[#8]-[#6](=[#8])-[#6] | 0.036 | 0.000 | 0.143 | 0.000 | 6.0 |
| 10 | Main-2327 (Aromatic) | 0.0381 | [#6]-[#8]-[#6](=[#8])-[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]:1-[#6](=[#8])-[#8] | 0.150 | 0.194 | 0.143 | 0.445 | 3.0 |
| 11 | Init% (Numeric*) | 0.0005 |  |  |  |  |  | nan |

Notes:
- Presence = fraction of samples containing the bit.
- High QY/Low QY ratios computed from target quantiles in the data.
- Enrich log2 > 0 indicates enrichment in High QY; < 0 indicates enrichment in Low QY.
- Cluster id groups bits that co-occur based on Jaccard similarity.
- * = forced inclusion. Initiator Percentage (%) original gain rank: 9.

## Co-occurrence Clusters (by Feature Label)
- Cluster 3: Init-435 (P-Ph3/Phosphonium), Main-3247 (Aromatic), Main-4040 (Ether/Alcohol), Init-339 (P-Ph3/Phosphonium), Main-2327 (Aromatic)
- Cluster 6: Main-1034 (Ether/Alcohol)
- Cluster 7: Main-1220 (Ester/Carbonyl)
- Cluster 11: Main-2173 (Ether/Alcohol)
- Cluster 15: Main-3067 (Alkyl/Chain)
- Cluster 16: Main-3489 (Ester/Carbonyl)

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
- For each mechanism, provide **High QY** and **Low QY** interpretations (paired contrast).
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