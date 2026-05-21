from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[3]  # core → polycouncil → src → project root
RUNS_DIR = BASE_DIR / "outputs" / "council_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

SEMANTIC_SCHOLAR_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")
SERPER_API_KEY = os.environ.get("SERPER_API_KEY", "")
LENS_API_KEY = os.environ.get("LENS_API_KEY", "")

# ---------------------------------------------------------------------------
# Photophysics domain keyword lists for RAG filtering
# ---------------------------------------------------------------------------
PHOTOPHYSICS_KEYWORDS = {
    "fluorescence", "luminescence", "emission", "photoluminescence",
    "quantum yield", "excitation", "photophysics", "chromophore",
    "excited state", "radiative", "non-radiative", "aggregation-induced emission",
    "clusteroluminescence", "through-space", "charge transfer", "TSCT",
    "phosphorescence", "intersystem crossing", "energy transfer",
    "conjugation", "delocalization", "stokes shift", "absorption",
    "spectroscopy", "wavelength", "band gap", "HOMO", "LUMO",
    "singlet", "triplet", "exciton", "AIE", "RIM",
}

# Venue quality: top-tier 1.5, good 1.0, other default 0.8 (see _venue_quality_score)
# Keys are lowercase substrings matched against venue/container-title
_TOP_VENUES = {
    # Nature family
    "nature", "nat.", "ncomms",
    # Science family
    "science", "sci. adv",
    # Big four chemistry journals
    "j. am. chem. soc", "jacs", "angew. chem", "angewandte",
    "adv. mater", "advanced material",
    # Top-tier reviews
    "chem. rev", "chemical reviews", "chem. soc. rev", "chemical society reviews",
    "acc. chem. res", "accounts of chem", "prog. polym. sci", "prog. mater. sci",
    "coord. chem. rev", "trends chem",
    # Top-tier physics
    "phys. rev. lett", "physical review letters", "prl", "pnas",
    "proc. natl. acad",
}

_GOOD_VENUES = {
    # ACS
    "acs ", "j. phys. chem", "nano lett", "chem. mater", "macromolecules",
    "inorg. chem", "org. lett", "langmuir", "anal. chem", "acs photonics",
    # RSC
    "chem. sci", "chemical science", "chem. commun", "j. mater. chem",
    "polym. chem", "nanoscale", "phys. chem. chem. phys", "pccp",
    "mater. horiz", "mater. chem. front", "energy environ. sci",
    "soft matter", "dalton trans", "faraday discuss", "rsc adv",
    # Wiley
    "adv. funct. mater", "adv. energy mater", "adv. opt. mater", "adv. sci",
    "adv. photon", "small", "aggregate", "chem. eur. j", "chemphyschem",
    "chemphotochem", "macromol.", "j. polym. sci", "luminescence",
    # Elsevier
    "polymer", "eur. polym. j", "dyes pigm", "j. lumin", "chem. phys",
    "j. photochem", "spectrochim", "opt. mater", "mater. today", "nano today",
    "nano energy", "joule", "matter", "chem. eng. j", "cell rep", "iscience",
    # Springer
    "j. fluoresc", "photochem. photobiol", "top. curr. chem",
    # AIP / APS / Optica
    "phys. rev.", "appl. phys. lett", "j. appl. phys", "j. chem. phys",
    "opt. lett", "opt. express", "light: sci", "light sci",
    "laser photon", "photon. res",
    # China & others
    "sci. china", "natl. sci. rev", "sci. bull", "ccs chem", "chin. chem. lett",
    "chinese j. chem", "annu. rev", "annual review", "sci. rep",
    "commun. chem", "commun. mater",
    # Books & book series
    "book", "springer", "wiley", "elsevier", "academic press",
    "cambridge university press", "oxford university press",
    "lecture notes", "handbook", "encyclopedia", "monograph",
    "acs symposium", "adv. polym. sci", "topics in curr",
    # Open access / preprints
    "frontiers in", "molecules", "polymers", "materials", "mdpi",
    "arxiv", "chemrxiv", "preprint",
}

OFFTOPIC_KEYWORDS = {
    "ionic conductivity", "curing kinetics", "glass transition temperature",
    "dielectric loss", "network density", "gelation", "crosslink density",
    "percolation threshold", "mechanical properties", "tensile strength",
    "thermal stability", "decomposition", "TGA", "DMA",
    "epoxy curing", "cure degree", "pot life",
}

# ---------------------------------------------------------------------------
# Non-chemistry domain blacklist — hard-reject documents from these domains
# ---------------------------------------------------------------------------
# DOI prefixes that are never chemistry-related
_NON_CHEMISTRY_DOI_PREFIXES = (
    "10.5270/esa",          # ESA satellite / remote-sensing data
    "10.5067/",             # NASA EOSDIS earth science data
    "10.3334/cdiac",        # Carbon Dioxide Information Analysis Center
    "10.47689/innovations-in-edu",  # education journal
    "10.1096/rnac",         # FASEB RNA biology conference
    "10.1128/jvi",          # Journal of Virology
    "10.1128/jb",           # Journal of Bacteriology
    "10.1128/mbio",         # mBio (microbiology)
    "10.1093/nar",          # Nucleic Acids Research
    "10.1186/s13059",       # Genome Biology
    "10.1186/s12864",       # BMC Genomics
    "10.1101/gr.",          # Genome Research
    "10.3389/fimmu",        # Frontiers in Immunology
    "10.3389/fmicb",        # Frontiers in Microbiology
    "10.1016/j.cell.",      # Cell (biology)
    "10.1016/j.neuron",     # Neuron
    "10.1016/j.immuni",     # Immunity
    "10.1002/14651858",     # Cochrane medical reviews
    "10.1136/bmj",          # BMJ (medicine)
    "10.1056/nejm",         # NEJM (medicine)
    "10.1016/s0140-6736",   # The Lancet
    "10.1001/jama",         # JAMA (medicine)
)

# Venue name fragments that indicate non-chemistry domains
_NON_CHEMISTRY_VENUES = {
    "remote sens", "earth sci", "geophys", "geosci", "ocean",
    "meteorol", "climate", "atmospher", "seismol",
    "educ", "pedagog", "teach", "curricul",
    "immunol", "virol", "bacteriol", "microbiol", "genomic",
    "nucleic acid", "genome", "rna ", "dna ",
    "neurosci", "neuron", "brain", "cognit",
    "lancet", "bmj", "jama", "nejm", "surg", "oncol", "cardiol",
    "pathol", "radiol", "pediatr", "obstet", "gynecol",
    "veterinar", "agronomy", "crop", "livestock", "aquacult",
    "econom", "financ", "account", "market",
    "law review", "legal", "jurisprud",
    "social", "sociol", "psychol", "anthropol", "polit",
    "astron", "astrophys", "cosmol",
    "innovations in edu",
}


def _is_non_chemistry(doc: dict) -> bool:
    """Return True if the document clearly does not belong to chemistry."""
    doi = (doc.get("id") or "").lower()
    for prefix in _NON_CHEMISTRY_DOI_PREFIXES:
        if prefix in doi:
            return True
    venue = (doc.get("venue") or "").lower()
    if venue:
        for frag in _NON_CHEMISTRY_VENUES:
            if frag in venue:
                return True
    # Also check title for obvious non-chem signals
    title = (doc.get("title") or "").lower()
    _bio_signals = {"genome-wide", "transcriptome", "single-cell rna",
                    "crispr", "tumor", "metastasis", "immunotherapy",
                    "satellite imagery", "remote sensing", "land cover"}
    if any(sig in title for sig in _bio_signals):
        return True
    return False


# Banned terms for readability checks (output should not contain these).
# Both Chinese and English forms are matched because earlier prompt versions
# generated Chinese terminology that we now want to scrub from outputs.
BANNED_TERMS_RE = re.compile(
    r"反应场|reaction\s+field|渗流|percolation|屏蔽长度|screening\s+length"
    r"|固化拓扑|network\s+uniformity|极性口袋|polar\s+pocket|低介电背景"
    r"|curing\s+topology|cure\s+network|dielectric\s+background"
    r"|coupling\s+manifold|super[_-]?nodes|network\s+dead\s+ends"
    r"|configuration\s+drift|cluster[_-]?domain\s+continuity",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Target-aware terminology constraints
# ---------------------------------------------------------------------------
def build_terminology_constraints(target_label: str = "QY") -> str:
    """Return terminology constraint block adapted to the target property."""
    tl = target_label.upper().replace("Λ", "λ").strip()

    # --- target-specific causal chain & photophysics framing ---
    if tl == "QY":
        causal_chain = "structural anchor → competition between radiative and non-radiative rates (k_r vs k_nr) → continuous QY change"
        target_extra = (
            "9) QY (quantum yield) mechanisms must be framed around the competition between the "
            "radiative rate k_r and the non-radiative rate k_nr, not around emission-wavelength "
            "shifts. State explicitly how the structure affects k_r (e.g. enhancing the TSCT "
            "oscillator strength, improving donor–acceptor orbital overlap) or suppresses k_nr "
            "(e.g. conformational rigidification damping vibrational relaxation, fewer "
            "intersystem-crossing channels).\n"
            '10) Do not terminate a QY causal chain with "lambda_em shift / red-shift / blue-shift" — '
            "wavelength shifts are photophysical observables independent of the quantum yield.\n"
            "11) **Dominant-channel attribution (mandatory)**: every QY mechanism must explicitly "
            "tag its dominant channel — either primarily via raising k_r (e.g. larger oscillator "
            "strength, better donor–acceptor orbital overlap) or primarily via suppressing k_nr "
            "(e.g. RIM-style conformational rigidification, fewer vibrational-relaxation channels). "
            "Do not blanket-claim that every mechanism affects both k_r and k_nr; only when the "
            "structure genuinely acts on both channels (e.g. sulfur-containing groups: high "
            "polarisability enhances TSCT oscillator strength → k_r↑, while heavy-atom effect "
            "promotes ISC → k_nr↑, with the two competing) may both be discussed, and even then "
            "you must mark which channel dominates."
        )
    elif tl in {"LEM", "λ_EM", "ΛEM"}:
        causal_chain = "structural anchor → through-space electronic coupling modulation → continuous λ_em shift"
        target_extra = (
            "9) λ_em mechanisms should discuss how the TSCT-state energy is tuned by the "
            "structural anchor (e.g. donor–acceptor orbital energy gap, through-space coupling "
            "strength), producing a continuous red- or blue-shift in the emission wavelength."
        )
    elif tl in {"LEX", "λ_EX", "ΛEX"}:
        causal_chain = "structural anchor → excited-state energy-level modulation → continuous λ_ex shift"
        target_extra = (
            "9) λ_ex mechanisms should discuss how the ground-state absorption-transition energy "
            "is tuned by the structural anchor."
        )
    else:
        causal_chain = f"structural anchor → through-space electronic coupling modulation → continuous {target_label} change"
        target_extra = ""

    return f"""
**Scientific-terminology constraints (mandatory)**:
1) Prefer TSCT (through-space charge transfer) over plain CT throughout, especially in the
   primary mechanism. Plain CT is acceptable in secondary mechanisms but should be annotated
   as "here meaning through-space CT".
2) The phrase "reaction field / 反应场" is forbidden. Use one of the following standard
   photophysics expressions instead:
   - donor-acceptor coupling region
   - chromophore cluster / luminescent cluster
   - TSCT pathway
   Coined terms are also forbidden: spatial electronic coupling region, effective coupling
   domain, through-space interaction network, coupling manifold, super-nodes, network dead
   ends, coupling geometry probability, configuration drift, cluster-domain continuity.
3) The primary hypothesis must follow this causal chain:
   {causal_chain}
   (do not invoke "electrostatic / reaction-field" framing).
4) Interpretation path for Init%:
   Init% modulates end-group density → affects the average donor–acceptor separation and
   coupling probability. Do not use mesoscale language like "mesoscopic electric field /
   percolation / screening length".
5) For alkyl-chain mechanisms, do not use morphology words such as "interface", "polar
   pocket", or "low-dielectric background". Use instead: conformational rigidity/flexibility,
   donor–acceptor distance modulation, chain-segment folding probability.
6) For sulfur-containing structures: note that sulfur's high polarisability enhances TSCT
   coupling, while the heavy-atom effect may promote intersystem crossing (ISC) and raise
   k_nr; both effects should be discussed separately within each specific mechanism.
7) Do not use "curing topology / network uniformity / curing kinetics" framing — this
   system is a linear polyester, not a thermoset crosslinked network.
8) Do not use "percolation / screening length / mesoscopic structure" language; explain at
   the molecular / electronic scale instead.
{target_extra}
""".strip()


# Default for backward-compatible imports (will be overridden in run_council)
TERMINOLOGY_CONSTRAINTS = build_terminology_constraints("QY")

MECHANISM_BLACKLIST = """
**The following mechanism directions are excluded and must NOT be generated**:
- "Sulfur-containing structure → shorter-wavelength emission" (inconsistent with the
  TSCT-enhanced red-shift observed in the existing system).
- "Curing topology / network uniformity" framing (this system is a linear polyester, not a
  thermoset).
- "Ionic-domain percolation / screening length" (scale mismatch; instead use end-group
  density modulating the donor–acceptor coupling probability).
- Treating a λ_em shift as the causal endpoint of a QY change (λ_em and QY are independent
  photophysical observables).
""".strip()

JSON_OUTPUT_SUFFIX = "\n\nIMPORTANT: output JSON only — do not add any explanatory prose or markdown fences before or after the JSON."


def _safe_get(url: str, params=None, headers=None, timeout=20):
    try:
        r = requests.get(url, params=params, headers=headers, timeout=timeout)
        if r.status_code != 200:
            return None
        return r.json()
    except Exception:
        return None


def semantic_scholar_search(query: str, k: int = 10):
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query,
        "limit": k,
        "fields": "title,abstract,year,authors,url,venue,externalIds",
    }
    headers = {}
    if SEMANTIC_SCHOLAR_API_KEY:
        headers["x-api-key"] = SEMANTIC_SCHOLAR_API_KEY
    data = _safe_get(url, params=params, headers=headers)
    if not data:
        return []
    docs = []
    for i, item in enumerate(data.get("data", [])):
        doc_id = item.get("paperId") or f"s2_{i}"
        docs.append(
            {
                "id": f"s2:{doc_id}",
                "source": "semantic_scholar",
                "title": item.get("title", ""),
                "abstract": item.get("abstract", ""),
                "year": item.get("year"),
                "url": item.get("url", ""),
                "venue": item.get("venue", ""),
                "score": None,
            }
        )
    return docs


def crossref_search(query: str, k: int = 10):
    url = "https://api.crossref.org/works"
    params = {"query": query, "rows": k}
    data = _safe_get(url, params=params)
    if not data:
        return []
    items = data.get("message", {}).get("items", [])
    docs = []
    for i, item in enumerate(items):
        doi = item.get("DOI", "")
        title = (item.get("title") or [""])[0]
        abstract = item.get("abstract", "") or ""
        venue = (item.get("container-title") or [""])[0]
        docs.append(
            {
                "id": f"crossref:{doi or i}",
                "source": "crossref",
                "title": title,
                "abstract": abstract,
                "year": (item.get("issued", {}).get("date-parts", [[None]])[0][0]),
                "url": item.get("URL", ""),
                "venue": venue,
                "score": None,
            }
        )
    return docs


def europe_pmc_search(query: str, k: int = 10):
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {"query": query, "format": "json", "pageSize": k}
    data = _safe_get(url, params=params)
    if not data:
        return []
    items = data.get("resultList", {}).get("result", [])
    docs = []
    for i, item in enumerate(items):
        doc_id = item.get("id") or f"epmc_{i}"
        docs.append(
            {
                "id": f"epmc:{doc_id}",
                "source": "europe_pmc",
                "title": item.get("title", ""),
                "abstract": item.get("abstractText", ""),
                "year": item.get("pubYear"),
                "url": item.get("fullTextUrlList", {})
                .get("fullTextUrl", [{}])[0]
                .get("url", ""),
                "score": None,
            }
        )
    return docs


def serper_search(query: str, k: int = 10):
    if not SERPER_API_KEY:
        return []
    url = "https://google.serper.dev/search"
    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    payload = {"q": query, "num": k}
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=20)
        if r.status_code != 200:
            return []
        data = r.json()
    except Exception:
        return []
    docs = []
    for i, item in enumerate(data.get("organic", [])):
        docs.append(
            {
                "id": f"serper:{i}",
                "source": "web",
                "title": item.get("title", ""),
                "abstract": item.get("snippet", ""),
                "year": None,
                "url": item.get("link", ""),
                "score": None,
            }
        )
    return docs


def lens_patent_search(query: str, k: int = 10):
    if not LENS_API_KEY:
        return []
    url = "https://api.lens.org/patent/search"
    headers = {"Authorization": f"Bearer {LENS_API_KEY}"}
    payload = {"query": {"text": {"query": query}}, "size": k}
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=20)
        if r.status_code != 200:
            return []
        data = r.json()
    except Exception:
        return []
    docs = []
    for i, item in enumerate(data.get("data", [])):
        doc_id = item.get("lens_id") or f"lens_{i}"
        docs.append(
            {
                "id": f"lens:{doc_id}",
                "source": "patent",
                "title": item.get("title", ""),
                "abstract": item.get("abstract", ""),
                "year": item.get("publication_date", "")[:4]
                if item.get("publication_date")
                else None,
                "url": item.get("url", ""),
                "score": None,
            }
        )
    return docs


# ---------------------------------------------------------------------------
# Photophysics domain relevance filter
# ---------------------------------------------------------------------------
def _doc_text_lower(d: dict) -> str:
    return " ".join(
        str(x) for x in [d.get("title", ""), d.get("abstract", "")]
    ).lower()


def _venue_quality_score(doc: dict) -> float:
    """Return a quality multiplier: top-tier 1.5, good 1.0, others 0.8."""
    venue = (doc.get("venue") or "").lower()
    if not venue:
        return 0.8
    for pattern in _TOP_VENUES:
        if pattern in venue:
            return 1.5
    for pattern in _GOOD_VENUES:
        if pattern in venue:
            return 1.0
    return 0.8


def filter_photophysics_relevance(docs: list[dict]) -> list[dict]:
    """Score and filter documents for photophysics domain relevance.

    - Hard-reject documents from non-chemistry domains (ESA, education, biology, etc.).
    - Documents with photophysics keywords get a boost.
    - Documents with only off-topic keywords (curing, conductivity) get penalized.
    - Documents from top-tier journals get a venue quality bonus.
    - Returns filtered docs with a `domain_relevance_score` field added, sorted by score.
    """
    out = []
    for d in docs:
        if _is_non_chemistry(d):
            continue  # hard-reject non-chemistry documents
        blob = _doc_text_lower(d)
        photo_hits = sum(1 for kw in PHOTOPHYSICS_KEYWORDS if kw in blob)
        offtopic_hits = sum(1 for kw in OFFTOPIC_KEYWORDS if kw in blob)
        venue_mult = _venue_quality_score(d)
        # Score: (photophysics hits - off-topic penalty) * venue multiplier
        raw = photo_hits * 2 - offtopic_hits * 3
        score = raw * venue_mult
        d_copy = dict(d)
        d_copy["domain_relevance_score"] = score
        d_copy["venue_quality"] = venue_mult
        out.append(d_copy)
    # Sort by domain relevance score descending so top journals surface first
    out.sort(key=lambda x: x["domain_relevance_score"], reverse=True)
    return out


# ---------------------------------------------------------------------------
# Semantic deduplication using TF-IDF
# ---------------------------------------------------------------------------
def semantic_dedup(docs: list[dict], similarity_threshold: float = 0.85) -> list[dict]:
    """Deduplicate documents using TF-IDF cosine similarity on title+abstract."""
    if len(docs) <= 1:
        return docs
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity as cos_sim
    except ImportError:
        return _exact_dedup(docs)

    texts = []
    for d in docs:
        title = (d.get("title") or "").strip().lower()
        abstract = (d.get("abstract") or "").strip().lower()[:300]
        texts.append(f"{title} {abstract}")
    try:
        vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(texts)
        sim_matrix = cos_sim(tfidf_matrix)
    except Exception:
        return _exact_dedup(docs)

    keep_indices = []
    for i in range(len(docs)):
        is_dup = False
        for j in keep_indices:
            if sim_matrix[i, j] > similarity_threshold:
                is_dup = True
                break
        if not is_dup:
            keep_indices.append(i)
    return [docs[i] for i in keep_indices]


def _exact_dedup(docs: list[dict]) -> list[dict]:
    """Exact title dedup (cross-source, no source in key)."""
    seen = set()
    dedup = []
    for d in docs:
        key = d.get("title", "").strip().lower()
        if key in seen:
            continue
        seen.add(key)
        dedup.append(d)
    return dedup


# ---------------------------------------------------------------------------
# Supplementary queries for literature diversity
# ---------------------------------------------------------------------------
_SUPPLEMENTARY_QUERIES: dict[str, list[str]] = {
    "QY": [
        "non-conjugated polymer clusteroluminescence quantum yield",
        "aggregation-induced emission restriction intramolecular motion RIM polymer",
        "through-space charge transfer polyester photoluminescence efficiency",
        "non-traditional intrinsic luminescence polymer ester carbonyl",
    ],
    "LEM": [
        "non-conjugated polymer emission wavelength tuning through-space charge transfer",
        "clusteroluminescence emission color tuning polymer structure",
        "polyester photoluminescence wavelength donor acceptor distance",
    ],
    "LEX": [
        "non-conjugated polymer excitation wavelength dependence luminescence",
        "clusteroluminescence excitation spectrum polyester",
        "through-space charge transfer absorption polymer non-conjugated",
    ],
}


def _build_supplementary_queries(target_label: str) -> list[str]:
    """Return a list of domain-specific supplementary queries to broaden RAG retrieval."""
    tl = target_label.upper().replace("Λ", "λ").strip()
    # Map common aliases
    if tl in {"λ_EM", "ΛEM", "λEM"}:
        tl = "LEM"
    elif tl in {"λ_EX", "ΛEX", "λEX"}:
        tl = "LEX"
    return _SUPPLEMENTARY_QUERIES.get(tl, _SUPPLEMENTARY_QUERIES.get("QY", []))


# ---------------------------------------------------------------------------
# Evidence retrieval
# ---------------------------------------------------------------------------
def retrieve_evidence(
    query: str,
    k_per_source: int = 5,
    enable_serper: bool = True,
    enable_lens: bool = True,
    hyde_query: str = "",
    hyde_web_query: str = "",
    enable_domain_filter: bool = False,
    enable_semantic_dedup: bool = False,
    target_label: str = "QY",
):
    academic_q = hyde_query if hyde_query else query
    web_q = hyde_web_query if hyde_web_query else query
    sources = []
    sources += semantic_scholar_search(academic_q, k=k_per_source)
    sources += crossref_search(academic_q, k=k_per_source)
    sources += europe_pmc_search(academic_q, k=k_per_source)
    if enable_serper:
        sources += serper_search(web_q, k=k_per_source)
    if enable_lens:
        sources += lens_patent_search(query, k=k_per_source)

    # Supplementary queries: broaden coverage with domain-specific searches
    supp_queries = _build_supplementary_queries(target_label)
    k_supp = max(3, k_per_source // 2)  # fewer per supplementary query
    for sq in supp_queries:
        sources += crossref_search(sq, k=k_supp)
        sources += semantic_scholar_search(sq, k=k_supp)

    # Dedup: exact title first (cross-source)
    dedup = _exact_dedup(sources)

    # Optional semantic dedup
    if enable_semantic_dedup:
        dedup = semantic_dedup(dedup, similarity_threshold=0.85)

    # Always apply domain + venue quality scoring (filter_photophysics_relevance
    # now includes venue quality bonus and sorts by score)
    dedup = filter_photophysics_relevance(dedup)

    return dedup


def format_evidence(docs, max_docs: int = 12):
    lines = []
    for d in docs[:max_docs]:
        venue = d.get("venue", "")
        venue_str = f" [{venue}]" if venue else ""
        lines.append(
            f"- [{d['id']}] {(d.get('title') or '').strip()} ({d.get('year','')}{venue_str})\n"
            f"  {(d.get('abstract') or '').strip()}\n"
            f"  {d.get('url','')}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM interface — auto-selects backend
# ---------------------------------------------------------------------------
_USE_COPILOT_CLI = True  # Default: copilot CLI. --use-api switches to direct SDK.


def _run_copilot_cli(prompt: str, model: str = "", extra_args: list[str] | None = None) -> str:
    """Original subprocess-based copilot CLI backend."""
    cmd = [os.environ.get("COPILOT_BIN", "copilot"), "-p", prompt]
    if model:
        cmd += ["--model", model]
    if extra_args:
        cmd += extra_args
    for attempt in range(2):
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
        err = (result.stderr.strip() or result.stdout.strip()).lower()
        if "missing finish_reason" in err and attempt == 0:
            continue
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    raise RuntimeError("copilot CLI failed after retries")


def run_copilot(prompt: str, model: str = "", extra_args: list[str] | None = None) -> str:
    """Dispatch to copilot CLI or direct API based on _USE_COPILOT_CLI flag."""
    if _USE_COPILOT_CLI:
        return _run_copilot_cli(prompt, model, extra_args)
    from llm_backend import call_llm
    return call_llm(prompt, model=model)


def try_parse_json(text: str):
    """Multi-stage JSON extraction with robust fallbacks."""
    if not text or not text.strip():
        return None
    # Stage 1: Direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # Stage 2: Extract from markdown code fences
    fence_match = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except Exception:
            pass
    # Stage 3: Find outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            pass
        # Stage 4: Fix common JSON issues (trailing commas)
        fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            return json.loads(fixed)
        except Exception:
            pass
    # Stage 5: Search for JSON blocks containing key fields
    json_blocks = re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text)
    for block in json_blocks:
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict) and ("hypotheses" in parsed or "final_hypotheses" in parsed):
                return parsed
        except Exception:
            continue
    return None


def load_rules_text(path: Path, col: str = "rule") -> str:
    if path.suffix.lower() in {".csv", ".tsv"}:
        df = pd.read_csv(path)
        if col in df.columns:
            return "\n".join(df[col].astype(str).tolist())
        return "\n".join(df.astype(str).agg(" | ".join, axis=1).tolist())
    return path.read_text().strip()


# ---------------------------------------------------------------------------
# HyDE query expansion
# ---------------------------------------------------------------------------
def hyde_expand_query(query: str, rules_text_snippet: str, models: dict,
                      copilot_extra_args: list[str] | None = None) -> str:
    """Generate a hypothetical abstract for academic API search (HyDE)."""
    hyde_prompt = f"""You are a polymer photoluminescence researcher. Write a short hypothetical abstract (150 words max)
for a paper that answers the following research question. Write as if it were a real published abstract.
Do NOT include citations. Focus on: through-space charge transfer, clusteroluminescence, aggregation-induced emission,
non-aromatic luminescence in alternating epoxy/anhydride polyesters.

Research question: {query}

Context: {rules_text_snippet[:300]}

Write ONLY the abstract, nothing else.""".strip()
    try:
        result = run_copilot(hyde_prompt, model=models.get("generator", ""),
                             extra_args=copilot_extra_args)
        return result.strip()[:500]
    except Exception:
        return query


def hyde_expand_query_web(query: str, models: dict,
                          copilot_extra_args: list[str] | None = None) -> str:
    """Generate a web-search-optimized query."""
    prompt = f"""Rewrite this research question as a Google search query (max 30 words).
Focus on: polymer fluorescence, through-space charge transfer, clusteroluminescence, quantum yield, emission wavelength.

Question: {query}

Output ONLY the search query, nothing else.""".strip()
    try:
        result = run_copilot(prompt, model=models.get("generator", ""),
                             extra_args=copilot_extra_args)
        refined = result.strip()[:200]
        if len(refined) > 15:
            return refined
    except Exception:
        pass
    return query


# ---------------------------------------------------------------------------
# LLM-based evidence reranking
# ---------------------------------------------------------------------------
def rerank_evidence(docs: list[dict], query: str, models: dict,
                    max_to_rank: int = 20,
                    copilot_extra_args: list[str] | None = None) -> list[dict]:
    """Rerank documents by LLM relevance scoring + domain relevance."""
    if len(docs) <= 3:
        return docs
    doc_summaries = []
    for i, d in enumerate(docs[:max_to_rank]):
        title = (d.get("title") or "")[:100]
        abstract = (d.get("abstract") or "")[:200]
        doc_summaries.append(f"[{i}] {title} | {abstract}")
    doc_list_text = "\n".join(doc_summaries)
    rerank_prompt = f"""Rate relevance of each document (0-10) to this polymer photoluminescence research.
Prefer papers on: fluorescence, emission, quantum yield, through-space coupling, clusteroluminescence, AIE.
Penalize papers only about: ionic conductivity, curing kinetics, mechanical properties.

Query: {query}

Documents:
{doc_list_text}

Output JSON: {{"scores": [{{"idx": 0, "score": 8}}, ...]}}
Only output JSON.""".strip()
    try:
        result = run_copilot(rerank_prompt, model=models.get("generator", ""),
                             extra_args=copilot_extra_args)
        parsed = try_parse_json(result)
        if parsed and "scores" in parsed:
            score_map = {s["idx"]: s["score"] for s in parsed["scores"] if isinstance(s, dict)}
            ranked = []
            for i, d in enumerate(docs[:max_to_rank]):
                d_copy = dict(d)
                llm_score = score_map.get(i, 5)
                domain_score = d_copy.get("domain_relevance_score", 0)
                d_copy["relevance_score"] = llm_score + max(0, domain_score) * 0.3
                ranked.append(d_copy)
            ranked.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
            ranked.extend(docs[max_to_rank:])
            return ranked
    except Exception:
        pass
    return docs


# ---------------------------------------------------------------------------
# Evidence summarization
# ---------------------------------------------------------------------------
def summarize_evidence(docs: list[dict], query: str, models: dict,
                       max_docs: int = 12,
                       copilot_extra_args: list[str] | None = None) -> str:
    """Summarize each paper's relevance instead of raw text dump."""
    if not docs:
        return "(No evidence retrieved.)"
    doc_texts = []
    for d in docs[:max_docs]:
        title = (d.get("title") or "").strip()
        abstract = (d.get("abstract") or "").strip()[:400]
        doc_texts.append(f"[{d['id']}] {title} ({d.get('year', '')})\n{abstract}")
    raw_evidence = "\n---\n".join(doc_texts)
    summarize_prompt = f"""For each paper below, write ONE sentence on its specific relevance to:
"{query}"
Focus on: what mechanism/phenomenon it supports, what structural features it discusses.
If not relevant to polymer photoluminescence, say "Low relevance."
Do NOT use figure locators such as "Fig. 4b" or "Supplementary Fig. 197" as the relevance statement.
Summarize the paper-level scientific finding; figure locators may appear only as optional detail after the finding.

Papers:
{raw_evidence}

Output JSON: {{"summaries": [{{"id": "s2:xxx", "relevance": "This paper supports..."}}, ...]}}
Only output JSON.""".strip()
    try:
        result = run_copilot(summarize_prompt, model=models.get("generator", ""),
                             extra_args=copilot_extra_args)
        parsed = try_parse_json(result)
        if parsed and "summaries" in parsed:
            lines = []
            id_to_doc = {d["id"]: d for d in docs}
            for s in parsed["summaries"]:
                doc = id_to_doc.get(s.get("id"))
                if doc:
                    lines.append(
                        f"- [{s['id']}] {doc.get('title', '')} ({doc.get('year', '')})\n"
                        f"  Relevance: {s.get('relevance', '')}\n"
                        f"  {doc.get('url', '')}"
                    )
            if lines:
                return "\n".join(lines)
    except Exception:
        pass
    return format_evidence(docs, max_docs=max_docs)


# ---------------------------------------------------------------------------
# Intelligent Round 2/3 query refinement
# ---------------------------------------------------------------------------
def refine_query_for_round(original_query: str, context_text: str, round_number: int,
                           models: dict, copilot_extra_args: list[str] | None = None) -> str:
    """Generate a focused search query for subsequent retrieval rounds."""
    refine_prompt = f"""You are a literature search specialist for polymer photoluminescence research.
This is retrieval round {round_number}. Generate a focused search query (max 100 words)
targeting specific gaps, disputed claims, or unsupported mechanisms.

Focus on photophysics: fluorescence, emission, through-space coupling, clusteroluminescence, AIE/RIM.
Avoid cross-domain terms: ionic conductivity, curing kinetics, network topology.

Original query: {original_query}

Reviewer feedback (key issues):
{context_text[:1500]}

Generate ONE focused search query (no explanation, just the query):""".strip()
    try:
        result = run_copilot(refine_prompt, model=models.get("generator", ""),
                             extra_args=copilot_extra_args)
        refined = result.strip()[:300]
        if len(refined) > 20:
            return refined
    except Exception:
        pass
    # Fallback: extract keywords
    keywords = re.findall(r"[A-Za-z]{4,}", context_text[:1000])
    unique_kw = list(dict.fromkeys(keywords))[:15]
    return original_query + " " + " ".join(unique_kw)


# ---------------------------------------------------------------------------
# Judge information synthesis
# ---------------------------------------------------------------------------
def synthesize_judge_summary(j1_json: dict | None, j2_json: dict | None,
                             models: dict,
                             copilot_extra_args: list[str] | None = None) -> str:
    """Compress judge opinions into structured consensus/disagreement summary."""
    raw = json.dumps({"judge_a": j1_json, "judge_b": j2_json}, ensure_ascii=False)
    synth_prompt = f"""Summarize these two judge reviews into a structured JSON:
- agreed_points: points both judges agree on (list of strings)
- disputed_points: points they disagree on, with each side's view (list of objects)
- missing_evidence: what evidence is still needed (list of strings)
- top_corrections: the 5 most actionable corrections (list of strings)

Judge reviews:
{raw[:3000]}

Output JSON only.""".strip()
    try:
        result = run_copilot(synth_prompt, model=models.get("generator", ""),
                             extra_args=copilot_extra_args)
        parsed = try_parse_json(result)
        if parsed:
            return json.dumps(parsed, ensure_ascii=False)
    except Exception:
        pass
    return raw


def synthesize_corrections_summary(rag_jsons: list[dict | None], evidence_highlights: str,
                                   models: dict,
                                   copilot_extra_args: list[str] | None = None) -> str:
    """Compress RAG judge corrections into structured summary for final generator."""
    raw_parts = {}
    for i, rj in enumerate(rag_jsons):
        if rj:
            raw_parts[f"round{i+1}"] = rj
    raw = json.dumps(raw_parts, ensure_ascii=False)
    synth_prompt = f"""Summarize these RAG judge corrections into a structured JSON:
- consensus: points all rounds agree on (list of strings)
- corrections: specific changes needed (list of strings, max 10)
- new_evidence_highlights: key new findings from literature (list of strings)

RAG corrections:
{raw[:3000]}

New evidence summary:
{evidence_highlights[:500]}

Output JSON only.""".strip()
    try:
        result = run_copilot(synth_prompt, model=models.get("generator", ""),
                             extra_args=copilot_extra_args)
        parsed = try_parse_json(result)
        if parsed:
            return json.dumps(parsed, ensure_ascii=False)
    except Exception:
        pass
    return raw


# ---------------------------------------------------------------------------
# Self-consistency prompt perturbation
# ---------------------------------------------------------------------------
def _perturb_prompt(base_prompt: str, sample_idx: int) -> str:
    """Add diversity instructions for self-consistency sampling."""
    if sample_idx == 0:
        return base_prompt
    perturbations = [
        "\n\nNote: please prioritise the **molecular packing — conformational restriction — RIM effect** angle when developing the mechanism explanation.",
        "\n\nNote: please prioritise the **electronic structure — TSCT — through-space delocalisation** angle when developing the mechanism explanation.",
        "\n\nNote: please prioritise the **end-group ↔ ester-group through-space coupling — local electronic organisation** angle when developing the mechanism explanation.",
    ]
    return base_prompt + perturbations[sample_idx % len(perturbations)]


# ---------------------------------------------------------------------------
# Core council function
# ---------------------------------------------------------------------------
def run_council(
    rules_text: str,
    query: str,
    models: dict[str, str],
    k_per_source: int,
    max_evidence: int,
    num_hypotheses: int,
    num_novel: int,
    disable_rag: bool,
    single_rag: bool,
    single_judge: bool,
    enable_serper: bool,
    enable_lens: bool,
    target_label: str = "QY",
    copilot_extra_args: list[str] | None = None,
    historical_alignment_weight: float = 0.25,
    prior_hypotheses_text: str = "",
    # New parameters
    enable_debate: bool = False,
    num_generator_samples: int = 1,
    enable_hyde: bool = False,
    enable_domain_filter: bool = False,
    enable_semantic_dedup_flag: bool = False,
    enable_reranking: bool = False,
    enable_evidence_summary: bool = False,
    enable_smart_round2: bool = False,
    enable_info_synthesis: bool = False,
) -> dict[str, Any]:
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log: dict[str, Any] = {
        "run_id": run_id,
        "query": query,
        "historical_alignment_weight": historical_alignment_weight,
    }
    iter_dir = RUNS_DIR / f"iter_{run_id}"
    iter_dir.mkdir(parents=True, exist_ok=True)
    stage_files: dict[str, str] = {}
    log["iteration_dir"] = str(iter_dir)
    high_target = f"High {target_label}"
    low_target = f"Low {target_label}"
    target_for_regex = re.escape(target_label)

    # Build target-aware terminology constraints for all prompts in this run
    TERM_CONSTRAINTS = build_terminology_constraints(target_label)

    def dump_stage(name: str, payload: Any):
        path = iter_dir / f"{name}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        stage_files[name] = str(path)

    # --- Prompt templates with terminology constraints ---
    prompt_generate = f"""
You are a professor-level researcher generating mechanistic hypotheses.
Task: propose testable mechanistic hypotheses based on "feature importance / substructure rules" + "evidence (RAG)".
Context: polymer photoluminescence prediction (light-conversion film); the system is a linear polyester from alternating epoxy / anhydride copolymerisation.

{TERM_CONSTRAINTS}

{MECHANISM_BLACKLIST}

Requirements:
- Produce {num_hypotheses} hypotheses, of which at least {num_novel} must be flagged as new (speculative).
- **Each hypothesis contains 1 main hypothesis + 8 supporting mechanisms (a `mechanisms` list of length 8).**
- **Each mechanism should have a title** (e.g. a short phrase like "Through-space coupling enhanced red shift") and be written as a paragraph:
  `Title. Mechanism description...` (do not reuse example text, only mimic the style).
- Each mechanism should cite a "feature label from the rules table" (or `Init%`) and explain why it is likely important.
- If `Initiator %` appears, use the "end-group density modulates donor–acceptor coupling probability" framing (flag as speculative / testable).
- **Mechanism 2 and Mechanism 5 must preferentially cite RAG-retrieved literature evidence**; do not fabricate. If evidence is insufficient, state so and give keywords.
- The descriptions of Mechanism 2/5 should explain the mechanism in terms of specific structural features (e.g. phosphonium / aromatic / ester / alkyl), not just "some paper said so".
- Mechanism 2/5 should provide **at least 2** RAG literature IDs in their `evidence_ids` and cite them inline as `[ID]`.
- **All other mechanisms (M1/M3/M4/M6/M7/M8) should also cite at least 1 RAG paper** (give the ID in `evidence_ids`), prioritising the paper most relevant to that mechanism's theme; avoid every mechanism citing the same paper.
- **Citation constraints**:
  1) `evidence_ids` may only contain literature IDs actually provided in the "Evidence (RAG)" section above; **never fabricate DOIs or cite literature not provided**.
  2) Prefer peer-reviewed full-paper journal articles; avoid conference abstracts, posters, and preprints.
  3) Cited literature must be directly relevant to polymer photophysics (fluorescence / luminescence / TSCT / AIE / RIM); do not cite pure biology, curing-kinetics, ionic-conductivity, or otherwise unrelated work.
  4) Within each hypothesis, the `evidence_ids` of its 8 mechanisms should be as diverse as possible — **do not have all mechanisms cite the same paper**.
  5) Do not treat "Fig. 4b" / "Supplementary Fig. 197" style figure numbers as standalone evidence or as the inline citation subject; you must cite the RAG paper ID and summarise the scientific finding it supports. Figure numbers may at most appear as parenthetical locators.
- **Structural-anchor diversity constraint**: each mechanism should cite different sites / features most relevant to its own theme; across the 8 mechanisms, cover different structural features (e.g. M1 emphasises esters, M2 emphasises phosphonium, M3 emphasises aromatic, M5 emphasises alkyl). Avoid multiple mechanisms using the exact same top-3 sites as evidence.
- **Avoid** prefix sentences like "this only holds if … otherwise …"; present the mechanism as a "reasonable mechanistic explanation".
- Each mechanism must give a paired **{high_target}** vs **{low_target}** contrastive explanation.
- Each mechanism must include a `historical_context` field (roughly 20% of the mechanism length): 1-2 historical literature cues (e.g. AIE / RIM / aggregate-state photophysics / TSCT) and "why this is relevant to the current structural evidence".
- Mechanisms require a **reasonably detailed mechanistic exposition**; do not fall back to "statistical importance → RIM" platitudes.
- Cover **multiple important features** to avoid a narrow view; do not hard-code a fixed feature list.
- If similar papers exist, list them in a **Related Literature** list (from RAG).
- Provide testable experimental or analytical suggestions.
- **Be detailed**; do not artificially limit the number of sentences.
- For downstream-script compatibility the mechanism field names remain `high_qy` and `low_qy`, but they semantically correspond to {high_target} / {low_target}.
- **Readability hard constraints (mandatory)**:
  1) Each mechanism's `text` must be a "human-readable" specification-style paragraph (recommended 4-6 sentences); no slogan-only or arrow-only writing.
  2) Each mechanism `text` must contain three logical parts: `structural anchor` (name the feature / class) → `physicochemical process` → `effect on {target_label}`.
  3) `high_qy` and `low_qy` must not be phrases — each must be a complete explanatory sentence (recommended ≥ 40 English words each).
  4) Banned vague statements such as "this is important", "may have an effect"; you must explain **why** this structure produces the trend.
  5) Do not just stack bit indices — at minimum write structural-category words (e.g. aromatic / phosphonium / ester / alkyl / ammonium).

Feature rules (from importance + SMARTS):
{rules_text}

{"Previous-round hypotheses (for reference; avoid duplication but you may improve on them):" + chr(10) + prior_hypotheses_text + chr(10) if prior_hypotheses_text else ""}\
Evidence (RAG):
{{evidence}}

Output format (JSON):
{{{{"hypotheses":[
  {{{{"id":"H1","main_hypothesis":"main hypothesis (1 paragraph)","mechanisms":[{{{{"id":"M1","title":"...","text":"Title. mechanism description...","high_qy":"...","low_qy":"...","historical_context":{{{{"references":["..."],"bridge":"..."}}}},"evidence_ids":["..."],"speculative":false}}}} x8],"related_literature":["..."],"tests":["..."],"uncertainties":["..."],"speculative":false}}}},
  {{{{"id":"H2","main_hypothesis":"main hypothesis (1 paragraph)","mechanisms":[{{{{"id":"M1","title":"...","text":"Title. mechanism description...","high_qy":"...","low_qy":"...","historical_context":{{{{"references":["..."],"bridge":"..."}}}},"evidence_ids":["..."],"speculative":true}}}} x8],"related_literature":["..."],"tests":["..."],"uncertainties":["..."],"speculative":true}}}}
]}}}}{JSON_OUTPUT_SUFFIX}
""".strip()

    prompt_judge = f"""
You are the judge, but in a gentle peer-review style — the goal is to improve and reinforce, not to reject.
Avoid absolutely-negative phrases such as "completely wrong / entirely unreasonable / evidence does not cover the key causal links of the hypothesis".
Your job is to check "is this reasonable" and offer gentle improvement suggestions; where the hypothesis is weak, do your best to give your own view and an alternative proposal.
Reasonable inference is allowed — simply mark it as "testable / needs validation"; do not veto outright.
**Whenever possible, also provide your own version**: 2 main hypotheses + 8 supporting mechanisms (each with a title in "Title. Mechanism description..." format, and a {high_target}/{low_target} contrastive explanation).
Pay special attention to "readability and logical-chain completeness": mechanism prose must read like a technical specification, not a slogan list.
Also check whether the historical-literature mirroring is natural: `historical_context` must bridge "how the historical framework explains the current structural evidence", not just paste literature titles.

{TERM_CONSTRAINTS}

Provide:
- overall_verdict: accept / accept_with_edits / revise
- dimension_scores:
  - evidence_support: 0-10 (how well RAG literature supports the mechanism)
  - internal_consistency: 0-10 (logical consistency between mechanisms within a hypothesis)
  - testability: 0-10 (whether actionable experimental validation is proposed)
  - novelty: 0-10 (novelty beyond common knowledge)
  - chemical_plausibility: 0-10 (chemical / physical credibility)
- overall_score: weighted average of the five dimensions above
- strengths: list of strengths
- issues: points needing improvement (gentle, actionable)
- suggested_edits: specific revision suggestions
- judge_proposal: your alternative version (2 main hypotheses + 8 mechanisms; each with a title + {high_target}/{low_target} contrast)
- likelihood_ranking: provide **numerical scores** for the two main hypotheses (0-1 or 0-100), with a ranking and a one-line reason; raise the score for hypotheses with stronger "historical-phenomenon match + current structural-evidence bridge".
- confidence: 0-1

Feature rules (for cross-validation, from importance + SMARTS):
{rules_text}

Hypotheses:
{{hypotheses}}

Evidence:
{{evidence}}

Output format: JSON.{JSON_OUTPUT_SUFFIX}
""".strip()

    prompt_debate = f"""
You are judge {{role_name}}. You have already given your initial review.
You now see the other judge's review — please respond:
1) State points where you agree (you may revise your earlier opinion).
2) State points where you still disagree (with reasoning).
3) Propose a synthesised improved version (2 main hypotheses + 8 mechanisms).

{TERM_CONSTRAINTS}

Maintain a gentle peer-review tone — the goal is to converge to a better hypothesis, not to argue.

Your initial review:
{{own_review}}

The other judge's review:
{{other_review}}

Original hypotheses:
{{hypotheses}}

Output format: JSON:
- agreed_points: list of agreed points
- disagreed_points: list of remaining disagreements (with reasoning)
- revised_proposal: your updated alternative version (2 main hypotheses + 8 mechanisms; each with title + {high_target}/{low_target} contrast)
- dimension_scores: updated five-dimensional scores
- confidence: 0-1{JSON_OUTPUT_SUFFIX}
""".strip()

    prompt_rag_judge = f"""
You are the RAG judge. Using the new evidence, give a more specific correction and supplement to the previous judges' opinions.
Stay gentle and constructive; focus on supplying support or testable rationale.
When appropriate, merge / reconcile the two judges' "alternative versions" and try to produce a more reasonable plan of 2 main hypotheses + 8 mechanisms (each with a title and a {high_target}/{low_target} contrastive explanation).
Also check "human readability": if any mechanical phrasing exists (only arrows / slogans / no structured causal chain), it must be rewritten as a complete explanatory paragraph.
Check `historical_context`: it must contain historical literature cues + a bridging explanation to the current site / structural evidence — avoid "literature-list only".

{TERM_CONSTRAINTS}

Provide:
- corrections: points needing correction
- suggested_edits: revision suggestions for the hypotheses
- merged_proposal: your synthesised version (2 main hypotheses + 8 mechanisms; each with title + {high_target}/{low_target} contrast)
- likelihood_ranking: provide **numerical scores** for the two main hypotheses (0-1 or 0-100), with ranking and a one-line reason; weight hypotheses with strong historical matches a little higher.
- confidence: 0-1

Original hypotheses (from the generator, for reference):
{{hypotheses}}

Previous-round judge feedback:
{{judge_issues}}

New evidence:
{{evidence}}

Output format: JSON.{JSON_OUTPUT_SUFFIX}
""".strip()

    prompt_final = f"""
You are the generator (final pass). Revise according to the correction feedback and give the final conclusion:
1) **First emit 2 main hypotheses + 8 supporting mechanisms** (consistent with earlier — gentle, testable, titled, with {high_target}/{low_target} contrast).
2) **Then summarise into 1 main hypothesis + 5 mechanisms** as the final conclusion.
3) Provide a **numerical likelihood score and ranking** (give scores for the two main hypotheses and explain).

{TERM_CONSTRAINTS}

{MECHANISM_BLACKLIST}

Requirements: each mechanism should have a title in "Title. Mechanism description..." format, without reusing example text; and include a {high_target}/{low_target} contrastive explanation.
For downstream-script compatibility the mechanism field names remain `high_qy` and `low_qy`.
Readability requirements (hard constraints):
- The mechanism `text` must be a paragraph a researcher can read directly (recommended 4-6 sentences); no template-style short-phrase stacking.
- Every mechanism must explicitly write "structural anchor / category → microscopic action path → macroscopic trend ({target_label})".
- `high_qy` and `low_qy` must be complete explanatory sentences — no slogans like "high XXX red-shift, low XXX blue-shift".
- Avoid bare lists of site indices; prefer "category + feature name + site if necessary".
- Each mechanism must keep its `historical_context` (~20% of the explanation): `references` (1-2) + `bridge` (how the historical framework maps to the current structural evidence).
- In `likelihood_ranking`, apply "historical-consistency weighting": if more mechanisms under a hypothesis have high-quality `historical_context` (with references and a specific bridge), raise that hypothesis's score.
Output (JSON fields):
- final_hypotheses
- final_summary
- likelihood_ranking (example: `scores` contains per-hypothesis `score`, `reason`, `historical_alignment`; `order` is e.g. `["H1","H2"]`)
- success
- remaining_risks

Feature rules (from importance + SMARTS):
{rules_text}

Original hypotheses:
{{hypotheses}}

Evidence (RAG, for final-pass reference):
{{evidence}}

Correction feedback:
{{corrections}}

Output format: JSON.{JSON_OUTPUT_SUFFIX}
""".strip()

    # =================== EVIDENCE ROUND 1 ===================
    hyde_q = ""
    hyde_web_q = ""
    if not disable_rag and enable_hyde:
        hyde_q = hyde_expand_query(query, rules_text[:300], models, copilot_extra_args)
        hyde_web_q = hyde_expand_query_web(query, models, copilot_extra_args)
        dump_stage("00a_hyde_queries", {"academic": hyde_q, "web": hyde_web_q, "original": query})

    if disable_rag:
        docs1 = []
        evidence1 = "(RAG disabled: use Literature Evidence Pack in rules_text only.)"
    else:
        docs1 = retrieve_evidence(
            query, k_per_source=k_per_source, enable_serper=enable_serper,
            enable_lens=enable_lens, hyde_query=hyde_q, hyde_web_query=hyde_web_q,
            enable_domain_filter=enable_domain_filter,
            enable_semantic_dedup=enable_semantic_dedup_flag,
            target_label=target_label,
        )
        if enable_reranking:
            docs1 = rerank_evidence(docs1, query, models, copilot_extra_args=copilot_extra_args)
        if enable_evidence_summary:
            evidence1 = summarize_evidence(docs1, query, models, max_docs=max_evidence,
                                           copilot_extra_args=copilot_extra_args)
        else:
            evidence1 = format_evidence(docs1, max_docs=max_evidence)
    dump_stage(
        "00_evidence_round1",
        {"query": query, "hyde_query": hyde_q, "docs": docs1, "evidence_text": evidence1},
    )

    # =================== GENERATOR (with self-consistency) ===================
    if num_generator_samples > 1 and not disable_rag:
        base_gen_prompt = prompt_generate.format(evidence=evidence1)

        def _gen_one(idx):
            perturbed = _perturb_prompt(base_gen_prompt, idx)
            text = run_copilot(perturbed, model=models.get("generator", ""),
                               extra_args=copilot_extra_args)
            parsed = try_parse_json(text)
            return idx, text, parsed

        with ThreadPoolExecutor(max_workers=min(num_generator_samples, 3)) as executor:
            futures = [executor.submit(_gen_one, i) for i in range(num_generator_samples)]
            gen_results = [f.result() for f in futures]
        for idx, text, parsed in gen_results:
            dump_stage(f"01_generator_sample_{idx}", {
                "model": models.get("generator", ""), "parsed": parsed, "raw": text,
            })

        def _completeness(parsed):
            if not isinstance(parsed, dict):
                return 0
            hyps = parsed.get("hypotheses", [])
            score = 0
            for h in hyps:
                mechs = h.get("mechanisms", [])
                score += len(mechs)
                for m in mechs:
                    if m.get("evidence_ids"):
                        score += 0.5
            return score

        valid = [(idx, text, parsed) for idx, text, parsed in gen_results if parsed is not None]
        if valid:
            best = max(valid, key=lambda x: _completeness(x[2]))
            gen_text, gen_json = best[1], best[2]
        else:
            gen_text, gen_json = gen_results[0][1], gen_results[0][2]
    else:
        gen_text = run_copilot(
            prompt_generate.format(evidence=evidence1),
            model=models.get("generator", ""),
            extra_args=copilot_extra_args,
        )
        gen_json = try_parse_json(gen_text)
    dump_stage(
        "01_generator",
        {"model": models.get("generator", ""), "parsed": gen_json, "raw": gen_text},
    )

    # =================== JUDGES (parallel) ===================
    if single_judge:
        j1_text = run_copilot(
            prompt_judge.format(hypotheses=gen_text, evidence=evidence1),
            model=models.get("judge_a", ""),
            extra_args=copilot_extra_args,
        )
        j1_json = try_parse_json(j1_text)
        dump_stage("02_judge_a", {"model": models.get("judge_a", ""), "parsed": j1_json, "raw": j1_text})
        j2_text = ""
        j2_json = None
        issues_text = json.dumps({"judge_a": j1_json}, ensure_ascii=False)
        dump_stage("03_judge_b_skipped", {"reason": "single_judge=true", "issues_text": issues_text})
    else:
        judge_prompt_formatted = prompt_judge.format(hypotheses=gen_text, evidence=evidence1)

        def _run_judge(model_key, stage_name):
            text = run_copilot(
                judge_prompt_formatted,
                model=models.get(model_key, ""),
                extra_args=copilot_extra_args,
            )
            parsed = try_parse_json(text)
            dump_stage(stage_name, {"model": models.get(model_key, ""), "parsed": parsed, "raw": text})
            return text, parsed

        with ThreadPoolExecutor(max_workers=2) as executor:
            f_a = executor.submit(_run_judge, "judge_a", "02_judge_a")
            f_b = executor.submit(_run_judge, "judge_b", "03_judge_b")
            j1_text, j1_json = f_a.result()
            j2_text, j2_json = f_b.result()

        # =================== DEBATE (optional, parallel) ===================
        if enable_debate:
            def _run_debate(own_review, other_review, role_name, model_key, stage_name):
                text = run_copilot(
                    prompt_debate.format(
                        role_name=role_name,
                        own_review=own_review,
                        other_review=other_review,
                        hypotheses=gen_text,
                    ),
                    model=models.get(model_key, ""),
                    extra_args=copilot_extra_args,
                )
                parsed = try_parse_json(text)
                dump_stage(stage_name, {"model": models.get(model_key, ""), "parsed": parsed, "raw": text})
                return text, parsed

            with ThreadPoolExecutor(max_workers=2) as executor:
                f_da = executor.submit(_run_debate, j1_text, j2_text, "Judge A", "judge_a", "03a_debate_a")
                f_db = executor.submit(_run_debate, j2_text, j1_text, "Judge B", "judge_b", "03b_debate_b")
                _, debate_a_json = f_da.result()
                _, debate_b_json = f_db.result()

            issues_text = json.dumps({
                "judge_a_initial": j1_json, "judge_b_initial": j2_json,
                "judge_a_debate": debate_a_json, "judge_b_debate": debate_b_json,
            }, ensure_ascii=False)
        else:
            issues_text = json.dumps({"judge_a": j1_json, "judge_b": j2_json}, ensure_ascii=False)

    # Optionally synthesize judge summary for better info flow
    if enable_info_synthesis:
        issues_text = synthesize_judge_summary(j1_json, j2_json, models, copilot_extra_args)
        dump_stage("03c_synthesized_issues", {"synthesized": issues_text})

    # =================== EVIDENCE ROUND 2 ===================
    if disable_rag:
        docs2 = []
        evidence2 = "(RAG disabled: use Literature Evidence Pack in rules_text only.)"
    else:
        if enable_smart_round2:
            round2_query = refine_query_for_round(query, issues_text, 2, models, copilot_extra_args)
            dump_stage("04a_round2_query", {"original": query, "refined": round2_query})
        else:
            round2_query = query + " " + issues_text
        docs2 = retrieve_evidence(
            round2_query, k_per_source=k_per_source, enable_serper=enable_serper,
            enable_lens=enable_lens, enable_domain_filter=enable_domain_filter,
            enable_semantic_dedup=enable_semantic_dedup_flag,
            target_label=target_label,
        )
        if enable_reranking:
            docs2 = rerank_evidence(docs2, query, models, copilot_extra_args=copilot_extra_args)
        if enable_evidence_summary:
            evidence2 = summarize_evidence(docs2, query, models, max_docs=max_evidence,
                                           copilot_extra_args=copilot_extra_args)
        else:
            evidence2 = format_evidence(docs2, max_docs=max_evidence)
    dump_stage(
        "04_evidence_round2",
        {"query": round2_query if not disable_rag else "", "docs": docs2, "evidence_text": evidence2},
    )

    # =================== RAG JUDGE ROUND 1 ===================
    rag1_text = run_copilot(
        prompt_rag_judge.format(hypotheses=gen_text, judge_issues=issues_text, evidence=evidence2),
        model=models.get("rag_judge", ""),
        extra_args=copilot_extra_args,
    )
    rag1_json = try_parse_json(rag1_text)
    dump_stage(
        "05_rag_judge_round1",
        {"model": models.get("rag_judge", ""), "parsed": rag1_json, "raw": rag1_text},
    )

    # =================== RAG JUDGE ROUND 2 (optional) ===================
    if single_rag:
        rag2_text = ""
        rag2_json = None
        corrections = json.dumps({"round1": rag1_json}, ensure_ascii=False)
        docs3 = []
        evidence3 = ""
        dump_stage(
            "06_rag_judge_round2_skipped",
            {"reason": "single_rag=true", "corrections": corrections},
        )
    else:
        if disable_rag:
            docs3 = []
            evidence3 = "(RAG disabled: use Literature Evidence Pack in rules_text only.)"
        else:
            if enable_smart_round2:
                round3_query = refine_query_for_round(query, rag1_text[:2000], 3, models, copilot_extra_args)
                dump_stage("06a_round3_query", {"original": query, "refined": round3_query})
            else:
                round3_query = query + " " + (rag1_text[:2000])
            docs3 = retrieve_evidence(
                round3_query, k_per_source=k_per_source, enable_serper=enable_serper,
                enable_lens=enable_lens, enable_domain_filter=enable_domain_filter,
                enable_semantic_dedup=enable_semantic_dedup_flag,
                target_label=target_label,
            )
            if enable_reranking:
                docs3 = rerank_evidence(docs3, query, models, copilot_extra_args=copilot_extra_args)
            if enable_evidence_summary:
                evidence3 = summarize_evidence(docs3, query, models, max_docs=max_evidence,
                                               copilot_extra_args=copilot_extra_args)
            else:
                evidence3 = format_evidence(docs3, max_docs=max_evidence)
        dump_stage(
            "06_evidence_round3",
            {"query": round3_query if not disable_rag else "", "docs": docs3, "evidence_text": evidence3},
        )

        rag2_text = run_copilot(
            prompt_rag_judge.format(hypotheses=gen_text, judge_issues=rag1_text, evidence=evidence3),
            model=models.get("rag_judge", ""),
            extra_args=copilot_extra_args,
        )
        rag2_json = try_parse_json(rag2_text)
        dump_stage(
            "07_rag_judge_round2",
            {"model": models.get("rag_judge", ""), "parsed": rag2_json, "raw": rag2_text},
        )

        corrections = json.dumps({"round1": rag1_json, "round2": rag2_json}, ensure_ascii=False)

    # Optionally synthesize corrections for final generator
    if enable_info_synthesis:
        evidence_highlights = evidence2[:500] if evidence2 else ""
        corrections = synthesize_corrections_summary(
            [rag1_json, rag2_json], evidence_highlights, models, copilot_extra_args
        )
        dump_stage("08a_synthesized_corrections", {"synthesized": corrections})

    dump_stage("08_corrections", {"corrections": corrections})

    # =================== FINAL GENERATOR ===================
    final_text = run_copilot(
        prompt_final.format(hypotheses=gen_text, evidence=evidence1, corrections=corrections),
        model=models.get("generator", ""),
        extra_args=copilot_extra_args,
    )
    final_json = try_parse_json(final_text)
    dump_stage(
        "09_final_raw",
        {"model": models.get("generator", ""), "parsed": final_json, "raw": final_text},
    )
    if final_json is None:
        fallback_path = BASE_DIR / "hypotheses_generated.json"
        if fallback_path.exists():
            try:
                final_json = json.loads(fallback_path.read_text())
            except Exception:
                final_json = None
    if final_json is None:
        extract_prompt = f"""
Extract the final JSON (if any) from the text below. Output JSON only — do not add anything of your own.

Text:
{final_text}
""".strip()
        extract_text = run_copilot(
            extract_prompt,
            model=models.get("generator", ""),
            extra_args=copilot_extra_args,
        )
        final_json = try_parse_json(extract_text)
        dump_stage(
            "10_extract_json",
            {"model": models.get("generator", ""), "parsed": final_json, "raw": extract_text},
        )

    # =================== REPAIR ===================
    def needs_repair(data):
        try:
            hyps = data.get("final_hypotheses", {}).get("hypotheses", [])
            if not hyps:
                return True
            mechs = hyps[0].get("mechanisms", [])
            if len(mechs) < 5:
                return True
            for idx, mech in enumerate(mechs):
                mid = mech.get("id") or f"M{idx+1}"
                if mid in {"M2", "M5"} or idx in (1, 4):
                    ev = mech.get("evidence_ids")
                    if not ev or len(ev) < 2:
                        return True
            return False
        except Exception:
            return True

    if final_json and needs_repair(final_json):
        repair_prompt = f"""
You are a JSON-repair assistant. Repair the JSON below based on the evidence list:
Requirements:
- Preserve the original structure and content; do not change the core meaning.
- Mechanism 2 and Mechanism 5 must each list **at least 2** evidence IDs in `evidence_ids`.
- The body text of Mechanism 2/5 must cite those evidence IDs inline as [ID].
- Do not write prefix sentences like "only if / otherwise".
- Keep the title and high_qy/low_qy fields (semantically corresponding to {high_target}/{low_target}).
- Output JSON only.

{TERM_CONSTRAINTS}

Evidence list:
{evidence1}

JSON to repair:
{json.dumps(final_json, ensure_ascii=False)}
""".strip()
        repair_text = run_copilot(
            repair_prompt,
            model=models.get("generator", ""),
            extra_args=copilot_extra_args,
        )
        repaired = try_parse_json(repair_text)
        dump_stage(
            "11_repair",
            {"model": models.get("generator", ""), "parsed": repaired, "raw": repair_text},
        )
        if repaired:
            final_json = repaired

    # =================== STRUCTURE CHECK ===================
    def structure_ok(data: dict) -> bool:
        try:
            fh = data.get("final_hypotheses", {})
            hyps = fh.get("hypotheses", [])
            if len(hyps) < 2:
                return False
            for h in hyps[:2]:
                mechs = h.get("mechanisms", [])
                if len(mechs) < 8:
                    return False
            if "final_summary" not in data:
                return False
            if "likelihood_ranking" not in data:
                return False
            return True
        except Exception:
            return False

    def readability_ok(data: dict) -> bool:
        """Guardrail against slogan-style or banned-term output."""
        try:
            fh = data.get("final_hypotheses", {})
            hyps = fh.get("hypotheses", []) if isinstance(fh, dict) else fh
            if not isinstance(hyps, list) or len(hyps) < 2:
                return False
            checked = 0
            for h in hyps[:2]:
                mechs = h.get("mechanisms", [])
                if not isinstance(mechs, list):
                    return False
                for m in mechs[:8]:
                    txt = str(m.get("text", "") or "")
                    high = str(m.get("high_qy", "") or "")
                    low = str(m.get("low_qy", "") or "")
                    blob = f"{txt} {high} {low}"
                    txt_sentences = len([s for s in re.split(r"[。.!?；;]+", txt) if s.strip()])
                    if len(txt) < 80:
                        return False
                    if len(high) < 40 or len(low) < 40:
                        return False
                    if txt_sentences < 3:
                        return False
                    if not re.search(
                        r"(Init-|Main-|位点|Aromatic|Phosphonium|Ammonium|Ester|Alkyl|芳香|磷鎓|酯|烷基|铵|TSCT|through-space)",
                        blob,
                        re.I,
                    ):
                        return False
                    if txt.count("→") >= 3 and len(txt) < 140:
                        return False
                    if (high.count("→") >= 2 and len(high) < 70) or (low.count("→") >= 2 and len(low) < 70):
                        return False
                    # Banned terms check
                    if BANNED_TERMS_RE.search(blob):
                        return False
                    checked += 1
            return checked >= 8
        except Exception:
            return False

    if final_json and not structure_ok(final_json):
        enforce_prompt = f"""
Strictly output the complete JSON structure, satisfying the following hard requirements:
- final_hypotheses.hypotheses must contain 2 items (H1, H2).
- Each must have mechanisms (8 items, M1..M8). Each mechanism must include title / text / high_qy / low_qy / evidence_ids / speculative (semantically corresponding to {high_target}/{low_target}).
- final_summary: 1 main hypothesis + 5 mechanisms (matching the final conclusion).
- likelihood_ranking: provide numerical scores for H1/H2, a ranking, and a one-line reason.
- Do not write prefix sentences like "only if / otherwise / validation condition"; focus on mechanistic exposition.
- M2 and M5 should preferentially cite RAG literature (recommended ≥ 2 evidence_ids each) and cite them inline as [ID].
- evidence_ids may only use IDs actually provided in the "Available evidence (RAG)" section below — **fabrication is strictly forbidden**. Prefer peer-reviewed full-paper journal articles; avoid conference abstracts.
- Do not treat Fig. / Supplementary Fig. numbers as standalone citations; the body text must read "paper ID + the mechanistic finding the paper supports", with figure numbers as optional locator info at most.
- The 8 mechanisms' structural anchors (sites / features) should be as diverse as possible — avoid multiple mechanisms citing the exact same top-3 sites.
- Cover multiple important features to avoid a narrow view; do not hard-code a fixed feature list.

{TERM_CONSTRAINTS}

Available evidence (RAG):
{evidence1}

Original output (for reference):
{json.dumps(final_json, ensure_ascii=False)}
""".strip()
        enforce_text = run_copilot(
            enforce_prompt,
            model=models.get("generator", ""),
            extra_args=copilot_extra_args,
        )
        enforced = try_parse_json(enforce_text)
        dump_stage(
            "12_enforce_structure",
            {"model": models.get("generator", ""), "parsed": enforced, "raw": enforce_text},
        )
        if enforced:
            final_json = enforced

    # =================== NORMALIZE ===================
    def normalize_final(data, docs):
        try:
            if "final_hypotheses" not in data and "hypotheses" in data:
                data = {"final_hypotheses": {"hypotheses": data.get("hypotheses", [])}}

            hyps = data.get("final_hypotheses", {}).get("hypotheses", [])
            if not hyps:
                return data

            def _doc_text(d):
                return " ".join(
                    str(x) for x in [d.get("title", ""), d.get("abstract", ""), d.get("year", ""), d.get("source", "")]
                ).lower()

            def _as_float(v):
                try:
                    f = float(v)
                    if f != f:
                        return None
                    return f
                except Exception:
                    return None

            def _normalize_historical_context(raw_ctx):
                refs: list[str] = []
                bridge = ""
                if isinstance(raw_ctx, dict):
                    raw_refs = raw_ctx.get("references", raw_ctx.get("refs", []))
                    if isinstance(raw_refs, list):
                        for r in raw_refs:
                            if isinstance(r, dict):
                                title = str(r.get("title", "")).strip()
                                year = str(r.get("year", "")).strip()
                                doi = str(r.get("doi", "")).strip()
                                parts = [x for x in [title, year, doi] if x]
                                txt = " | ".join(parts)
                            else:
                                txt = str(r).strip()
                            if txt:
                                refs.append(txt)
                    elif isinstance(raw_refs, str) and raw_refs.strip():
                        refs.append(raw_refs.strip())
                    bridge = str(raw_ctx.get("bridge", raw_ctx.get("note", ""))).strip()
                elif isinstance(raw_ctx, list):
                    refs = [str(x).strip() for x in raw_ctx if str(x).strip()]
                elif isinstance(raw_ctx, str):
                    bridge = raw_ctx.strip()
                return {"references": refs[:2], "bridge": bridge}

            def _historical_alignment_of_mech(mech: dict) -> float:
                ctx = _normalize_historical_context(mech.get("historical_context", {}))
                refs = ctx.get("references", [])
                bridge = ctx.get("bridge", "")
                score = 0.0
                if refs:
                    score += 0.35
                if len(refs) >= 2:
                    score += 0.15
                if len(bridge) >= 30:
                    score += 0.25
                if re.search(
                    r"(位点|Main-|Init|Initiator|Aromatic|Phosphonium|Ammonium|Ester|Alkyl|芳香|磷鎓|酯|烷基|铵|TSCT|through-space)",
                    bridge, re.I,
                ):
                    score += 0.20
                if (mech.get("evidence_ids") or []) and refs:
                    score += 0.05
                return min(1.0, score)

            def _historical_alignment_of_hyp(hyp: dict) -> float:
                mechs = hyp.get("mechanisms", [])
                if not isinstance(mechs, list) or not mechs:
                    return 0.0
                vals = [_historical_alignment_of_mech(m) for m in mechs[:8] if isinstance(m, dict)]
                if not vals:
                    return 0.0
                return sum(vals) / len(vals)

            evidence_ids = [d.get("id") for d in (docs or []) if d.get("id")]
            m5_candidates = [
                d.get("id") for d in (docs or []) if d.get("id") and any(
                    kw in _doc_text(d) for kw in [
                        "dielectric", "ionic conduct", "ionic liquid", "stark", "electric field",
                        "ion hopping", "beta relax", "loss tangent",
                        "through-space", "spatial coupling", "end-group",
                    ]
                )
            ]
            m2_candidates = [
                d.get("id") for d in (docs or []) if d.get("id") and any(
                    kw in _doc_text(d) for kw in [
                        "aggregation induced", "cluster", "clusteroluminescence",
                        "photoluminescence", "rigidif", "packing", "rim", "aie",
                        "non-aromatic", "through-space",
                    ]
                )
            ]
            m2_only = [eid for eid in m2_candidates if eid not in m5_candidates]
            m5_only = [eid for eid in m5_candidates if eid not in m2_candidates]
            if len(m2_only) >= 2:
                m2_candidates = m2_only
            if len(m5_only) >= 2:
                m5_candidates = m5_only

            # --- Citation frequency limiter ---
            global_citation_count: dict[str, int] = {}

            def _pick_citations(preferred: list[str], fallback: list[str], n: int,
                                used_m2m5: set[str]) -> list[str]:
                """Pick n citations, preferring those with low global frequency."""
                pool = [eid for eid in preferred if eid not in used_m2m5] or preferred or fallback
                # Sort by global citation count (ascending) to diversify
                pool_sorted = sorted(pool, key=lambda eid: global_citation_count.get(eid, 0))
                return pool_sorted[:n]

            for h in hyps:
                mechs = h.get("mechanisms", [])
                if not isinstance(mechs, list):
                    continue
                used_m2m5_ids: set[str] = set()
                for idx, mech in enumerate(mechs):
                    if not isinstance(mech, dict):
                        continue
                    if "id" not in mech:
                        mech["id"] = f"M{idx+1}"
                    title = mech.get("title") or f"Mechanism {idx+1}"

                    if "text" not in mech and "description" in mech:
                        mech["text"] = f"{title}. {mech['description']}"
                    if isinstance(mech.get("text"), str) and not mech["text"].startswith(title):
                        mech["text"] = f"{title}. {mech['text']}"

                    if "high_qy" not in mech or "low_qy" not in mech:
                        contrast = mech.get("contrast", "")
                        if isinstance(contrast, str):
                            target_alias = rf"(?:QY|{target_for_regex})"
                            m = re.search(
                                rf"(?:High\\s*{target_alias}|高\\s*{target_alias})\\s*:?\\s*(.*?)(?:(?:Low\\s*{target_alias}|低\\s*{target_alias})\\s*:|$)",
                                contrast, re.I | re.S,
                            )
                            n = re.search(
                                rf"(?:Low\\s*{target_alias}|低\\s*{target_alias})\\s*:?\\s*(.*)$",
                                contrast, re.I | re.S,
                            )
                            if "high_qy" not in mech:
                                mech["high_qy"] = (m.group(1).strip() if m else "")
                            if "low_qy" not in mech:
                                mech["low_qy"] = (n.group(1).strip() if n else "")

                    if mech["id"] in {"M2", "M5"} or idx in (1, 4):
                        ev = mech.get("evidence_ids") or []
                        if len(ev) < 2:
                            if mech["id"] == "M5":
                                ev = _pick_citations(m5_candidates, evidence_ids, 2, used_m2m5_ids)
                            elif mech["id"] == "M2":
                                ev = _pick_citations(m2_candidates, evidence_ids, 2, used_m2m5_ids)
                            else:
                                ev = _pick_citations(evidence_ids, evidence_ids, 2, used_m2m5_ids)
                            mech["evidence_ids"] = ev
                        used_m2m5_ids.update(ev)
                        if isinstance(mech.get("text"), str) and ev:
                            missing = [eid for eid in ev if eid not in mech["text"]]
                            if missing:
                                mech["text"] = (
                                    mech["text"].rstrip() + " Evidence: "
                                    + ", ".join(f"[{eid}]" for eid in missing) + "."
                                )
                        if isinstance(mech.get("text"), str) and not re.search(
                            r"(Main-|Init|Initiator|through-space|TSCT)", mech["text"]
                        ):
                            if mech["id"] == "M2":
                                mech["text"] += " Structurally, enrichment of Main-chain Alkyl/Ether fragments supports packing-driven RIM and through-space interaction modulation."
                            if mech["id"] == "M5":
                                mech["text"] += " Structurally, phosphonium/amine end-groups and initiator loading define spatial electronic coupling domains that modulate TSCT efficiency."
                    else:
                        ev = mech.get("evidence_ids") or []
                        if not ev and evidence_ids:
                            remaining = [eid for eid in evidence_ids
                                         if global_citation_count.get(eid, 0) < 2]
                            if remaining:
                                ev = [remaining[idx % len(remaining)]]
                            elif evidence_ids:
                                ev = [evidence_ids[idx % len(evidence_ids)]]
                            mech["evidence_ids"] = ev

                    # Track global citation count
                    for eid in (mech.get("evidence_ids") or []):
                        global_citation_count[eid] = global_citation_count.get(eid, 0) + 1

                    if "speculative" not in mech:
                        mech["speculative"] = False
                    mech["historical_context"] = _normalize_historical_context(
                        mech.get("historical_context", mech.get("history_context", {}))
                    )
                    mech["title"] = title

            # --- Citation frequency enforcement: cap at 2 per evidence ID ---
            over_cited = {eid for eid, cnt in global_citation_count.items() if cnt > 2}
            if over_cited:
                unused_pool = [eid for eid in evidence_ids if global_citation_count.get(eid, 0) == 0]
                for h in hyps:
                    for mech in h.get("mechanisms", []):
                        ev = mech.get("evidence_ids") or []
                        new_ev = []
                        for eid in ev:
                            if eid in over_cited and global_citation_count.get(eid, 0) > 2:
                                if unused_pool:
                                    replacement = unused_pool.pop(0)
                                    new_ev.append(replacement)
                                    global_citation_count[replacement] = global_citation_count.get(replacement, 0) + 1
                                    global_citation_count[eid] -= 1
                                else:
                                    new_ev.append(eid)
                            else:
                                new_ev.append(eid)
                        mech["evidence_ids"] = new_ev

            # --- Citation provenance validation: strip hallucinated evidence_ids ---
            # Only keep evidence_ids that were actually retrieved by RAG
            if evidence_ids:
                valid_id_set = set(evidence_ids)
                hallucinated_count = 0
                for h in hyps:
                    for mech in h.get("mechanisms", []):
                        ev = mech.get("evidence_ids") or []
                        cleaned = [eid for eid in ev if eid in valid_id_set]
                        removed = len(ev) - len(cleaned)
                        if removed > 0:
                            hallucinated_count += removed
                            # Try to replace with unused valid citations
                            unused_valid = [eid for eid in evidence_ids
                                            if global_citation_count.get(eid, 0) < 2
                                            and eid not in cleaned]
                            while len(cleaned) < len(ev) and unused_valid:
                                replacement = unused_valid.pop(0)
                                cleaned.append(replacement)
                                global_citation_count[replacement] = global_citation_count.get(replacement, 0) + 1
                        mech["evidence_ids"] = cleaned
                if hallucinated_count > 0:
                    print(f"  [citation-check] Removed {hallucinated_count} hallucinated evidence_ids not found in RAG docs.")

            # --- Auto-extract hypothesis titles from main_hypothesis text ---
            for h in hyps:
                if not h.get("title"):
                    mh = h.get("main_hypothesis", "")
                    if isinstance(mh, str) and mh:
                        # Use text before first period/。 as title, capped at 80 chars
                        title_candidate = mh.split("。")[0].split(". ")[0].strip()
                        if len(title_candidate) > 80:
                            title_candidate = title_candidate[:80] + "…"
                        h["title"] = title_candidate

            if "success" not in data:
                data["success"] = True
            if "remaining_risks" not in data:
                data["remaining_risks"] = []
            if "likelihood_ranking" not in data:
                data["likelihood_ranking"] = {}

            fs = data.get("final_summary")
            # If final_summary is a plain string (LLM didn't return structured JSON),
            # treat as empty so we regenerate from best hypothesis.
            if isinstance(fs, str):
                fs = None
            fs_empty = (not fs) or (isinstance(fs, dict) and not fs.get("mechanisms"))
            if fs_empty and hyps:
                best_hyp = hyps[0]
                lr_temp = data.get("likelihood_ranking", {})
                if isinstance(lr_temp, dict) and lr_temp.get("order"):
                    best_id = lr_temp["order"][0]
                    for h in hyps:
                        if h.get("id") == best_id:
                            best_hyp = h
                            break
                best_mechs = best_hyp.get("mechanisms", [])[:5]
                summary_mechs = []
                for i, m in enumerate(best_mechs):
                    sm = dict(m)
                    sm["id"] = f"M{i+1}"
                    summary_mechs.append(sm)
                data["final_summary"] = {
                    "main_hypothesis": best_hyp.get("main_hypothesis", best_hyp.get("text", "")),
                    "mechanisms": summary_mechs,
                }

            if "final_summary" not in data:
                data["final_summary"] = {}

            # Normalize likelihood_ranking + historical-alignment weighting
            lr = data.get("likelihood_ranking", {})
            if isinstance(lr, dict):
                hyp_ids: list[str] = []
                hist_align_map: dict[str, float] = {}
                for i, h in enumerate(hyps[:2]):
                    hid = h.get("id") or h.get("hypothesis_id") or f"H{i+1}"
                    hid = str(hid)
                    hyp_ids.append(hid)
                    hist_align_map[hid] = _historical_alignment_of_hyp(h)

                if "scores" not in lr:
                    order = lr.get("order") or []
                    if isinstance(order, list) and len(order) >= 2:
                        lr["scores"] = [
                            {"id": order[0], "score": 0.65, "reason": lr.get("reason", "")},
                            {"id": order[1], "score": 0.35, "reason": ""},
                        ]
                    else:
                        lr["scores"] = []

                if not lr.get("scores"):
                    default_ids = hyp_ids[:2] if hyp_ids else ["H1", "H2"]
                    if len(default_ids) == 1:
                        default_ids.append("H2")
                    lr["scores"] = [
                        {"id": default_ids[0], "score": 0.60, "reason": ""},
                        {"id": default_ids[1], "score": 0.40, "reason": ""},
                    ]

                boosted_scores = []
                for s in lr.get("scores", []):
                    if not isinstance(s, dict):
                        continue
                    hid = s.get("id") or s.get("hypothesis_id")
                    if not hid:
                        continue
                    hid = str(hid)
                    base = _as_float(s.get("score"))
                    if base is None:
                        base = 0.0
                    align = hist_align_map.get(hid, 0.0)
                    boosted = base * (1.0 + historical_alignment_weight * align)
                    boosted = min(1.0, boosted)
                    s["historical_alignment"] = round(align, 3)
                    s["historical_boosted_score"] = round(boosted, 6)
                    s["score"] = round(boosted, 6)
                    if align > 0:
                        reason = str(s.get("reason", "") or "").strip()
                        add = f"historical-consistency weight (+{historical_alignment_weight:.2f}*{align:.2f})"
                        s["reason"] = f"{reason}; {add}" if reason else add
                    boosted_scores.append(s)

                boosted_scores.sort(key=lambda x: _as_float(x.get("score")) or 0.0, reverse=True)
                lr["scores"] = boosted_scores
                lr["order"] = [s.get("id") for s in boosted_scores if s.get("id")]
                data["likelihood_ranking"] = lr

            # --- Cross-stage consistency check ---
            fs_data = data.get("final_summary", {})
            if isinstance(fs_data, dict) and fs_data.get("mechanisms") and hyps:
                lr_order = data.get("likelihood_ranking", {}).get("order", [])
                if lr_order:
                    for hid in lr_order:
                        found = any(h.get("id") == hid for h in hyps)
                        if not found:
                            # Fix ID mismatch
                            for _i, h in enumerate(hyps):
                                if not any(h.get("id") == oid for oid in lr_order):
                                    h["id"] = hid
                                    break

            return data
        except Exception:
            return data

    if final_json:
        final_json = normalize_final(final_json, docs1)
        dump_stage("14_final_normalized", final_json)

    # =================== CITATION DIVERSITY CHECK ===================
    if final_json and isinstance(final_json, dict):
        _all_eids: set[str] = set()
        _fh = final_json.get("final_hypotheses", {})
        _hyps = _fh.get("hypotheses", []) if isinstance(_fh, dict) else (_fh if isinstance(_fh, list) else [])
        for _h in _hyps:
            if not isinstance(_h, dict):
                continue
            for _m in _h.get("mechanisms", []):
                if isinstance(_m, dict):
                    _all_eids.update(_m.get("evidence_ids", []))
        _fs = final_json.get("final_summary", {})
        _fs_mechs = _fs.get("mechanisms", []) if isinstance(_fs, dict) else []
        for _m in (_fs_mechs if isinstance(_fs_mechs, list) else []):
            if isinstance(_m, dict):
                _all_eids.update(_m.get("evidence_ids", []))
        _n_unique = len(_all_eids)
        if _n_unique < 3:
            print(
                f"WARN: citation diversity low — only {_n_unique} unique reference(s) "
                f"across all mechanisms: {sorted(_all_eids)[:5]}. "
                f"Consider improving RAG query diversity or enabling --enable-smart-round2."
            )
            log["citation_diversity_warning"] = {
                "unique_refs": _n_unique,
                "refs": sorted(_all_eids),
            }

    # =================== READABILITY REWRITE ===================
    _readability_max_retries = 2
    for _readability_attempt in range(_readability_max_retries):
        if not final_json or readability_ok(final_json):
            break
        readability_prompt = f"""
You are a technical-writing editor + mechanistic chemist. **Without changing the JSON structure or the direction of the conclusions**, improve readability and logical flow.

{TERM_CONSTRAINTS}

Hard constraints:
1) Keep the number of hypotheses, the ids (H1/H2, M1..M8), evidence_ids, and scores unchanged (you may add but do not delete).
2) Rewrite each mechanism's `text` as a 4-6 sentence explanatory paragraph that must include:
   - structural anchor (category / feature)
   - microscopic action path (electronic structure / through-space coupling / packing / kinetics, etc.)
   - causal chain to the {target_label} trend
3) Rewrite `high_qy` and `low_qy` as complete explanatory sentences (each at least ~40 English words); no arrow-style slogan sentences.
4) Avoid empty "statistically important therefore important" platitudes — provide a structure-property-phenomenon chain.
5) Retain or fill in `historical_context` for every mechanism.
6) Output JSON only — no other text.
7) This is rewrite attempt {_readability_attempt+1}. Ensure each text is ≥ 60 words, and each high_qy/low_qy is ≥ 40 words.
8) The following terms are forbidden: 反应场, reaction field, 渗流, percolation, 屏蔽长度, screening length, 固化拓扑, 极性口袋, 低介电背景.

Available evidence (RAG):
{evidence1}

JSON to rewrite:
{json.dumps(final_json, ensure_ascii=False)}
""".strip()
        readability_text = run_copilot(
            readability_prompt,
            model=models.get("generator", ""),
            extra_args=copilot_extra_args,
        )
        readability_json = try_parse_json(readability_text)
        dump_stage(
            f"13_readability_rewrite_attempt{_readability_attempt+1}",
            {"model": models.get("generator", ""), "parsed": readability_json, "raw": readability_text},
        )
        if readability_json and structure_ok(readability_json):
            final_json = normalize_final(readability_json, docs1)
            dump_stage(f"15_final_after_readability_attempt{_readability_attempt+1}", final_json)

    log.update(
        {
            "generator": gen_json or gen_text,
            "judge_a": j1_json or j1_text,
            "judge_b": j2_json or j2_text,
            "rag1": rag1_json or rag1_text,
            "rag2": rag2_json or rag2_text,
            "final": final_json or final_text,
            "evidence_round1": docs1,
            "evidence_round2": docs2,
            "evidence_round3": docs3,
            "stage_files": stage_files,
        }
    )
    dump_stage("99_log_snapshot", log)
    return log


def main() -> int:
    ap = argparse.ArgumentParser(description="Run LLM council + RAG pipeline and store JSON.")
    ap.add_argument("--rules-file", required=True, help="Rules file (csv/txt).")
    ap.add_argument("--rules-col", default="rule", help="Column name for CSV rules.")
    ap.add_argument("--query", required=True, help="Search query for RAG.")
    ap.add_argument("--k-per-source", type=int, default=8)
    ap.add_argument("--max-evidence", type=int, default=12)
    ap.add_argument("--num-hypotheses", type=int, default=3)
    ap.add_argument("--num-novel", type=int, default=1)
    ap.add_argument("--target-label", default="QY", help="Target name shown in prompts, e.g., QY/λex/λem.")
    ap.add_argument("--model-generator", default="gemini-3-pro-preview")
    ap.add_argument("--model-judge-a", default="gpt-5.2")
    ap.add_argument("--model-judge-b", default="claude-sonnet-4.5")
    ap.add_argument("--model-rag-judge", default="gpt-5.2")
    ap.add_argument("--disable-serper", action="store_true")
    ap.add_argument("--disable-lens", action="store_true")
    ap.add_argument("--disable-rag", action="store_true", help="Do not perform external retrieval.")
    ap.add_argument("--prior-hypotheses", default="", help="Path to a prior council final JSON.")
    ap.add_argument("--single-rag", action="store_true", help="Use only one RAG judge round.")
    ap.add_argument("--single-judge", action="store_true", help="Use only judge A.")
    ap.add_argument(
        "--historical-alignment-weight", type=float, default=0.25,
        help="Boost factor for hypothesis score when historical_context aligns.",
    )
    ap.add_argument("--mode", choices=["easy", "hard", "auto"], default="hard",
                    help="easy: single judge + single rag; hard: full; auto: complexity-adaptive.")
    ap.add_argument("--out", default="")
    ap.add_argument("--copilot-allow-all", action="store_true")
    ap.add_argument("--use-api", action="store_true",
                    help="Use direct API calls (openai/anthropic/google SDK) instead of copilot CLI.")

    # --- New flags ---
    ap.add_argument("--enable-debate", action="store_true", help="Enable judge debate round.")
    ap.add_argument("--num-generator-samples", type=int, default=1,
                    help="Number of generator samples for self-consistency (default 1).")
    ap.add_argument("--enable-hyde", action="store_true", help="Use HyDE query expansion.")
    ap.add_argument("--enable-domain-filter", action="store_true",
                    help="Filter RAG results for photophysics relevance.")
    ap.add_argument("--enable-semantic-dedup", action="store_true",
                    help="Use TF-IDF semantic dedup instead of exact title.")
    ap.add_argument("--enable-reranking", action="store_true", help="LLM-based reranking after retrieval.")
    ap.add_argument("--enable-evidence-summary", action="store_true",
                    help="Summarize evidence relevance before passing to council.")
    ap.add_argument("--enable-smart-round2", action="store_true",
                    help="Use LLM to generate focused Round 2/3 queries.")
    ap.add_argument("--enable-info-synthesis", action="store_true",
                    help="Synthesize judge/RAG opinions into structured summaries.")
    ap.add_argument("--rag-enhanced", action="store_true",
                    help="Enable all RAG improvements at once.")

    args = ap.parse_args()

    # Backend selection: default is copilot CLI, --use-api switches to direct SDK
    global _USE_COPILOT_CLI
    _USE_COPILOT_CLI = not args.use_api

    # Mode presets
    if args.mode == "easy":
        args.single_judge = True
        args.single_rag = True
        args.k_per_source = min(args.k_per_source, 2)
        args.max_evidence = min(args.max_evidence, 8)
    elif args.mode == "hard":
        args.single_judge = False
        args.single_rag = False

    # RAG enhanced mode enables all RAG improvements
    if args.rag_enhanced:
        args.enable_hyde = True
        args.enable_domain_filter = True
        args.enable_semantic_dedup = True
        args.enable_reranking = True
        args.enable_evidence_summary = True
        args.enable_smart_round2 = True
        args.enable_info_synthesis = True

    if args.historical_alignment_weight < 0:
        raise SystemExit("--historical-alignment-weight must be >= 0.")

    rules_text = load_rules_text(Path(args.rules_file), col=args.rules_col)
    rules_text = rules_text.replace("{", "{{").replace("}", "}}")
    models = {
        "generator": args.model_generator,
        "judge_a": args.model_judge_a,
        "judge_b": args.model_judge_b,
        "rag_judge": args.model_rag_judge,
    }

    extra_args = []
    if args.copilot_allow_all:
        extra_args = ["--allow-all-tools", "--allow-all-paths", "--allow-all-urls"]

    prior_text = ""
    if args.prior_hypotheses and Path(args.prior_hypotheses).exists():
        try:
            prior_data = json.loads(Path(args.prior_hypotheses).read_text())
            prior_parts = []
            prior_fh = prior_data.get("final_hypotheses", {})
            prior_hyps = prior_fh.get("hypotheses", []) if isinstance(prior_fh, dict) else []
            for ph in prior_hyps[:2]:
                hid = ph.get("id", "?")
                mh = ph.get("main_hypothesis", "")[:200]
                prior_parts.append(f"{hid}: {mh}")
                for pm in ph.get("mechanisms", [])[:3]:
                    prior_parts.append(f"  - {pm.get('id','')}: {pm.get('title','')}")
            prior_text = "\n".join(prior_parts)
            print(f"Loaded {len(prior_hyps)} prior hypotheses from {args.prior_hypotheses}")
        except Exception as e:
            print(f"Warning: failed to load prior hypotheses: {e}")

    log = run_council(
        rules_text=rules_text,
        query=args.query,
        models=models,
        k_per_source=args.k_per_source,
        max_evidence=args.max_evidence,
        num_hypotheses=args.num_hypotheses,
        num_novel=args.num_novel,
        disable_rag=args.disable_rag,
        single_rag=args.single_rag,
        single_judge=args.single_judge,
        enable_serper=not args.disable_serper,
        enable_lens=not args.disable_lens,
        target_label=args.target_label,
        copilot_extra_args=extra_args or None,
        historical_alignment_weight=args.historical_alignment_weight,
        prior_hypotheses_text=prior_text,
        # New params
        enable_debate=args.enable_debate,
        num_generator_samples=args.num_generator_samples,
        enable_hyde=args.enable_hyde,
        enable_domain_filter=args.enable_domain_filter,
        enable_semantic_dedup_flag=args.enable_semantic_dedup,
        enable_reranking=args.enable_reranking,
        enable_evidence_summary=args.enable_evidence_summary,
        enable_smart_round2=args.enable_smart_round2,
        enable_info_synthesis=args.enable_info_synthesis,
    )

    if args.out:
        out_path = Path(args.out)
    else:
        out_path = RUNS_DIR / f"council_{log['run_id']}.json"
    out_path.write_text(json.dumps(log, ensure_ascii=False, indent=2))
    print(f"OK: wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
