from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

logger = logging.getLogger(__name__)

# Explicit misspellings only — never fuzzy-replace arbitrary English words.
TYPO_MAP: dict[str, str] = {
    "monitisation": "monetization",
    "monitisaton": "monetization",
    "monetisation": "monetization",
    "monetizaton": "monetization",
    "monetizition": "monetization",
    "monitization": "monetization",
    "monetizeation": "monetization",
    "monetising": "monetizing",
    "stratergies": "strategies",
    "stratergy": "strategy",
    "stratagies": "strategies",
    "stratagy": "strategy",
    "stategy": "strategy",
    "buisness": "business",
    "bussiness": "business",
    "busines": "business",
    "costumers": "customers",
    "costumer": "customer",
    "custmers": "customers",
    "advertizing": "advertising",
    "advertisment": "advertisement",
    "aquasition": "acquisition",
    "aquisition": "acquisition",
    "acquistion": "acquisition",
    "persuation": "persuasion",
    "subscribtion": "subscription",
    "subscripion": "subscription",
    "priccing": "pricing",
    "guarentee": "guarantee",
    "guaranty": "guarantee",
    "leveragee": "leverage",
    "leveridge": "leverage",
    "framwork": "framework",
    "framewok": "framework",
    "framewrok": "framework",
    "constrant": "constraint",
    "constriant": "constraint",
    "bottelneck": "bottleneck",
    "botleneck": "bottleneck",
    "recomend": "recommend",
    "recomendation": "recommendation",
    "sucess": "success",
    "succes": "success",
    "proffit": "profit",
    "profitt": "profit",
    "revenu": "revenue",
    "revnue": "revenue",
    "marketting": "marketing",
    "markering": "marketing",
    "closinig": "closing",
    "upsellling": "upselling",
    "leadmagnet": "lead magnet",
    "valeu": "value",
    "equasion": "equation",
    "equasion": "equation",
    "ofer": "offer",
    "ofers": "offers",
    "bild": "build",
    "whats": "what's",
}

# Domain targets for *conservative* fuzzy correction of unknown tokens only.
DOMAIN_TARGETS = sorted(
    {
        "monetization",
        "monetize",
        "strategy",
        "strategies",
        "business",
        "customer",
        "customers",
        "offer",
        "offers",
        "pricing",
        "advertising",
        "acquisition",
        "revenue",
        "profit",
        "upsell",
        "continuity",
        "subscription",
        "guarantee",
        "framework",
        "constraint",
        "bottleneck",
        "leverage",
        "equation",
        "persuasion",
        "conversion",
        "marketing",
        "lifetime",
    }
)

# Never rewrite these — common English / query glue words.
PROTECTED = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on",
    "for", "and", "or", "my", "me", "i", "you", "your", "our", "with", "about",
    "from", "this", "that", "it", "as", "at", "by", "do", "does", "did", "can",
    "will", "just", "please", "tell", "explain", "how", "what", "why", "when",
    "where", "which", "should", "could", "would", "best", "more", "first",
    "get", "make", "grow", "growth", "start", "raise", "relate", "related",
    "without", "being", "pushy", "stuck", "month", "according", "hormozi",
    "alex", "private", "privately", "wife", "capital", "france", "last",
    "night", "good", "makes", "increase", "decrease", "prices", "price",
    "leads", "lead", "sales", "sale", "close", "closing", "ltv", "cac",
    "money", "model", "models", "value", "grand", "slam", "offer", "offers",
    "upsells", "upsell", "continuity", "attraction", "magnet", "advertising",
    "frameworks", "framework", "strategies", "strategy", "monetization",
    "build", "built", "create", "creating", "charge", "charging", "customer",
    "customers", "audience", "content", "warm", "cold", "outreach",
}

SYNONYM_EXPAND: dict[str, list[str]] = {
    "monetization": [
        "money models",
        "make money",
        "pricing",
        "offers",
        "ltv",
        "upsell",
        "recurring revenue",
    ],
    "monetize": ["money models", "make money", "pricing", "offers", "ltv"],
    "strategies": ["money models", "offers", "lead magnets", "pricing", "frameworks"],
    "strategy": ["framework", "money model", "offer"],
    "pricing": ["price", "grand slam offer", "value equation", "charge more"],
    "prices": ["pricing", "charge more", "value equation"],
    "leads": ["lead magnet", "advertising", "warm outreach", "cold outreach"],
    "sales": ["closing", "persuasion", "offer", "conversion"],
    "close": ["closing", "sales", "persuasion", "objections"],
    "offer": ["grand slam offer", "value equation", "guarantee"],
    "offers": ["grand slam offer", "value equation", "guarantee"],
    "ltv": ["lifetime value", "upsell", "continuity", "customer value", "cac"],
    "cac": ["customer acquisition cost", "advertising", "ltv", "leads"],
    "upsell": ["upsells", "ltv", "continuity", "downsell", "recurring"],
    "upsells": ["upsell", "ltv", "continuity", "recurring"],
    "continuity": ["recurring", "subscription", "ltv", "upsell"],
    "constraint": ["bottleneck", "offer", "leads", "sales", "growth constraint"],
    "stuck": ["constraint", "bottleneck", "offer", "leads", "sales"],
    "bottleneck": ["constraint", "offer", "leads", "sales"],
    "advertising": ["leads", "attention", "core four", "warm outreach"],
    "lead": ["leads", "lead magnet", "advertising"],
    "magnet": ["lead magnet", "attraction offer"],
    "attraction": ["lead magnet", "attraction offer", "free offer"],
    "revenue": ["ltv", "money models", "upsell", "profit"],
    "profit": ["margin", "ltv", "pricing", "cash"],
    "marketing": ["advertising", "leads", "content", "attraction offer"],
    "acquisition": ["leads", "customers", "cac", "advertising"],
    "equation": ["value equation", "dream outcome", "perceived likelihood"],
    "value": ["value equation", "dream outcome"],
}


@dataclass
class RewrittenQuery:
    original: str
    corrected: str
    search_query: str
    corrections: list[tuple[str, str]]
    expansions: list[str]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9$%-]+", text.lower())


def _looks_like_typo(token: str) -> bool:
    """Heuristic: only attempt fuzzy fix when token is unlikely valid English glue."""
    if token in PROTECTED or token in TYPO_MAP:
        return token in TYPO_MAP
    if len(token) < 5:
        return False
    # Vowelless or repeated-letter oddities often signal typos
    vowels = sum(1 for c in token if c in "aeiou")
    if vowels == 0 and token.isalpha():
        return True
    # Already a known domain target
    if token in DOMAIN_TARGETS:
        return False
    return True


def _fuzzy_correct(token: str) -> str:
    if token in TYPO_MAP:
        return TYPO_MAP[token]
    if token in PROTECTED or not _looks_like_typo(token):
        return token

    best = token
    best_ratio = 0.0
    for cand in DOMAIN_TARGETS:
        # Require similar length to avoid relate→create style mistakes
        if abs(len(cand) - len(token)) > 2:
            continue
        ratio = SequenceMatcher(None, token, cand).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best = cand
    # Strict cutoff — only near-exact typos
    if best_ratio >= 0.86 and best != token:
        return best
    return token


def rewrite_query(query: str) -> RewrittenQuery:
    """
    Correct known typos and expand domain synonyms for hybrid retrieval.
    Avoid aggressive fuzzy rewrites that change valid English words.
    """
    original = query.strip()
    tokens = _tokenize(original)
    corrections: list[tuple[str, str]] = []
    corrected_tokens: list[str] = []

    for tok in tokens:
        # Normalize what's → what for search, keep meaning
        if tok in {"what's", "whats"}:
            corrected_tokens.append("what")
            if tok != "what":
                corrections.append((tok, "what"))
            continue
        fixed = _fuzzy_correct(tok)
        if fixed != tok:
            corrections.append((tok, fixed))
        corrected_tokens.append(fixed)

    corrected = " ".join(corrected_tokens) if corrected_tokens else original

    expansions: list[str] = []
    for tok in corrected_tokens:
        for syn in SYNONYM_EXPAND.get(tok, []):
            if syn not in expansions and syn.lower() not in corrected:
                expansions.append(syn)

    expansion_tail = " ".join(expansions[:6])
    search_query = corrected if not expansion_tail else f"{corrected} {expansion_tail}"

    if corrections or expansions:
        logger.info(
            "Query rewrite: %r -> %r | corrections=%s expansions=%s",
            original,
            search_query,
            corrections,
            expansions[:6],
        )

    return RewrittenQuery(
        original=original,
        corrected=corrected,
        search_query=search_query,
        corrections=corrections,
        expansions=expansions[:8],
    )
