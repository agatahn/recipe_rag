"""Sample statistics: distributions, data quality, ingredient and topic candidates (plan section 13)."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from itertools import pairwise

import pandas as pd

CHARS_PER_TOKEN = 4  # rough estimate for English; real numbers only come from a tokenizer
BGE_MAX_TOKENS = 512
PERCENTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
TOP_K = 100

# dictionary edge cases from plan section 4 + soy sauce from section 6 (extraction gaps)
EDGE_TERMS = (
    "soy sauce",
    "flour",
    "gluten-free",
    "coconut",
    "cream of tartar",
    "almond milk",
    "peanut butter",
    "eggplant",
    "butternut",
    "butter",
    "egg",
)

TITLE_STOPWORDS = frozenset(
    "a an and the of with in on for to or from my mom s best easy quick old fashioned recipe".split()
)
WORD_RE = re.compile(r"[a-z]+")


def build_text(title: str, ingredients: list[str], directions: list[str]) -> str:
    """Recipe text as the embedding model will see it (the `text` column in the schema)."""
    return "\n".join([title, *ingredients, *directions])


def describe(values: pd.Series) -> dict[str, float]:
    quantiles = values.quantile(list(PERCENTILES))
    return {
        "min": float(values.min()),
        **{f"p{int(p * 100)}": float(quantiles[p]) for p in PERCENTILES},
        "mean": round(float(values.mean()), 2),
        "max": float(values.max()),
    }


def doc_frequency(items_per_doc: Iterable[Iterable[str]], top_k: int = TOP_K) -> list[tuple[str, int]]:
    """Number of documents each item appears in (not total occurrences)."""
    counter = Counter(item for items in items_per_doc for item in set(items))
    return counter.most_common(top_k)


def title_ngrams(title: str) -> tuple[list[str], list[str]]:
    words = [w for w in WORD_RE.findall(title.lower()) if w not in TITLE_STOPWORDS and len(w) > 1]
    bigrams = [f"{a} {b}" for a, b in pairwise(words)]
    return words, bigrams


def _term_pattern(term: str) -> re.Pattern[str]:
    return re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)


def edge_term_counts(sample: pd.DataFrame, terms: Iterable[str] = EDGE_TERMS) -> list[dict[str, object]]:
    """Recipes containing each term in ingredients, in directions, only in directions, in NER."""
    ingr_text = sample["ingredients"].map("\n".join)
    dir_text = sample["directions"].map("\n".join)
    ner_text = sample["NER"].map("\n".join)
    rows = []
    for term in terms:
        pattern = _term_pattern(term)
        in_ingr = ingr_text.str.contains(pattern)
        in_dir = dir_text.str.contains(pattern)
        rows.append(
            {
                "term": term,
                "in_ingredients": int(in_ingr.sum()),
                "in_directions": int(in_dir.sum()),
                "directions_only": int((in_dir & ~in_ingr).sum()),
                "in_ner": int(ner_text.str.contains(pattern).sum()),
            }
        )
    return rows


def _domain_table(full_counts: dict[str, int], sample: pd.DataFrame) -> list[dict[str, object]]:
    full_total = sum(full_counts.values())
    sample_counts = sample["domain"].value_counts().to_dict()
    return [
        {
            "domain": d,
            "full": c,
            "full_pct": round(100 * c / full_total, 3),
            "sample": int(sample_counts.get(d, 0)),
            "sample_pct": round(100 * sample_counts.get(d, 0) / len(sample), 3),
        }
        for d, c in sorted(full_counts.items(), key=lambda kv: -kv[1])
    ]


def _quality(sample: pd.DataFrame) -> dict[str, int]:
    norm_title = sample["title"].str.strip().str.lower()
    ingr_key = sample["ingredients"].map("\n".join).str.lower()
    return {
        "empty_title": int((norm_title == "").sum()),
        "empty_ingredients": int((sample["ingredients"].map(len) == 0).sum()),
        "empty_directions": int((sample["directions"].map(len) == 0).sum()),
        "empty_ner": int((sample["NER"].map(len) == 0).sum()),
        "duplicate_titles": int(norm_title.duplicated().sum()),
        "duplicate_title_and_ingredients": int(
            pd.DataFrame({"t": norm_title, "i": ingr_key}).duplicated().sum()
        ),
        "unique_titles": int(norm_title.nunique()),
    }


def compute_stats(
    sample: pd.DataFrame, full_domain_counts: dict[str, int], full_size: int, seed: int
) -> dict:
    texts = [
        build_text(t, i, d)
        for t, i, d in zip(sample["title"], sample["ingredients"], sample["directions"], strict=True)
    ]
    chars = pd.Series([len(t) for t in texts])
    tokens = chars / CHARS_PER_TOKEN
    ngrams = [title_ngrams(t) for t in sample["title"]]
    return {
        "overview": {
            "full_size": full_size,
            "sample_size": len(sample),
            "seed": seed,
            "domains_full": len(full_domain_counts),
            "domains_sample": int(sample["domain"].nunique()),
        },
        "domains": _domain_table(full_domain_counts, sample),
        "source": sample["source"].value_counts().to_dict(),
        "distributions": {
            "ingredient_lines": describe(sample["ingredients"].map(len)),
            "direction_steps": describe(sample["directions"].map(len)),
            "ner_items": describe(sample["NER"].map(len)),
            "text_chars": describe(chars),
            "text_tokens_est": describe(tokens),
        },
        "embedding": {
            "total_tokens_est": int(tokens.sum()),
            "over_bge_limit": int((tokens > BGE_MAX_TOKENS).sum()),
            "over_bge_limit_pct": round(100 * float((tokens > BGE_MAX_TOKENS).mean()), 2),
            "note": f"tokens estimated as chars/{CHARS_PER_TOKEN}",
        },
        "quality": _quality(sample),
        "edge_terms": edge_term_counts(sample),
        "top_ner": doc_frequency([x.strip().lower() for x in xs] for xs in sample["NER"]),
        "top_title_words": doc_frequency(w for w, _ in ngrams),
        "top_title_bigrams": doc_frequency(b for _, b in ngrams),
    }
