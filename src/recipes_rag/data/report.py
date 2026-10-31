"""Markdown report from the statistics dict (compute_stats)."""

from __future__ import annotations

from collections.abc import Sequence

TOP_DOMAINS = 25
TOP_ROWS = 60


def _table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *("| " + " | ".join(str(v) for v in row) + " |" for row in rows),
    ]
    return "\n".join(lines)


def _fmt(n: float) -> str:
    return f"{n:,.0f}".replace(",", " ") if float(n).is_integer() else f"{n:,.2f}".replace(",", " ")


def _distribution_table(distributions: dict[str, dict[str, float]]) -> str:
    keys = list(next(iter(distributions.values())))
    return _table(
        ["measure", *keys], [[name, *(_fmt(d[k]) for k in keys)] for name, d in distributions.items()]
    )


def _ranking(pairs: Sequence[tuple[str, int]], sample_size: int, limit: int = TOP_ROWS) -> str:
    return _table(
        ["#", "item", "recipes", "%"],
        [[i + 1, name, _fmt(c), f"{100 * c / sample_size:.1f}"] for i, (name, c) in enumerate(pairs[:limit])],
    )


def render_markdown(stats: dict) -> str:
    ov = stats["overview"]
    emb = stats["embedding"]
    n = ov["sample_size"]
    domains = stats["domains"]
    max_share_diff = max(abs(d["full_pct"] - d["sample_pct"]) for d in domains)

    sections = [
        "# RecipeNLG: sample statistics",
        _table(
            ["", "value"],
            [
                ["recipes in full dataset", _fmt(ov["full_size"])],
                ["recipes in sample", _fmt(n)],
                ["seed", ov["seed"]],
                ["domains (full / sample)", f"{ov['domains_full']} / {ov['domains_sample']}"],
                ["max domain share difference (pp)", f"{max_share_diff:.3f}"],
            ],
        ),
        f"## Domains (top {TOP_DOMAINS})",
        _table(
            ["domain", "full", "% full", "sample", "% sample"],
            [
                [d["domain"], _fmt(d["full"]), d["full_pct"], _fmt(d["sample"]), d["sample_pct"]]
                for d in domains[:TOP_DOMAINS]
            ],
        ),
        "## `source` column",
        _table(["source", "recipes"], [[k, _fmt(v)] for k, v in stats["source"].items()]),
        "## Per-recipe distributions",
        _distribution_table(stats["distributions"]),
        "## Embeddings",
        _table(
            ["", "value"],
            [
                ["total tokens (estimate)", _fmt(emb["total_tokens_est"])],
                [
                    "recipes > 512 tokens (bge truncation)",
                    f"{_fmt(emb['over_bge_limit'])} ({emb['over_bge_limit_pct']}%)",
                ],
            ],
        ),
        f"_{emb['note']}_",
        "## Data quality",
        _table(["", "recipes"], [[k, _fmt(v)] for k, v in stats["quality"].items()]),
        "## Dictionary edge cases",
        "`directions_only`: term appears in directions but not in ingredients (ingredient extraction gap).",
        _table(
            ["term", "ingredients", "directions", "directions only", "NER"],
            [
                [
                    r["term"],
                    _fmt(r["in_ingredients"]),
                    _fmt(r["in_directions"]),
                    _fmt(r["directions_only"]),
                    _fmt(r["in_ner"]),
                ]
                for r in stats["edge_terms"]
            ],
        ),
        "## Most common `NER` ingredients (candidates for the ~30 ingredients)",
        _ranking(stats["top_ner"], n),
        "## Most common title words (candidates for the ~40 topics)",
        _ranking(stats["top_title_words"], n),
        "## Most common title bigrams",
        _ranking(stats["top_title_bigrams"], n, limit=40),
    ]
    return "\n\n".join(sections) + "\n"
