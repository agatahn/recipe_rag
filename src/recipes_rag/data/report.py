"""Raport Markdown ze słownika statystyk (compute_stats)."""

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
    return _table(["miara", *keys], [[name, *(_fmt(d[k]) for k in keys)] for name, d in distributions.items()])


def _ranking(pairs: Sequence[tuple[str, int]], sample_size: int, limit: int = TOP_ROWS) -> str:
    return _table(
        ["#", "element", "przepisy", "%"],
        [[i + 1, name, _fmt(c), f"{100 * c / sample_size:.1f}"] for i, (name, c) in enumerate(pairs[:limit])],
    )


def render_markdown(stats: dict) -> str:
    ov = stats["overview"]
    emb = stats["embedding"]
    n = ov["sample_size"]
    domains = stats["domains"]
    max_share_diff = max(abs(d["full_pct"] - d["sample_pct"]) for d in domains)

    sections = [
        "# RecipeNLG: statystyki próbki",
        _table(
            ["", "wartość"],
            [
                ["przepisy w pełnym zbiorze", _fmt(ov["full_size"])],
                ["przepisy w próbce", _fmt(n)],
                ["seed", ov["seed"]],
                ["domeny (pełny / próbka)", f"{ov['domains_full']} / {ov['domains_sample']}"],
                ["maks. różnica udziału domeny (pp)", f"{max_share_diff:.3f}"],
            ],
        ),
        f"## Domeny (top {TOP_DOMAINS})",
        _table(
            ["domena", "pełny", "% pełny", "próbka", "% próbka"],
            [[d["domain"], _fmt(d["full"]), d["full_pct"], _fmt(d["sample"]), d["sample_pct"]] for d in domains[:TOP_DOMAINS]],
        ),
        "## Kolumna `source`",
        _table(["source", "przepisy"], [[k, _fmt(v)] for k, v in stats["source"].items()]),
        "## Rozkłady na przepis",
        _distribution_table(stats["distributions"]),
        "## Embeddingi",
        _table(
            ["", "wartość"],
            [
                ["tokeny łącznie (szacunek)", _fmt(emb["total_tokens_est"])],
                ["przepisy > 512 tokenów (obcięcie bge)", f"{_fmt(emb['over_bge_limit'])} ({emb['over_bge_limit_pct']}%)"],
            ],
        ),
        f"_{emb['note']}_",
        "## Jakość danych",
        _table(["", "przepisy"], [[k, _fmt(v)] for k, v in stats["quality"].items()]),
        "## Przypadki brzegowe słownika",
        "`directions_only`: termin w krokach, ale nie w składnikach (luka ekstrakcji ze składników).",
        _table(
            ["termin", "składniki", "kroki", "tylko kroki", "NER"],
            [[r["term"], _fmt(r["in_ingredients"]), _fmt(r["in_directions"]), _fmt(r["directions_only"]), _fmt(r["in_ner"])] for r in stats["edge_terms"]],
        ),
        "## Najczęstsze składniki w `NER` (kandydaci na ok. 30 składników)",
        _ranking(stats["top_ner"], n),
        "## Najczęstsze słowa w tytułach (kandydaci na ok. 40 tematów)",
        _ranking(stats["top_title_words"], n),
        "## Najczęstsze bigramy w tytułach",
        _ranking(stats["top_title_bigrams"], n, limit=40),
    ]
    return "\n\n".join(sections) + "\n"
