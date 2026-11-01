"""Aggregate reports: dictionary coverage over the tagged sample."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from recipes_rag.dictionary.model import Diet, LineResult, RecipeTags
from recipes_rag.dictionary.normalize import STOPWORDS

DEFAULT_TOP_N = 200
DEFAULT_FREQUENT_N = 1000

CountedItems = tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class CoverageReport:
    total_lines: int
    header_lines: int
    recognised_lines: int
    recognised_share: float
    recipes_total: int
    recipes_without_recognised_line: int
    top_unrecognised: CountedItems
    residual_tokens: CountedItems
    unrecognised_frequent: CountedItems
    entry_recipe_counts: dict[str, int]
    diet_counts: dict[str, int]


def _ranked(counter: Mapping[str, int], limit: int | None = None) -> CountedItems:
    ranked = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    return tuple(ranked if limit is None else ranked[:limit])


def build_coverage_report(
    items: Iterable[tuple[RecipeTags, Sequence[LineResult]]],
    *,
    top_n: int = DEFAULT_TOP_N,
    frequent_n: int = DEFAULT_FREQUENT_N,
) -> CoverageReport:
    """Consume (tags, line results) per recipe once; memory stays proportional to distinct lines."""
    total = headers = recognised = recipes = recipes_without = 0
    line_counts: Counter[str] = Counter()
    recognised_lines: set[str] = set()
    residual: Counter[str] = Counter()
    entry_counts: Counter[str] = Counter()
    diet_counts: Counter[str] = Counter({str(d): 0 for d in Diet})

    for tags, results in items:
        recipes += 1
        recipe_recognised = False
        for result in results:
            total += 1
            if result.is_header:
                headers += 1
                continue
            key = " ".join(result.tokens)
            line_counts[key] += 1
            if result.matches:
                recognised += 1
                recipe_recognised = True
                recognised_lines.add(key)
                residual.update(t for t in result.residual_tokens() if t not in STOPWORDS)
        if not recipe_recognised:
            recipes_without += 1
        entry_counts.update(tags.ingredient_terms)
        diet_counts.update(str(d) for d in tags.diets)

    unrecognised = Counter({line: n for line, n in line_counts.items() if line not in recognised_lines})
    frequent = _ranked(line_counts, frequent_n)
    non_header = total - headers
    return CoverageReport(
        total_lines=total,
        header_lines=headers,
        recognised_lines=recognised,
        recognised_share=recognised / non_header if non_header else 0.0,
        recipes_total=recipes,
        recipes_without_recognised_line=recipes_without,
        top_unrecognised=_ranked(unrecognised, top_n),
        residual_tokens=_ranked(residual, top_n),
        unrecognised_frequent=tuple(item for item in frequent if item[0] in unrecognised),
        entry_recipe_counts=dict(sorted(entry_counts.items())),
        diet_counts=dict(sorted(diet_counts.items())),
    )


def _table(header: tuple[str, str], rows: Iterable[tuple[str, object]]) -> list[str]:
    lines = [f"| {header[0]} | {header[1]} |", "|---|---:|"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    return lines


def render_coverage_markdown(report: CoverageReport) -> str:
    out = ["# Dictionary coverage", "", "## Lines", ""]
    out += _table(
        ("Measure", "Value"),
        [
            ("Ingredient lines", report.total_lines),
            ("Header lines (excluded)", report.header_lines),
            ("Recognised lines", report.recognised_lines),
            ("Recognised share of non-header lines", f"{report.recognised_share:.1%}"),
            ("Recipes", report.recipes_total),
            ("Recipes with no recognised line", report.recipes_without_recognised_line),
        ],
    )
    sections = [
        ("Most frequent unrecognised lines", ("Normalised line", "Count"), report.top_unrecognised),
        ("Residual tokens", ("Token left unmatched in a recognised line", "Count"), report.residual_tokens),
        (
            "Unrecognised lines among the most frequent",
            ("Normalised line", "Count"),
            report.unrecognised_frequent,
        ),
    ]
    for title, header, rows in sections:
        out += ["", f"## {title}", ""]
        out += _table(header, rows)
    out += ["", "## Recipes per diet", ""]
    out += _table(("Diet", "Recipes"), report.diet_counts.items())
    out += ["", "## Recipes per entry", ""]
    out += _table(("Entry", "Recipes"), _ranked(report.entry_recipe_counts))
    return "\n".join(out) + "\n"


def write_coverage_report(report: CoverageReport, stats_dir: Path) -> Path:
    """Write `dictionary_coverage.json` and `.md`; return the Markdown path."""
    stats_dir.mkdir(parents=True, exist_ok=True)
    (stats_dir / "dictionary_coverage.json").write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = stats_dir / "dictionary_coverage.md"
    markdown.write_text(render_coverage_markdown(report), encoding="utf-8")
    return markdown
