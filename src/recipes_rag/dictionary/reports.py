"""Aggregate reports: dictionary coverage over the tagged sample."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from recipes_rag.dictionary.directions import recipe_role
from recipes_rag.dictionary.model import Diet, DirectionMention, LineResult, RecipeTags, Role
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


# ---------------------------------------------------------------------------------------------------
# Directions measurement
# ---------------------------------------------------------------------------------------------------

ROLES: tuple[Role, ...] = ("main", "serving_or_variant")
DEFAULT_MAX_EXAMPLES = 3
# Label for a match that is not an ingredient mention at all (a dictionary false positive).
NOT_AN_INGREDIENT = "not_an_ingredient"

LabelKey = tuple[int, int, str]


@dataclass(frozen=True)
class DietDirections:
    diet: str
    tagged_recipes: int
    recipes_with_mentions: int
    share: float
    recipes_main: int
    recipes_serving_or_variant: int
    mentions: int
    mentions_by_cue: int
    mentions_by_default: int
    cue_counts: dict[str, int]
    examples: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class DirectionsReport:
    per_diet: tuple[DietDirections, ...]
    labelled_mentions: int
    labelled_false_positives: int
    labels_without_mention: int
    label_accuracy: float | None


def build_directions_report(
    entries: Iterable[tuple[frozenset[Diet], Sequence[DirectionMention]]],
    labels: Mapping[LabelKey, str] | None = None,
    *,
    max_examples: int = DEFAULT_MAX_EXAMPLES,
) -> DirectionsReport:
    """Aggregate per-recipe (tagged diets, mentions) pairs; role split counts recipes, cues count mentions."""
    tagged: Counter[str] = Counter()
    with_mentions: Counter[str] = Counter()
    recipe_roles: dict[str, Counter[str]] = {str(d): Counter() for d in Diet}
    mention_counts: dict[str, Counter[str]] = {str(d): Counter() for d in Diet}
    cue_counts: dict[str, Counter[str]] = {str(d): Counter() for d in Diet}
    examples: dict[str, dict[str, list[str]]] = {str(d): {role: [] for role in ROLES} for d in Diet}
    predicted: dict[LabelKey, Role] = {}

    for diets, mentions in entries:
        tagged.update(str(d) for d in diets)
        for diet in sorted({m.diet for m in mentions}):
            key = str(diet)
            own = [m for m in mentions if m.diet == diet]
            with_mentions[key] += 1
            role = recipe_role(own)
            if role is not None:
                recipe_roles[key][role] += 1
            for m in own:
                mention_counts[key]["total"] += 1
                mention_counts[key]["cue" if m.cue else "default"] += 1
                if m.cue:
                    cue_counts[key][m.cue] += 1
                if len(examples[key][m.role]) < max_examples:
                    examples[key][m.role].append(m.line)
                label_key = (m.recipe_id, m.step_index, key)
                if predicted.get(label_key) != "main":
                    predicted[label_key] = m.role

    per_diet = tuple(
        DietDirections(
            diet=key,
            tagged_recipes=tagged[key],
            recipes_with_mentions=with_mentions[key],
            share=with_mentions[key] / tagged[key] if tagged[key] else 0.0,
            recipes_main=recipe_roles[key]["main"],
            recipes_serving_or_variant=recipe_roles[key]["serving_or_variant"],
            mentions=mention_counts[key]["total"],
            mentions_by_cue=mention_counts[key]["cue"],
            mentions_by_default=mention_counts[key]["default"],
            cue_counts=dict(sorted(cue_counts[key].items())),
            examples={role: tuple(lines) for role, lines in examples[key].items()},
        )
        for key in sorted(tagged.keys() | {str(d) for d in Diet})
    )
    labelled = false_positives = correct = missing = 0
    for label_key, label in (labels or {}).items():
        if label_key not in predicted:
            missing += 1
        elif label == NOT_AN_INGREDIENT:
            false_positives += 1
        else:
            labelled += 1
            correct += predicted[label_key] == label
    return DirectionsReport(
        per_diet=per_diet,
        labelled_mentions=labelled,
        labelled_false_positives=false_positives,
        labels_without_mention=missing,
        label_accuracy=correct / labelled if labelled else None,
    )


def render_directions_markdown(report: DirectionsReport) -> str:
    out = ["# Directions measurement", ""]
    out.append(
        "| Diet | Tagged recipes | With mentions | Share | Recipes main | Recipes serving/variant "
        "| Mentions | By cue | By default |"
    )
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in report.per_diet:
        out.append(
            f"| {row.diet} | {row.tagged_recipes} | {row.recipes_with_mentions} | {row.share:.1%} "
            f"| {row.recipes_main} | {row.recipes_serving_or_variant} | {row.mentions} "
            f"| {row.mentions_by_cue} | {row.mentions_by_default} |"
        )
    for row in report.per_diet:
        out += ["", f"## {row.diet}", ""]
        if row.cue_counts:
            out += _table(("Cue phrase", "Mentions"), _ranked(row.cue_counts))
            out.append("")
        for role in ROLES:
            for line in row.examples[role]:
                out.append(f"- {role}: {line}")
    if report.label_accuracy is not None:
        out += [
            "",
            "## Label accuracy",
            "",
            f"Label accuracy: {report.label_accuracy:.1%} over {report.labelled_mentions} role-labelled "
            f"mentions; {report.labelled_false_positives} labelled mentions were not ingredients; "
            f"{report.labels_without_mention} labels had no mention.",
        ]
    return "\n".join(out) + "\n"


def write_directions_report(report: DirectionsReport, stats_dir: Path) -> Path:
    """Write `directions_mentions.json` and `.md`; return the Markdown path."""
    stats_dir.mkdir(parents=True, exist_ok=True)
    (stats_dir / "directions_mentions.json").write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = stats_dir / "directions_mentions.md"
    markdown.write_text(render_directions_markdown(report), encoding="utf-8")
    return markdown
