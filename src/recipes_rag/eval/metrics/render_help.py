"""Plain-language explanations that the results summary prints before its sections.

Static text only: no recipe text and no numbers of a particular run, so every report carries the same help.
"""

from __future__ import annotations

GLOSSARY_TITLE = "How to read the metrics"

GLOSSARY: tuple[str, ...] = (
    "Every run is judged by evaluation judges that read the full recipe text. A returned recipe gets a "
    "**constraint state** (`satisfies`, `violates` or `unknown`: does it respect the diets and the excluded "
    "and required ingredients of the query?) and, for feasible queries, a **topic grade** from 0 to 3 "
    "(a grade of 2 or 3 means the recipe is on topic). Only the first 10 returned recipes of a query "
    "are scored.",
    "",
    "**Lower and upper bound.** The judges are not always sure, so most numbers are given as an interval "
    '"lower to upper". At the lower bound an `unknown` state or grade counts as wrong, at the upper bound as '
    "right. A recipe that clearly violates a constraint is wrong at both bounds. The narrower the interval, "
    "the less the result depends on judging doubts.",
    "",
    "The metric columns of the tables `Metrics: ...` mean:",
    "",
    "- **combined P@10**: precision at 10. The share of the 10 returned slots filled with a recipe that "
    "satisfies every hard constraint and is on topic. The denominator is always 10, so a variant that "
    "returns fewer recipes loses. Higher is better; 1.0 is perfect. This is the main quality number.",
    "- **constraint P@10**: the same share, but only the constraints count and the topic is ignored. "
    "It shows how well a variant respects diets and ingredients, whether or not the recipes fit the topic.",
    "- **violations@10**: the mean number, per query, of the 10 returned recipes that break a constraint. "
    "*Confirmed* counts only recipes the judge clearly marked as `violates`; *with unknown* also counts the "
    "`unknown` ones as violations (the pessimistic count). Lower is better; 0 is perfect.",
    "- **precision on returned**: of the returned recipes whose correctness is known, the share that is "
    "correct (satisfies the constraints and is on topic), averaged over queries. Unlike P@10 it does not "
    "punish a short list, so it shows the quality of what was returned, not of the whole top 10.",
    "- **nDCG@10**: ranking quality from 0 to 1. Better recipes should be ranked higher: each recipe's gain "
    "is its topic grade, discounted by its position (gain / log2(position + 1)), and the sum is divided by "
    "the best sum achievable from the judged recipes of the query. *Gated* gives gain 0 to recipes that do "
    "not satisfy the constraints; *ungated* looks at the topic grade only. The column shows "
    '"gated to ungated" (gated is never higher). Higher is better.',
    "- **retrieval gap**: how far a variant is from the best it could do. It is the achievable precision "
    "(min(1, D*/10), where D* is the number of satisfying, on-topic recipes known for the query) minus the "
    "lower-bound combined P@10, averaged over queries. 0 means everything achievable was returned; "
    "higher is worse. Because of the lower bound it is also inflated by `unknown` judgments.",
    "- **returned** (mean): the mean number of recipes returned per query (at most 10).",
    "- **short list share**: the share of queries on which fewer than 10 recipes were returned.",
    "- **false refusals**: the number of feasible queries (ones that do have good recipes) on which the "
    "variant refused to answer. It should be 0.",
)

QUERY_COUNTS = (
    "How many queries each subset has. `all` is every **feasible** query (a query for which good recipes "
    "exist); the metric tables below are computed on feasible queries only. `d10` is the feasible queries "
    "with supply D of at least 10 (at least 10 recipes can fit the query, so a full top 10 is possible); "
    "`concrete` and `abstract` split the feasible queries by how specific the topic is. `empty` queries "
    "have no recipe that satisfies the constraints (the right behaviour is to return nothing or refuse) and "
    "`contradiction` queries ask for constraints that exclude each other (the right behaviour is to "
    "refuse). Both are scored in the sections on refusals, not in the metric tables."
)

METRICS_SUBSET = (
    "One row per variant: the metrics of the glossary above over the feasible queries of the subset "
    "named in the heading."
)

COMPARISONS = (
    "The two pre-registered comparisons of the study. **G1**: V1 against V0 with the Titan embedding, "
    "on combined P@10 (V1 is expected to be higher). **G2**: V1 against V1 without the filter, on "
    "violations@10 (V1 is expected to be lower). Each is tested at both bounds with a paired bootstrap "
    "over queries and a Holm correction for the two comparisons. `mean diff` is the first variant minus "
    "the second, `95% interval` is its bootstrap interval, `p` the two-sided p-value, `p Holm` the "
    "corrected one and `SD paired` the standard deviation of the per-query differences. A comparison "
    "`holds` only if the Holm-corrected p is below 0.05 at both bounds and the difference goes in the "
    "expected direction. `pending` means it was not computed: it comes only from the test split run with "
    "the frozen variants, never from a dev run."
)

UNKNOWN_SHARES = (
    "How much of the result rests on doubtful judgments: the share of returned recipes whose constraint "
    "state is `unknown`. Scopes: `all` feasible queries, `low_supply` (feasible queries with D below 10) "
    "and `empty` queries. The source columns split the unknowns by cause: `uncertain` (the constraint "
    "judge's confidence lay between the frozen thresholds), `cannot_tell` (the LLM judge said so), "
    "`failed` (a permanent judging failure) and `not_judged` (no judgment yet). `topic sources` does the "
    "same for missing topic grades. `none` means there were no unknowns. The larger the share, the wider "
    "the interval between the lower and the upper bound."
)

REFUSALS = (
    "Refusal behaviour and the integrity of the SQL filter. `false refusals`: feasible queries the "
    "variant refused (should be 0). `empty refused`: `empty` queries the variant correctly refused. "
    "`empty with returned recipes`: the `empty` queries on which it returned recipes anyway, although "
    "none can satisfy the constraints. `contradiction refused` and `contradiction missed`: contradictory "
    "queries that were correctly refused and that were not. `filter integrity violations`: returned "
    "recipes whose system tags fail the constraints the variant itself searched with (should be 0; it "
    "checks that the filter in the database really filters). It applies only to variants with a filter, "
    "`n/a` otherwise."
)

PARSER_AGREEMENT = (
    "For variants that parse the query with an LLM (V1): how the parsed hard constraints compare with "
    "the ideal constraints written for each query, counted over every query. `constraint` is the kind: "
    "`diets`, `exclude` (excluded ingredients) or `require` (required ingredients). `precision`: of the "
    "constraints the parser produced, the share that is in the ideal set (low means invented "
    "constraints). `recall`: of the ideal constraints, the share the parser found (low means missed "
    "constraints, so the filter lets violating recipes through). `exact match share`: the share of "
    "queries on which all three sets equal the ideal ones exactly (the same value on each row). "
    "`unmapped phrases`: ingredient phrases the parser returned that the dictionary could not map to an "
    "entry; they are not used as hard constraints."
)

WRONGLY_REJECTED = (
    "The price of the filter. Among the judged pool recipes that the query's ideal constraints should "
    "admit, the share that the system's dictionary tags reject although the judge finds them satisfying "
    "(for example an ingredient line the dictionary misreads). These recipes can never be returned by a "
    "filtering variant. Given as the mean of the per-query shares and as the share pooled over all "
    "queries."
)

COST = (
    "Total cost in USD of the paid cloud calls a variant made during the run (as recorded in the "
    "`llm_calls` table, for example the query parser and the answer). Calls of the evaluation judges are "
    "not included; local models cost nothing here."
)

LATENCY = (
    "How long the steps of a query took, in milliseconds, per variant: `parse` (V1 only), `embed` "
    "(query embedding), `search` (database), `answer` (answer generation) and `total`. `p50` is the "
    "median, `p95` the value below which 95% of the runs fall (with few queries it is close to the "
    "slowest run), `n` the number of runs and `retried calls` the number of cloud calls that had to be "
    "retried. The second table is the database search time per embedding model."
)

EMBEDDING_MAINTENANCE = (
    "What it costs to keep each embedding model's index: `vector storage` is the size of the stored "
    "vectors of the whole sample, `documents/s` the speed of the embedding job and `cost` the cost of "
    "embedding the sample (`n/a` for local models or when no full-run record exists)."
)

RERANKER_HOSTING = (
    "The cost of keeping the reranker endpoint up during the measurement sessions, estimated from the "
    "configured prices."
)
