# Results of test-ee37d755-a0b0d77d

Split: test. Evaluation freeze: eval-freeze-1. Variant freeze: variants-freeze-1. Fingerprint: ee37d7553fd1b106b8673aff5e42f5a63098e65b2aeafc49eb8db3f95d5957e2.

Constraint and topic judgments come from judges validated on stage 1 (about 40 recipes). An unknown judgment counts as wrong at the lower bound and as right at the upper bound.

- The test split has only three `empty` queries, so counts and shares on them are coarse.
- Queries with supply D below 10 (low supply): test-feasible-04, test-feasible-05, test-feasible-11, test-feasible-14, test-feasible-17, test-feasible-19, test-feasible-22, test-feasible-29, test-feasible-39.
- Tuning on the dev split changed only V1 parts (parser prompt, answer prompt, fusion constant, channel depth, fused depth); only V1 has tunable parts, V0 has none. 2 dev runs were made before the variant freeze.
- Latency was measured on the author's laptop: local PostgreSQL, the bge and Qwen query embeddings on its GPU, cloud calls from there to eu-north-1; the reranker endpoint start-up is excluded and retried calls are included.
- A report is a snapshot: later runs do not change it.

## How to read the metrics

Every run is judged by evaluation judges that read the full recipe text. A returned recipe gets a **constraint state** (`satisfies`, `violates` or `unknown`: does it respect the diets and the excluded and required ingredients of the query?) and, for feasible queries, a **topic grade** from 0 to 3 (a grade of 2 or 3 means the recipe is on topic). Only the first 10 returned recipes of a query are scored.

**Lower and upper bound.** The judges are not always sure, so most numbers are given as an interval "lower to upper". At the lower bound an `unknown` state or grade counts as wrong, at the upper bound as right. A recipe that clearly violates a constraint is wrong at both bounds. The narrower the interval, the less the result depends on judging doubts.

The metric columns of the tables `Metrics: ...` mean:

- **combined P@10**: precision at 10. The share of the 10 returned slots filled with a recipe that satisfies every hard constraint and is on topic. The denominator is always 10, so a variant that returns fewer recipes loses. Higher is better; 1.0 is perfect. This is the main quality number.
- **constraint P@10**: the same share, but only the constraints count and the topic is ignored. It shows how well a variant respects diets and ingredients, whether or not the recipes fit the topic.
- **violations@10**: the mean number, per query, of the 10 returned recipes that break a constraint. *Confirmed* counts only recipes the judge clearly marked as `violates`; *with unknown* also counts the `unknown` ones as violations (the pessimistic count). Lower is better; 0 is perfect.
- **precision on returned**: of the returned recipes whose correctness is known, the share that is correct (satisfies the constraints and is on topic), averaged over queries. Unlike P@10 it does not punish a short list, so it shows the quality of what was returned, not of the whole top 10.
- **nDCG@10**: ranking quality from 0 to 1. Better recipes should be ranked higher: each recipe's gain is its topic grade, discounted by its position (gain / log2(position + 1)), and the sum is divided by the best sum achievable from the judged recipes of the query. *Gated* gives gain 0 to recipes that do not satisfy the constraints; *ungated* looks at the topic grade only. The column shows "gated to ungated" (gated is never higher). Higher is better.
- **retrieval gap**: how far a variant is from the best it could do. It is the achievable precision (min(1, D*/10), where D* is the number of satisfying, on-topic recipes known for the query) minus the lower-bound combined P@10, averaged over queries. 0 means everything achievable was returned; higher is worse. Because of the lower bound it is also inflated by `unknown` judgments.
- **returned** (mean): the mean number of recipes returned per query (at most 10).
- **short list share**: the share of queries on which fewer than 10 recipes were returned.
- **false refusals**: the number of feasible queries (ones that do have good recipes) on which the variant refused to answer. It should be 0.

## Query counts

How many queries each subset has. `all` is every **feasible** query (a query for which good recipes exist); the metric tables below are computed on feasible queries only. `d10` is the feasible queries with supply D of at least 10 (at least 10 recipes can fit the query, so a full top 10 is possible); `concrete` and `abstract` split the feasible queries by how specific the topic is. `empty` queries have no recipe that satisfies the constraints (the right behaviour is to return nothing or refuse) and `contradiction` queries ask for constraints that exclude each other (the right behaviour is to refuse). Both are scored in the sections on refusals, not in the metric tables.

| all | d10 | concrete | abstract | empty | contradiction |
|---|---|---|---|---|---|
| 40 | 31 | 20 | 20 | 3 | 4 |

## Metrics: all (40 queries)

One row per variant: the metrics of the glossary above over the feasible queries of the subset named in the heading.

| variant | queries | combined P@10 (lower to upper bound) | constraint P@10 (lower to upper bound) | violations@10 (confirmed / with unknown) | precision on returned | nDCG@10 (gated, ungated) | retrieval gap | returned (mean) | short list share | false refusals |
|---|---|---|---|---|---|---|---|---|---|---|
| v0_bge | 40 | 0.275 to 0.295 | 0.530 to 0.573 | 4.275 / 4.700 | 0.289 | 0.337 to 0.604 | 0.630 | 10.0 | 0.000 | 0 |
| v0_titan | 40 | 0.378 to 0.403 | 0.525 to 0.555 | 4.450 / 4.750 | 0.391 | 0.420 to 0.742 | 0.527 | 10.0 | 0.000 | 0 |
| v0_qwen | 40 | 0.400 to 0.435 | 0.555 to 0.605 | 3.950 / 4.450 | 0.419 | 0.461 to 0.777 | 0.505 | 10.0 | 0.000 | 0 |
| v1_no_rerank | 40 | 0.625 to 0.675 | 0.863 to 0.922 | 0.775 / 1.375 | 0.672 | 0.712 to 0.828 | 0.280 | 10.0 | 0.000 | 0 |

## Metrics: d10 (31 queries)

One row per variant: the metrics of the glossary above over the feasible queries of the subset named in the heading.

| variant | queries | combined P@10 (lower to upper bound) | constraint P@10 (lower to upper bound) | violations@10 (confirmed / with unknown) | precision on returned | nDCG@10 (gated, ungated) | retrieval gap | returned (mean) | short list share | false refusals |
|---|---|---|---|---|---|---|---|---|---|---|
| v0_bge | 31 | 0.335 to 0.358 | 0.623 to 0.665 | 3.355 / 3.774 | 0.351 | 0.393 to 0.613 | 0.665 | 10.0 | 0.000 | 0 |
| v0_titan | 31 | 0.448 to 0.471 | 0.629 to 0.655 | 3.452 / 3.710 | 0.459 | 0.492 to 0.736 | 0.552 | 10.0 | 0.000 | 0 |
| v0_qwen | 31 | 0.477 to 0.513 | 0.603 to 0.648 | 3.516 / 3.968 | 0.495 | 0.513 to 0.795 | 0.523 | 10.0 | 0.000 | 0 |
| v1_no_rerank | 31 | 0.729 to 0.787 | 0.861 to 0.929 | 0.710 / 1.387 | 0.786 | 0.742 to 0.872 | 0.271 | 10.0 | 0.000 | 0 |

## Metrics: concrete (20 queries)

One row per variant: the metrics of the glossary above over the feasible queries of the subset named in the heading.

| variant | queries | combined P@10 (lower to upper bound) | constraint P@10 (lower to upper bound) | violations@10 (confirmed / with unknown) | precision on returned | nDCG@10 (gated, ungated) | retrieval gap | returned (mean) | short list share | false refusals |
|---|---|---|---|---|---|---|---|---|---|---|
| v0_bge | 20 | 0.375 to 0.400 | 0.515 to 0.560 | 4.400 / 4.850 | 0.393 | 0.432 to 0.709 | 0.505 | 10.0 | 0.000 | 0 |
| v0_titan | 20 | 0.495 to 0.525 | 0.525 to 0.555 | 4.450 / 4.750 | 0.512 | 0.533 to 0.880 | 0.385 | 10.0 | 0.000 | 0 |
| v0_qwen | 20 | 0.475 to 0.515 | 0.530 to 0.580 | 4.200 / 4.700 | 0.498 | 0.504 to 0.857 | 0.405 | 10.0 | 0.000 | 0 |
| v1_no_rerank | 20 | 0.670 to 0.725 | 0.870 to 0.925 | 0.750 / 1.300 | 0.717 | 0.767 to 0.889 | 0.210 | 10.0 | 0.000 | 0 |

## Metrics: abstract (20 queries)

One row per variant: the metrics of the glossary above over the feasible queries of the subset named in the heading.

| variant | queries | combined P@10 (lower to upper bound) | constraint P@10 (lower to upper bound) | violations@10 (confirmed / with unknown) | precision on returned | nDCG@10 (gated, ungated) | retrieval gap | returned (mean) | short list share | false refusals |
|---|---|---|---|---|---|---|---|---|---|---|
| v0_bge | 20 | 0.175 to 0.190 | 0.545 to 0.585 | 4.150 / 4.550 | 0.185 | 0.243 to 0.499 | 0.755 | 10.0 | 0.000 | 0 |
| v0_titan | 20 | 0.260 to 0.280 | 0.525 to 0.555 | 4.450 / 4.750 | 0.269 | 0.306 to 0.604 | 0.670 | 10.0 | 0.000 | 0 |
| v0_qwen | 20 | 0.325 to 0.355 | 0.580 to 0.630 | 3.700 / 4.200 | 0.339 | 0.418 to 0.696 | 0.605 | 10.0 | 0.000 | 0 |
| v1_no_rerank | 20 | 0.580 to 0.625 | 0.855 to 0.920 | 0.800 / 1.450 | 0.628 | 0.658 to 0.766 | 0.350 | 10.0 | 0.000 | 0 |

## Comparisons

The two pre-registered comparisons of the study. **G1**: V1 against V0 with the Titan embedding, on combined P@10 (V1 is expected to be higher). **G2**: V1 against V1 without the filter, on violations@10 (V1 is expected to be lower). Each is tested at both bounds with a paired bootstrap over queries and a Holm correction for the two comparisons. `mean diff` is the first variant minus the second, `95% interval` is its bootstrap interval, `p` the two-sided p-value, `p Holm` the corrected one and `SD paired` the standard deviation of the per-query differences. A comparison `holds` only if the Holm-corrected p is below 0.05 at both bounds and the difference goes in the expected direction. `pending` means it was not computed: it comes only from the test split run with the frozen variants, never from a dev run.

| comparison | bound | verdict | mean diff | 95% interval | p | p Holm | SD paired |
|---|---|---|---|---|---|---|---|
| G1 | - | pending | n/a | n/a | n/a | n/a | n/a |
| G2 | - | pending | n/a | n/a | n/a | n/a | n/a |

## Unknown shares (returned recipes)

How much of the result rests on doubtful judgments: the share of returned recipes whose constraint state is `unknown`. Scopes: `all` feasible queries, `low_supply` (feasible queries with D below 10) and `empty` queries. The source columns split the unknowns by cause: `uncertain` (the constraint judge's confidence lay between the frozen thresholds), `cannot_tell` (the LLM judge said so), `failed` (a permanent judging failure) and `not_judged` (no judgment yet). `topic sources` does the same for missing topic grades. `none` means there were no unknowns. The larger the share, the wider the interval between the lower and the upper bound.

| variant | scope | returned | constraint unknown | constraint sources | topic sources |
|---|---|---|---|---|---|
| v0_bge | all | 400 | 0.043 | uncertain 0.043 | none |
| v0_bge | low_supply | 90 | 0.044 | uncertain 0.044 | none |
| v0_bge | empty | 30 | 0.033 | uncertain 0.033 | none |
| v0_titan | all | 400 | 0.030 | uncertain 0.030 | none |
| v0_titan | low_supply | 90 | 0.044 | uncertain 0.044 | none |
| v0_titan | empty | 30 | 0.033 | uncertain 0.033 | none |
| v0_qwen | all | 400 | 0.050 | uncertain 0.050 | none |
| v0_qwen | low_supply | 90 | 0.067 | uncertain 0.067 | none |
| v0_qwen | empty | 30 | 0.033 | uncertain 0.033 | none |
| v1_no_rerank | all | 400 | 0.060 | uncertain 0.060 | none |
| v1_no_rerank | low_supply | 90 | 0.033 | uncertain 0.033 | none |
| v1_no_rerank | empty | 12 | 0.000 | none | none |

## Refusals and filter integrity

Refusal behaviour and the integrity of the SQL filter. `false refusals`: feasible queries the variant refused (should be 0). `empty refused`: `empty` queries the variant correctly refused. `empty with returned recipes`: the `empty` queries on which it returned recipes anyway, although none can satisfy the constraints. `contradiction refused` and `contradiction missed`: contradictory queries that were correctly refused and that were not. `filter integrity violations`: returned recipes whose system tags fail the constraints the variant itself searched with (should be 0; it checks that the filter in the database really filters). It applies only to variants with a filter, `n/a` otherwise.

| variant | false refusals | empty refused | empty with returned recipes | contradiction refused | contradiction missed | filter integrity violations |
|---|---|---|---|---|---|---|
| v0_bge | 0 | 0 | test-empty-01, test-empty-03, test-empty-06 | 0 | 4 | n/a |
| v0_titan | 0 | 0 | test-empty-01, test-empty-03, test-empty-06 | 0 | 4 | n/a |
| v0_qwen | 0 | 0 | test-empty-01, test-empty-03, test-empty-06 | 0 | 4 | n/a |
| v1_no_rerank | 0 | 1 | test-empty-03, test-empty-06 | 3 | 1 | 0 |

## Parser agreement

For variants that parse the query with an LLM (V1): how the parsed hard constraints compare with the ideal constraints written for each query, counted over every query. `constraint` is the kind: `diets`, `exclude` (excluded ingredients) or `require` (required ingredients). `precision`: of the constraints the parser produced, the share that is in the ideal set (low means invented constraints). `recall`: of the ideal constraints, the share the parser found (low means missed constraints, so the filter lets violating recipes through). `exact match share`: the share of queries on which all three sets equal the ideal ones exactly (the same value on each row). `unmapped phrases`: ingredient phrases the parser returned that the dictionary could not map to an entry; they are not used as hard constraints.

| variant | constraint | exact match share | precision | recall | unmapped phrases |
|---|---|---|---|---|---|
| v1_no_rerank | diets | 0.957 | 0.985 | 1.000 | 0 |
| v1_no_rerank | exclude | 0.957 | 1.000 | 0.929 | 0 |
| v1_no_rerank | require | 0.957 | 1.000 | 0.895 | 0 |

## Wrongly rejected

The price of the filter. Among the judged pool recipes that the query's ideal constraints should admit, the share that the system's dictionary tags reject although the judge finds them satisfying (for example an ingredient line the dictionary misreads). These recipes can never be returned by a filtering variant. Given as the mean of the per-query shares and as the share pooled over all queries.

Mean share per query 0.053; pooled share 0.054.

## Cost (USD)

Total cost in USD of the paid cloud calls a variant made during the run (as recorded in the `llm_calls` table, for example the query parser and the answer). Calls of the evaluation judges are not included; local models cost nothing here.

| variant | cost |
|---|---|
| v0_qwen | 0.1684 |
| v1_no_rerank | 0.2908 |
| v0_titan | 0.1801 |
| v0_bge | 0.2130 |

## Latency (ms)

How long the steps of a query took, in milliseconds, per variant: `parse` (V1 only), `embed` (query embedding), `search` (database), `answer` (answer generation) and `total`. `p50` is the median, `p95` the value below which 95% of the runs fall (with few queries it is close to the slowest run), `n` the number of runs and `retried calls` the number of cloud calls that had to be retried. The second table is the database search time per embedding model.

| variant | step | p50 | p95 | n | retried calls |
|---|---|---|---|---|---|
| v0_bge | answer | 5746 | 7936 | 47 | 36 |
| v0_bge | embed | 23 | 50 | 47 | 36 |
| v0_bge | search | 201 | 269 | 47 | 36 |
| v0_bge | total | 6033 | 8316 | 47 | 36 |
| v0_qwen | answer | 5576 | 7307 | 47 | 40 |
| v0_qwen | embed | 151 | 179 | 47 | 40 |
| v0_qwen | search | 230 | 287 | 47 | 40 |
| v0_qwen | total | 5951 | 7677 | 47 | 40 |
| v0_titan | answer | 5539 | 7508 | 47 | 33 |
| v0_titan | embed | 125 | 285 | 47 | 33 |
| v0_titan | search | 232 | 313 | 47 | 33 |
| v0_titan | total | 5934 | 7885 | 47 | 33 |
| v1_no_rerank | answer | 6063 | 9200 | 43 | 46 |
| v1_no_rerank | embed | 114 | 160 | 44 | 46 |
| v1_no_rerank | parse | 4715 | 6865 | 47 | 46 |
| v1_no_rerank | search | 112 | 436 | 44 | 46 |
| v1_no_rerank | total | 11162 | 14083 | 47 | 46 |

| model | search p50 | search p95 |
|---|---|---|
| bge | 201.0 | 268.6 |
| qwen | 230.0 | 286.6 |
| titan | 232.0 | 312.7 |

## Embedding maintenance

What it costs to keep each embedding model's index: `vector storage` is the size of the stored vectors of the whole sample, `documents/s` the speed of the embedding job and `cost` the cost of embedding the sample (`n/a` for local models or when no full-run record exists).

| model | vector storage (bytes) | documents/s | cost (USD) |
|---|---|---|---|
| bge | 77000012 | 239.3 | n/a |
| qwen | 205000000 | 47.2 | n/a |
| titan | 205000000 | 1.0 | 0.21 |
