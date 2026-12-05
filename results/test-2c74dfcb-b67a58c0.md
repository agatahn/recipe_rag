# Results of test-2c74dfcb-b67a58c0

Split: test. Evaluation freeze: eval-freeze-1. Variant freeze: variants-freeze-2. Fingerprint: 2c74dfcb5ea8caa1a7a1f4a648d9019018e6d66ed12a91e24b91afa0b89cf993.

Constraint and topic judgments come from judges validated on stage 1 (about 40 recipes). An unknown judgment counts as wrong at the lower bound and as right at the upper bound.

- The test split has only three `empty` queries, so counts and shares on them are coarse.
- Queries with supply D below 10 (low supply): test-feasible-04, test-feasible-05, test-feasible-11, test-feasible-14, test-feasible-17, test-feasible-19, test-feasible-22, test-feasible-29, test-feasible-39.
- Tuning on the dev split changed only V1 parts (parser prompt, answer prompt, fusion constant, channel depth, fused depth, and the choice of the reranker model); only V1 has tunable parts, V0 has none. 5 dev runs were made before the variant freeze.
- Latency was measured on the author's laptop: local PostgreSQL, the bge and Qwen query embeddings on its GPU, cloud calls from there to eu-north-1; retried calls are included.
- A report is a snapshot: later runs do not change it.
- The numbers of run test-ee37d755-a0b0d77d were preliminary; this report supersedes them.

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
| v0_bge | 40 | 0.275 to 0.295 | 0.530 to 0.573 | 4.275 / 4.700 | 0.289 | 0.335 to 0.599 | 0.642 | 10.0 | 0.000 | 0 |
| v0_titan | 40 | 0.378 to 0.403 | 0.525 to 0.555 | 4.450 / 4.750 | 0.391 | 0.419 to 0.737 | 0.540 | 10.0 | 0.000 | 0 |
| v0_qwen | 40 | 0.400 to 0.435 | 0.555 to 0.605 | 3.950 / 4.450 | 0.419 | 0.459 to 0.771 | 0.517 | 10.0 | 0.000 | 0 |
| v1 | 40 | 0.682 to 0.728 | 0.877 to 0.940 | 0.600 / 1.225 | 0.733 | 0.772 to 0.847 | 0.235 | 10.0 | 0.000 | 0 |
| v1_no_rerank | 40 | 0.625 to 0.675 | 0.863 to 0.922 | 0.775 / 1.375 | 0.672 | 0.705 to 0.822 | 0.292 | 10.0 | 0.000 | 0 |
| v1_no_fts | 40 | 0.680 to 0.720 | 0.885 to 0.943 | 0.575 / 1.150 | 0.725 | 0.775 to 0.848 | 0.237 | 10.0 | 0.000 | 0 |
| v1_no_filter | 40 | 0.333 to 0.375 | 0.412 to 0.468 | 5.325 / 5.875 | 0.358 | 0.365 to 0.893 | 0.585 | 10.0 | 0.000 | 0 |
| v1_oracle | 40 | 0.660 to 0.710 | 0.865 to 0.938 | 0.625 / 1.350 | 0.714 | 0.759 to 0.842 | 0.258 | 10.0 | 0.000 | 0 |

## Metrics: d10 (31 queries)

One row per variant: the metrics of the glossary above over the feasible queries of the subset named in the heading.

| variant | queries | combined P@10 (lower to upper bound) | constraint P@10 (lower to upper bound) | violations@10 (confirmed / with unknown) | precision on returned | nDCG@10 (gated, ungated) | retrieval gap | returned (mean) | short list share | false refusals |
|---|---|---|---|---|---|---|---|---|---|---|
| v0_bge | 31 | 0.335 to 0.358 | 0.623 to 0.665 | 3.355 / 3.774 | 0.351 | 0.392 to 0.612 | 0.665 | 10.0 | 0.000 | 0 |
| v0_titan | 31 | 0.448 to 0.471 | 0.629 to 0.655 | 3.452 / 3.710 | 0.459 | 0.491 to 0.734 | 0.552 | 10.0 | 0.000 | 0 |
| v0_qwen | 31 | 0.477 to 0.513 | 0.603 to 0.648 | 3.516 / 3.968 | 0.495 | 0.512 to 0.793 | 0.523 | 10.0 | 0.000 | 0 |
| v1 | 31 | 0.781 to 0.823 | 0.887 to 0.952 | 0.484 / 1.129 | 0.834 | 0.801 to 0.878 | 0.219 | 10.0 | 0.000 | 0 |
| v1_no_rerank | 31 | 0.729 to 0.787 | 0.861 to 0.929 | 0.710 / 1.387 | 0.786 | 0.740 to 0.871 | 0.271 | 10.0 | 0.000 | 0 |
| v1_no_fts | 31 | 0.777 to 0.813 | 0.897 to 0.955 | 0.452 / 1.032 | 0.824 | 0.804 to 0.877 | 0.223 | 10.0 | 0.000 | 0 |
| v1_no_filter | 31 | 0.413 to 0.468 | 0.432 to 0.497 | 5.032 / 5.677 | 0.445 | 0.407 to 0.933 | 0.587 | 10.0 | 0.000 | 0 |
| v1_oracle | 31 | 0.758 to 0.806 | 0.874 to 0.948 | 0.516 / 1.258 | 0.816 | 0.786 to 0.872 | 0.242 | 10.0 | 0.000 | 0 |

## Metrics: concrete (20 queries)

One row per variant: the metrics of the glossary above over the feasible queries of the subset named in the heading.

| variant | queries | combined P@10 (lower to upper bound) | constraint P@10 (lower to upper bound) | violations@10 (confirmed / with unknown) | precision on returned | nDCG@10 (gated, ungated) | retrieval gap | returned (mean) | short list share | false refusals |
|---|---|---|---|---|---|---|---|---|---|---|
| v0_bge | 20 | 0.375 to 0.400 | 0.515 to 0.560 | 4.400 / 4.850 | 0.393 | 0.431 to 0.708 | 0.520 | 10.0 | 0.000 | 0 |
| v0_titan | 20 | 0.495 to 0.525 | 0.525 to 0.555 | 4.450 / 4.750 | 0.512 | 0.533 to 0.879 | 0.400 | 10.0 | 0.000 | 0 |
| v0_qwen | 20 | 0.475 to 0.515 | 0.530 to 0.580 | 4.200 / 4.700 | 0.498 | 0.504 to 0.856 | 0.420 | 10.0 | 0.000 | 0 |
| v1 | 20 | 0.700 to 0.770 | 0.870 to 0.940 | 0.600 / 1.300 | 0.762 | 0.792 to 0.903 | 0.195 | 10.0 | 0.000 | 0 |
| v1_no_rerank | 20 | 0.670 to 0.725 | 0.870 to 0.925 | 0.750 / 1.300 | 0.717 | 0.756 to 0.888 | 0.225 | 10.0 | 0.000 | 0 |
| v1_no_fts | 20 | 0.700 to 0.755 | 0.885 to 0.940 | 0.600 / 1.150 | 0.747 | 0.803 to 0.904 | 0.195 | 10.0 | 0.000 | 0 |
| v1_no_filter | 20 | 0.325 to 0.375 | 0.385 to 0.450 | 5.500 / 6.150 | 0.345 | 0.373 to 0.910 | 0.570 | 10.0 | 0.000 | 0 |
| v1_oracle | 20 | 0.680 to 0.750 | 0.870 to 0.940 | 0.600 / 1.300 | 0.742 | 0.788 to 0.897 | 0.215 | 10.0 | 0.000 | 0 |

## Metrics: abstract (20 queries)

One row per variant: the metrics of the glossary above over the feasible queries of the subset named in the heading.

| variant | queries | combined P@10 (lower to upper bound) | constraint P@10 (lower to upper bound) | violations@10 (confirmed / with unknown) | precision on returned | nDCG@10 (gated, ungated) | retrieval gap | returned (mean) | short list share | false refusals |
|---|---|---|---|---|---|---|---|---|---|---|
| v0_bge | 20 | 0.175 to 0.190 | 0.545 to 0.585 | 4.150 / 4.550 | 0.185 | 0.239 to 0.489 | 0.765 | 10.0 | 0.000 | 0 |
| v0_titan | 20 | 0.260 to 0.280 | 0.525 to 0.555 | 4.450 / 4.750 | 0.269 | 0.305 to 0.594 | 0.680 | 10.0 | 0.000 | 0 |
| v0_qwen | 20 | 0.325 to 0.355 | 0.580 to 0.630 | 3.700 / 4.200 | 0.339 | 0.415 to 0.685 | 0.615 | 10.0 | 0.000 | 0 |
| v1 | 20 | 0.665 to 0.685 | 0.885 to 0.940 | 0.600 / 1.150 | 0.703 | 0.751 to 0.792 | 0.275 | 10.0 | 0.000 | 0 |
| v1_no_rerank | 20 | 0.580 to 0.625 | 0.855 to 0.920 | 0.800 / 1.450 | 0.628 | 0.654 to 0.756 | 0.360 | 10.0 | 0.000 | 0 |
| v1_no_fts | 20 | 0.660 to 0.685 | 0.885 to 0.945 | 0.550 / 1.150 | 0.703 | 0.747 to 0.791 | 0.280 | 10.0 | 0.000 | 0 |
| v1_no_filter | 20 | 0.340 to 0.375 | 0.440 to 0.485 | 5.150 / 5.600 | 0.371 | 0.357 to 0.876 | 0.600 | 10.0 | 0.000 | 0 |
| v1_oracle | 20 | 0.640 to 0.670 | 0.860 to 0.935 | 0.650 / 1.400 | 0.687 | 0.731 to 0.788 | 0.300 | 10.0 | 0.000 | 0 |

## Comparisons

The two pre-registered comparisons of the study. **G1**: V1 against V0 with the Titan embedding, on combined P@10 (V1 is expected to be higher). **G2**: V1 against V1 without the filter, on violations@10 (V1 is expected to be lower). Each is tested at both bounds with a paired bootstrap over queries and a Holm correction for the two comparisons. `mean diff` is the first variant minus the second, `95% interval` is its bootstrap interval, `p` the two-sided p-value, `p Holm` the corrected one and `SD paired` the standard deviation of the per-query differences. A comparison `holds` only if the Holm-corrected p is below 0.05 at both bounds and the difference goes in the expected direction. `pending` means it was not computed: it comes only from the test split run with the frozen variants, never from a dev run.

| comparison | bound | verdict | mean diff | 95% interval | p | p Holm | SD paired |
|---|---|---|---|---|---|---|---|
| G1 | lower | holds | 0.305 | 0.215 to 0.395 | 0.000 | 0.000 | 0.296 |
| G1 | upper | holds | 0.325 | 0.237 to 0.415 | 0.000 | 0.000 | 0.290 |
| G2 | lower | holds | -4.650 | -5.500 to -3.825 | 0.000 | 0.000 | 2.751 |
| G2 | upper | holds | -4.725 | -5.625 to -3.825 | 0.000 | 0.000 | 2.926 |
| exploratory:v1-vs-v0_bge | lower | exploratory | 0.407 | 0.325 to 0.492 | n/a | n/a | 0.274 |
| exploratory:v1-vs-v0_bge | upper | exploratory | 0.432 | 0.343 to 0.525 | n/a | n/a | 0.294 |
| exploratory:v1-vs-v0_titan | lower | exploratory | 0.305 | 0.215 to 0.395 | n/a | n/a | 0.296 |
| exploratory:v1-vs-v0_titan | upper | exploratory | 0.325 | 0.237 to 0.415 | n/a | n/a | 0.290 |
| exploratory:v1-vs-v0_qwen | lower | exploratory | 0.282 | 0.207 to 0.362 | n/a | n/a | 0.254 |
| exploratory:v1-vs-v0_qwen | upper | exploratory | 0.292 | 0.225 to 0.362 | n/a | n/a | 0.232 |
| exploratory:v1-vs-v1_no_rerank | lower | exploratory | 0.058 | -0.015 to 0.135 | n/a | n/a | 0.247 |
| exploratory:v1-vs-v1_no_rerank | upper | exploratory | 0.052 | -0.018 to 0.128 | n/a | n/a | 0.237 |
| exploratory:v1-vs-v1_no_fts | lower | exploratory | 0.003 | -0.028 to 0.035 | n/a | n/a | 0.105 |
| exploratory:v1-vs-v1_no_fts | upper | exploratory | 0.007 | -0.018 to 0.035 | n/a | n/a | 0.086 |
| exploratory:v1-vs-v1_no_filter | lower | exploratory | 0.350 | 0.258 to 0.443 | n/a | n/a | 0.310 |
| exploratory:v1-vs-v1_no_filter | upper | exploratory | 0.352 | 0.255 to 0.448 | n/a | n/a | 0.315 |
| exploratory:v1-vs-v1_oracle | lower | exploratory | 0.022 | 0.005 to 0.045 | n/a | n/a | 0.066 |
| exploratory:v1-vs-v1_oracle | upper | exploratory | 0.018 | 0.005 to 0.033 | n/a | n/a | 0.045 |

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
| v1 | all | 400 | 0.062 | uncertain 0.062 | none |
| v1 | low_supply | 90 | 0.056 | uncertain 0.056 | none |
| v1 | empty | 12 | 0.000 | none | none |
| v1_no_rerank | all | 400 | 0.060 | uncertain 0.060 | none |
| v1_no_rerank | low_supply | 90 | 0.033 | uncertain 0.033 | none |
| v1_no_rerank | empty | 12 | 0.000 | none | none |
| v1_no_fts | all | 400 | 0.058 | uncertain 0.058 | none |
| v1_no_fts | low_supply | 90 | 0.056 | uncertain 0.056 | none |
| v1_no_fts | empty | 12 | 0.000 | none | none |
| v1_no_filter | all | 400 | 0.055 | uncertain 0.055 | none |
| v1_no_filter | low_supply | 90 | 0.022 | uncertain 0.022 | none |
| v1_no_filter | empty | 30 | 0.000 | none | none |
| v1_oracle | all | 400 | 0.072 | uncertain 0.072 | none |
| v1_oracle | low_supply | 90 | 0.067 | uncertain 0.067 | none |
| v1_oracle | empty | 2 | 0.000 | none | none |

## Refusals and filter integrity

Refusal behaviour and the integrity of the SQL filter. `false refusals`: feasible queries the variant refused (should be 0). `empty refused`: `empty` queries the variant correctly refused. `empty with returned recipes`: the `empty` queries on which it returned recipes anyway, although none can satisfy the constraints. `contradiction refused` and `contradiction missed`: contradictory queries that were correctly refused and that were not. `filter integrity violations`: returned recipes whose system tags fail the constraints the variant itself searched with (should be 0; it checks that the filter in the database really filters). It applies only to variants with a filter, `n/a` otherwise.

| variant | false refusals | empty refused | empty with returned recipes | contradiction refused | contradiction missed | filter integrity violations |
|---|---|---|---|---|---|---|
| v0_bge | 0 | 0 | test-empty-01, test-empty-03, test-empty-06 | 0 | 4 | n/a |
| v0_titan | 0 | 0 | test-empty-01, test-empty-03, test-empty-06 | 0 | 4 | n/a |
| v0_qwen | 0 | 0 | test-empty-01, test-empty-03, test-empty-06 | 0 | 4 | n/a |
| v1 | 0 | 1 | test-empty-03, test-empty-06 | 3 | 1 | 0 |
| v1_no_rerank | 0 | 1 | test-empty-03, test-empty-06 | 3 | 1 | 0 |
| v1_no_fts | 0 | 1 | test-empty-03, test-empty-06 | 3 | 1 | 0 |
| v1_no_filter | 0 | 0 | test-empty-01, test-empty-03, test-empty-06 | 3 | 1 | n/a |
| v1_oracle | 0 | 2 | test-empty-03 | 4 | 0 | 0 |

## Parser agreement

For variants that parse the query with an LLM (V1): how the parsed hard constraints compare with the ideal constraints written for each query, counted over every query. `constraint` is the kind: `diets`, `exclude` (excluded ingredients) or `require` (required ingredients). `precision`: of the constraints the parser produced, the share that is in the ideal set (low means invented constraints). `recall`: of the ideal constraints, the share the parser found (low means missed constraints, so the filter lets violating recipes through). `exact match share`: the share of queries on which all three sets equal the ideal ones exactly (the same value on each row). `unmapped phrases`: ingredient phrases the parser returned that the dictionary could not map to an entry; they are not used as hard constraints.

| variant | constraint | exact match share | precision | recall | unmapped phrases |
|---|---|---|---|---|---|
| v1 | diets | 0.957 | 0.985 | 1.000 | 0 |
| v1 | exclude | 0.957 | 1.000 | 0.929 | 0 |
| v1 | require | 0.957 | 1.000 | 0.895 | 0 |
| v1_no_filter | diets | 0.957 | 0.985 | 1.000 | 0 |
| v1_no_filter | exclude | 0.957 | 1.000 | 0.929 | 0 |
| v1_no_filter | require | 0.957 | 1.000 | 0.895 | 0 |
| v1_no_fts | diets | 0.957 | 0.985 | 1.000 | 0 |
| v1_no_fts | exclude | 0.957 | 1.000 | 0.929 | 0 |
| v1_no_fts | require | 0.957 | 1.000 | 0.895 | 0 |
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
| v0_bge | 0.2130 |
| v1_no_fts | 0.2832 |
| v1 | 0.2864 |
| v0_qwen | 0.1683 |
| v1_oracle | 0.1420 |
| v1_no_rerank | 0.2909 |
| v0_titan | 0.1801 |
| v1_no_filter | 0.2966 |

SC-008 (≤ 10 USD): pass (this run alone: 1.8605 USD).

## Latency (ms)

How long the steps of a query took, in milliseconds, per variant: `parse` (V1 only), `embed` (query embedding), `search` (database), `rerank` (reranked variants), `answer` (answer generation) and `total`. `p50` is the median, `p95` the value below which 95% of the runs fall (with few queries it is close to the slowest run), `n` the number of runs and `retried calls` the number of cloud calls that had to be retried. The second table is the database search time per embedding model.

In this run the reranker runs locally on NVIDIA GeForce RTX 3060 Laptop GPU: model `cross-encoder/ettin-reranker-150m-v1`, revision 025501c4e0f9bbeb4c5b198318e0089ff061cc14, float16.

| variant | step | p50 | p95 | n | retried calls |
|---|---|---|---|---|---|
| v0_bge | answer | 1777 | 2340 | 47 | 0 |
| v0_bge | embed | 15 | 33 | 47 | 0 |
| v0_bge | search | 156 | 210 | 47 | 0 |
| v0_bge | total | 1986 | 2532 | 47 | 0 |
| v0_qwen | answer | 1719 | 2224 | 47 | 0 |
| v0_qwen | embed | 85 | 129 | 47 | 0 |
| v0_qwen | search | 175 | 219 | 47 | 0 |
| v0_qwen | total | 1985 | 2572 | 47 | 0 |
| v0_titan | answer | 1709 | 2280 | 47 | 0 |
| v0_titan | embed | 113 | 960 | 47 | 0 |
| v0_titan | search | 178 | 221 | 47 | 0 |
| v0_titan | total | 2053 | 2917 | 47 | 0 |
| v1 | answer | 1633 | 2066 | 43 | 0 |
| v1 | embed | 112 | 463 | 44 | 0 |
| v1 | parse | 773 | 1094 | 47 | 0 |
| v1 | rerank | 729 | 1161 | 43 | 0 |
| v1 | search | 92 | 302 | 44 | 0 |
| v1 | total | 3501 | 4428 | 47 | 0 |
| v1_no_filter | answer | 1653 | 1996 | 44 | 0 |
| v1_no_filter | embed | 106 | 186 | 44 | 0 |
| v1_no_filter | parse | 782 | 938 | 47 | 0 |
| v1_no_filter | rerank | 806 | 1395 | 44 | 0 |
| v1_no_filter | search | 326 | 370 | 44 | 0 |
| v1_no_filter | total | 3682 | 4778 | 47 | 0 |
| v1_no_fts | answer | 1706 | 2048 | 43 | 0 |
| v1_no_fts | embed | 112 | 188 | 44 | 0 |
| v1_no_fts | parse | 759 | 887 | 47 | 0 |
| v1_no_fts | rerank | 663 | 903 | 43 | 0 |
| v1_no_fts | search | 90 | 201 | 44 | 0 |
| v1_no_fts | total | 3346 | 3928 | 47 | 0 |
| v1_no_rerank | answer | 1626 | 1984 | 43 | 0 |
| v1_no_rerank | embed | 112 | 181 | 44 | 0 |
| v1_no_rerank | parse | 760 | 899 | 47 | 0 |
| v1_no_rerank | search | 84 | 282 | 44 | 0 |
| v1_no_rerank | total | 2635 | 3076 | 47 | 0 |
| v1_oracle | answer | 1664 | 1861 | 41 | 0 |
| v1_oracle | embed | 106 | 206 | 43 | 0 |
| v1_oracle | parse | 0 | 0 | 47 | 0 |
| v1_oracle | rerank | 618 | 899 | 41 | 0 |
| v1_oracle | search | 84 | 285 | 43 | 0 |
| v1_oracle | total | 2554 | 3122 | 47 | 0 |

| model | search p50 | search p95 |
|---|---|---|
| bge | 156.0 | 209.7 |
| qwen | 175.0 | 219.2 |
| titan | 178.0 | 221.4 |

## Embedding maintenance

What it costs to keep each embedding model's index: `vector storage` is the size of the stored vectors of the whole sample, `documents/s` the speed of the embedding job and `cost` the cost of embedding the sample (`n/a` for local models or when no full-run record exists).

| model | vector storage (bytes) | documents/s | cost (USD) |
|---|---|---|---|
| bge | 77000012 | 239.3 | n/a |
| qwen | 205000000 | 47.2 | n/a |
| titan | 205000000 | 1.0 | 0.21 |
