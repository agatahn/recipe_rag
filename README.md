# Recipes RAG with hard constraints

Recipe search where some parts of a request are not negotiable: diets (vegan, gluten-free, ...),
excluded ingredients ("no onion") and required ingredients ("with chickpeas"). The project compares
two pipelines on the same 50k-recipe corpus and the same query set:

- **V0**: plain vector search, one variant per embedding model;
- **V1**: hybrid search where hard constraints are SQL filters applied before ranking, then
  vector + full-text retrieval and a reranker, plus control variants.

The question is how much constraint precision comes from the pipeline design rather than from the
embedding model. Design and decisions: [docs/plan.md](docs/plan.md) and
[docs/decisions.md](docs/decisions.md) (in Polish); feature specs in [specs/](specs/).

> Status: the index (block 3), the evaluation set (block 4) and the first results of V0 and V1 without the reranker (block 5) are in place. The reranked variants, and with them the pre-registered comparisons G1 and G2, are still to do.

## Data and licensing

The corpus is a 50k sample of [RecipeNLG](https://recipenlg.cs.put.poznan.pl/), which is licensed
for research only. **This repository contains no recipe data**: only code, aggregate metrics and
single examples. You need to request the dataset yourself. The RecipeNLG `NER` column is used only
for evaluation, never by the search system.

The code is released under the [MIT License](LICENSE). The license covers this repository only,
not the RecipeNLG corpus or the models used, which keep their own terms.

## Setup

Requirements: Python 3.12 with [uv](https://docs.astral.sh/uv/), Docker, and for the Titan
embeddings an AWS account with Bedrock access to Titan Text Embeddings V2 in eu-north-1 (the
project's AWS Region; override with `AWS_REGION`).

```
uv sync --extra local          # --extra local adds sentence-transformers/torch for bge and Qwen3
cp .env.example .env           # Kaggle credentials; AWS_PROFILE for Titan; optional overrides
docker compose up -d           # PostgreSQL 16 + pgvector 0.8.7 on 127.0.0.1:5432

uv run prepare-data            # download RecipeNLG, draw the 50k stratified sample, stats
uv run tag-recipes             # dictionary tags: ingredient_terms, all_terms, diets
uv run load-index              # schema + idempotent load of recipes and tags

uv run embed-recipes --model qwen --benchmark   # time 1000 recipes before the full run
uv run embed-recipes --model bge
uv run embed-recipes --model qwen
uv run embed-recipes --model titan              # paid, see "Embedding cost" below
```

Every `embed-recipes` run is resumable: it embeds only recipes that have no vector for that model
yet, so after an interruption run the same command again. Run records and a summary go to
`data/stats/embedding_runs.jsonl` and `data/stats/embeddings.md`.

Tests: `uv run pytest` (offline), `uv run pytest -m integration` (needs Docker),
`uv run pytest -m models` (downloads bge-small).

## Model input rules

All three models embed the same document text, one recipe per document, without chunking:

```
{title}

Ingredients:
{one ingredient line per line}

Directions:
{one step per line}
```

| Model | Dimensions | Document prefix | Query prefix | Input limit (tokens) |
|---|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | 384 | none | `Represent this sentence for searching relevant passages: ` | 512 |
| `Qwen/Qwen3-Embedding-0.6B` | 1024 | none | `Instruct: Given a recipe search request, retrieve recipes that satisfy it\nQuery: ` | 32 768 (capped at 4 096 locally) |
| Amazon Titan Text Embeddings V2 | 1024 | none | none | 8 192 |

Prefixes are constants in `src/recipes_rag/core/embeddings/models.py`; a test keeps this table in
sync with them. **Truncation:** bge-small silently cuts recipes longer than 512 tokens. In the
sample this affects 1 422 recipes (2.84%, measured with the model's tokenizer). Titan and
Qwen3 see every recipe in full.

## Embedding cost and time

| Model | Where | Time for 50k recipes | Throughput | Cost |
|---|---|---|---|---|
| bge-small | laptop GPU (RTX 3060 Laptop, 6 GB), fp32 | 3.5 min | 239 recipes/s | 0 |
| Qwen3-0.6B | laptop GPU (RTX 3060 Laptop, 6 GB), fp16 | 17.7 min | 47 recipes/s | 0 |
| Titan V2 | Bedrock eu-north-1, on-demand | 13.9 h (resumed twice) | 1.0 recipes/s | 0.21 USD (9 804 149 tokens) |

On the laptop CPU (16 threads) the Qwen3 benchmark had not finished 1 000 recipes after 25 minutes
(under one recipe per second, so well over half a day for the corpus); `embed-recipes` uses the GPU
when torch sees one (`RECIPES_RAG_LOCAL_DEVICE`
forces `cpu` or `cuda`). `uv sync --extra local` installs the CUDA 13.0 build of torch on Windows
and Linux.

Titan is billed at 0.021 USD per million input tokens in eu-north-1 (on-demand, AWS Price List
2026-11-07; [DP-016](docs/decisions.md)). Its wall-clock time reflects the account's on-demand rate
limit (about 1.4 recipes/s, throttled above a few requests per second), not the model's speed. The longest recipe is 2 504 Titan tokens, well under its 8 192 limit.

## Variants

The eight variants are switches over one code path (`core/pipeline.py`); a control variant turns off or
replaces exactly one step of V1 (specification: [specs/004-variants-first-results](specs/004-variants-first-results/spec.md);
decisions DP-023 to DP-026 in [docs/decisions.md](docs/decisions.md), in Polish).

| Variant | Parser | SQL filter | Full text | Reranker | Notes |
|---|---|---|---|---|---|
| `v0_bge`, `v0_titan`, `v0_qwen` | no | no | no | no | raw query, cosine over one embedding |
| `v1` | yes | yes | yes | yes | the full pipeline, Titan embeddings |
| `v1_no_rerank` | yes | yes | yes | no | fused order |
| `v1_no_fts` | yes | yes | no | yes | vector channel only |
| `v1_no_filter` | yes | no | yes | yes | same constraints, not applied |
| `v1_oracle` | no (ideal constraints) | yes | yes | yes | upper bound for the parser |

Every variant returns `{recipe_ids (at most 10), answer, status: ok | refused}`. A request whose
required ingredient violates a requested diet or equals an excluded one is refused by code, before any
search, without a model call. All embedding models receive the same recipe text; the query and document
prefixes are fixed constants in `core/embeddings/`. V1 filters only on dictionary entries: an ingredient
outside the dictionary is a soft ranking signal, never a filter.

**Region and hosting.** Everything runs in eu-north-1. Titan embeddings and every Claude call of the system
go through Amazon Bedrock. Bedrock offers no reranker in that Region, so the reranker is the same Cohere
Rerank 3.5 on a SageMaker real-time endpoint that exists only for a measurement session and is deleted
afterwards (DP-023). The reranked variants (`v1`, `v1_no_fts`, `v1_no_filter`, `v1_oracle`) run only when a
reranker package is configured; until then the comparisons G1 and G2 stay pending.

**Run it.**

```
uv run recipes-search "vegan curry without peanuts" --variant v1_no_rerank
uv run recipes-eval run --split dev                      # dev queries, several at once
uv run recipes-eval variants freeze --reason "first variant freeze"   # then commit and tag
uv run recipes-eval run --split test                     # needs the freeze; one query at a time
uv run recipes-eval judge run --judge decider --results RUN_ID        # then --judge llm
uv run recipes-eval report results --run RUN_ID          # full report in data/, summary in results/
```

The summary in `results/` holds metrics, intervals and ids only, never a title, ingredient line or
direction, and a test fails if it does. Recomputing a report from the same results and judgments gives
identical numbers.

**What the numbers do and do not show.**

- The judges were validated on about 40 hand-labelled recipes; every metric is given at a lower bound
  (an unknown judgment counts as wrong) and an upper bound (it counts as right), with the share of
  unknowns by source.
- Nine of the 40 test queries have low supply (fewer than 10 relevant recipes in the judged pools).
- Only three `empty` queries are in the test split, so numbers on them are coarse.
- Only V1 has parts that were tuned on the dev split (prompts, fusion constant, depths); V0 has none, and
  the report gives the number of dev runs made before the variant freeze.
- Latency is measured on the author's laptop with a local database, so it is a comparison between
  variants, not a production figure.

## Evaluation

Block 4 builds the evaluation set and the judges that every pipeline variant is later measured with
(specification: [specs/003-evaluation-set](specs/003-evaluation-set/spec.md); decisions
DP-013 to DP-022 in [docs/decisions.md](docs/decisions.md), in Polish). Everything lives in
`src/recipes_rag/eval/` and runs through one command, `uv run recipes-eval <step>`.

**Rebuild order** (each step is cached or idempotent): `ground-truth` (auxiliary labels from `NER` and
the dictionary) -> `queries propose|import` (62 queries: 40 test `feasible`, 3 `empty`, 4 `contradiction`
plus a dev split) -> `reference build` (unfiltered pools from three embeddings and full-text search,
rejected sample, control sets of the `empty` queries) -> `judge run --judge decider` and
`judge run --judge llm --depth 50 --skip-violators` -> `validate ...` (stage-1 thresholds from about
40 hand-labelled recipes) -> `supply` -> `empty-review` -> `freeze` and `report`. The version-controlled
inputs (`queries.json`, `annotation_guide.toml`, `thresholds.toml`, `freeze.toml`) contain no recipe text.

**Who judges what.** Returned recipes are judged from their full text by judges that do not use the
system dictionary: the Strands Decider 2B (local, on a GPU) answers the diet and ingredient questions,
and Claude Sonnet 4.6 grades the topic from 0 to 3. A diet moves to the LLM judge only if the Decider
fails the hand-label check on it (none did). The LLM judge runs through Claude Code on a subscription
(with a guard that its context holds only the judge prompt) or, with the same prompt, on Amazon Bedrock.
Judgments are cached once per (recipe, question).

**What the ground truth guarantees, and what it does not.** `NER` names miss modifiers and
alternatives, so its labels are only used to select queries and to cross-check the system tags. The
share of recipes whose diet `NER` cannot decide is 0.2 to 0.5 percent per diet (114 to 250 of 50 000),
and about 4.9 percent of `NER` names are not recognised by the dictionary
(from the cross-check report of `ground-truth`). A diet tag means "no violating ingredient was recognised", never a
guarantee.

### Limits

- One annotator, who also wrote the ingredient dictionary and the annotation guide.
- Judge errors are measured on about 40 hand-labelled recipes and reported, not corrected.
- Emptiness of the three `empty` queries is confirmed for the control set that was reviewed, not for
  the whole corpus; the review was pre-screened by a model and the author settled the unclear cases.
- Nine of the 40 test queries have fewer than 10 relevant recipes in the judged pools (low supply).
  They were kept, not replaced, because replacing them would bias the set toward easy topics; results
  are reported for all queries and for those with enough supply.
- The pools are judged to depth 50 (100 for the low-supply queries); a recipe a variant returns outside
  them is `unknown`, not wrong.

## Results

First results on the frozen test set (run `test-ee37d755-a0b0d77d`, 40 feasible queries, 10 recipes per
query, judged by the stage-1 judges; full tables and intervals in
[results/test-ee37d755-a0b0d77d.md](results/test-ee37d755-a0b0d77d.md)). Strict combined P@10 counts a
recipe only if it satisfies every constraint and is on topic; the range runs from "an unknown judgment is
wrong" to "an unknown judgment is right".

| Variant | Strict combined P@10 | Confirmed violations in the top 10 |
|---|---|---|
| `v0_bge` | 0.28 to 0.30 | 4.3 |
| `v0_titan` | 0.38 to 0.40 | 4.5 |
| `v0_qwen` | 0.40 to 0.44 | 4.0 |
| `v1_no_rerank` | 0.63 to 0.68 | 0.8 |

Read these as exploratory: the pre-registered comparisons G1 (`v1` against `v0_titan`) and G2 (`v1`
against `v1_no_filter`) need the reranker and are reported as pending. The judges are validated on about
40 recipes, nine queries have low supply, and only three `empty` queries are in the test set.
