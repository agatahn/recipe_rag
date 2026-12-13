# Recipes RAG with hard constraints

Recipe search where some parts of a request are not negotiable: diets (vegan, gluten-free, ...),
excluded ingredients ("no onion") and required ingredients ("with chickpeas"). The project compares
two pipelines on the same 50k-recipe corpus and the same query set:

- **V0**: plain vector search, one variant per embedding model;
- **V1**: hybrid search where hard constraints are SQL filters applied before ranking, then
  vector + full-text retrieval and a local reranker, plus control variants.

The question is how much constraint precision comes from the pipeline design rather than from the
embedding model. The main design principles and decisions are summarised in
[Design principles and key decisions](#design-principles-and-key-decisions) below. The full plan,
the decision log and the feature specifications are working documents (in Polish) kept outside this
repository.

> Status: the index, the evaluation set and the comparison of all eight variants are in place, including the pre-registered comparisons G1 and G2, which both hold (see [Results](#results)). A local MCP server lets Claude Code search the recipes (see [MCP server for Claude Code](#mcp-server-for-claude-code)). Still to come: further validation of the judges.

## Design principles and key decisions

**Thesis.** Semantic similarity is not constraint satisfaction. A naive retriever asked for a
gluten-free recipe returns a dish with soy sauce, because the text matches perfectly.

**Principles the code follows**

1. **The system sees only recipe text**: title, raw ingredient lines and directions. Production data
   has no clean metadata, so extraction at load time is part of the system. The RecipeNLG `NER`
   column is evaluation-only and no system code reads it.
2. **Ground truth is independent of the system.** Returned recipes are judged by evaluation judges
   that read the full recipe text and do not use the system's dictionary: a small constraint model
   (Strands Decider 2B) and an LLM topic judge. The judges are validated against hand labels, and
   they are never part of the system (not in the filter, the ranking or the answer). Otherwise a
   filter judged by its own blind spots would score its errors as correct.
3. **One dictionary owns the domain knowledge.** Tags are computed by the project's ingredient
   dictionary on raw ingredient lines: `ingredient_terms` (for required ingredients), `all_terms`
   (for excluded ones, including the base of derived products such as soy sauce) and `diets`. Diets
   are stored as positive tags, so each constraint is one containment or overlap condition.
4. **A diet tag is a claim of absence, not a guarantee.** It means that at least one ingredient line
   was recognised and no recognised line must violate the diet. A line with alternatives violates
   only if every alternative does, an ambiguous ingredient is assumed to violate, and a recipe with
   no recognised line gets no diet tags. Docs, answers and the evaluation never claim more.
5. **Hard constraints filter before ranking.** Diets, excluded and required dictionary ingredients
   are applied in the SQL `WHERE` clause, never in Python after ranking. The ranking channels get the
   query without its hard constraints. An ingredient outside the dictionary is a soft signal and
   never a filter.
6. **Contradictions are refused by code.** A required ingredient that violates a requested diet, or
   that equals or derives from an excluded one, is refused before any search, with a templated
   explanation and no model call.
7. **A fair comparison needs a shared core.** Variants are switches over one code path, not forks, and
   every variant returns the same contract. All embedding models get the same input: one recipe is one
   document, with no chunking, and model-specific prefixes are fixed constants.
8. **Freeze, then measure.** The query set, thresholds and judges are frozen before the test split is
   run, and so is the variant configuration (tags `eval-freeze-1` and `variants-freeze-2`). Two
   primary comparisons were fixed in advance: G1, `v1` against `v0_titan` on strict combined P@10, and
   G2, `v1` against `v1_no_filter` on violations@10. Tuning on the dev split touches only V1.
9. **No paid resource is left running.** The reranker runs on the local machine; the only cloud
   costs are per call (Titan embeddings and Claude on Bedrock).

**Key decisions**

| Area | Decision | Why |
|---|---|---|
| Embeddings | Three models behind one interface: `bge-small` (local), Titan Text Embeddings V2 (Bedrock) and Qwen3-Embedding-0.6B (local) | Three roles that span the quality range, so the cost of cheaper options can be measured; Titan and Qwen3 share the vector size (1024), so their difference comes from the model, not the dimensions |
| Storage and search | PostgreSQL 16 + pgvector with raw parameterized SQL, no ORM; one full-text index over the whole recipe with weighted sections | One database holds recipes, embeddings, call records and the evaluation schema, with the same code locally and in the cloud; the SQL is part of what the project demonstrates |
| Retrieval channels | Vector search gets `search_text` and full-text search gets `keywords`, both produced by the parser from the query minus its hard constraints; results are fused with reciprocal rank fusion | Constraints must not leak into ranking, where similarity cannot enforce them |
| Reranker | A local open-weight cross-encoder, `cross-encoder/ettin-reranker-150m-v1` (Apache-2.0) | No paid resource. The earlier plan, Cohere Rerank 3.5 on a SageMaker endpoint, was dropped for the cost and risk of a paid endpoint |
| Agent (V2) | Deferred; contradiction checking lives in `core/` as plain code | The verifier's checks are either plain code (contradictions) or belong in tagging (ingredients mentioned only in the directions); a topic-in-title rejection would be a bad reason to reject and would inflate topic scores by construction |
| Evaluation | Judges instead of the `NER` column or topic-in-title; every metric has a lower and an upper bound for `unknown` judgments | `NER` errors are systematic (lost modifiers and alternatives), and a judge's doubt must not hide inside a number |
| Languages | Evaluation queries are in English, like the corpus | No translation noise in the measurement |
| Region | Every cloud call of the system goes to Amazon Bedrock in eu-north-1 (Titan and Claude) | One Region keeps cost, latency and access simple |

## Data and licensing

The corpus is a 50k sample of [RecipeNLG](https://recipenlg.cs.put.poznan.pl/), which is licensed
for research only. **This repository contains no recipe data**: only code, aggregate metrics and
single examples. You need to request the dataset yourself. The RecipeNLG `NER` column is used only
for evaluation, never by the search system.

The code is released under the [MIT License](LICENSE). The license covers this repository only,
not the RecipeNLG corpus or the models used, which keep their own terms.

## Setup

Requirements: Python 3.12 with [uv](https://docs.astral.sh/uv/), Docker, and an AWS account with
Bedrock access in eu-north-1 (the project's AWS Region) to Titan Text Embeddings V2 (embeddings) and
Claude Haiku 4.5 (the V1 parser and the answers). The reranked variants, `v1` included, use a CUDA GPU
by default; without one, set the two CPU settings described under "Reranker" below.

```
uv sync --extra local          # --extra local adds sentence-transformers/torch for bge, Qwen3 and the reranker
uv run hf download cross-encoder/ettin-reranker-150m-v1   # once: the reranker never downloads at run time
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
2026-11-07). Its wall-clock time reflects the account's on-demand rate
limit (about 1.4 recipes/s, throttled above a few requests per second), not the model's speed. The longest recipe is 2 504 Titan tokens, well under its 8 192 limit.

## Variants

The eight variants are switches over one code path (`core/pipeline.py`, with the V1 steps up to the
reranker in `core/retrieval.py`, which the MCP server shares); a control variant turns off or
replaces exactly one step of V1.

| Variant | Parser | SQL filter | Full text | Reranker | Notes |
|---|---|---|---|---|---|
| `v0_bge`, `v0_titan`, `v0_qwen` | no | no | no | no | raw query, cosine over one embedding |
| `v1` | yes | yes | yes | yes | the full pipeline, Titan embeddings |
| `v1_no_rerank` | yes | yes | yes | no | fused order |
| `v1_no_fts` | yes | yes | no | yes | vector channel only |
| `v1_no_filter` | yes | no | yes | yes | same constraints, not applied |
| `v1_oracle` | no (ideal constraints) | yes | yes | yes | constraints and search texts from the query file instead of the parser |

Every variant returns `{recipe_ids (at most 10), answer, status: ok | refused}`. A request whose
required ingredient violates a requested diet or equals an excluded one is refused by code, before any
search, without a model call. All embedding models receive the same recipe text; the query and document
prefixes are fixed constants in `core/embeddings/`. V1 filters only on dictionary entries: an ingredient
outside the dictionary is a soft ranking signal, never a filter.

**Region and hosting.** Titan embeddings and every Claude call of the system go through Amazon Bedrock
in eu-north-1. The reranker is local and needs no cloud resource.

**Reranker.** `v1`, `v1_no_fts`, `v1_no_filter` and `v1_oracle` order up to 50 fused candidates with
`cross-encoder/ettin-reranker-150m-v1` (sentence-transformers `CrossEncoder`). It reads the search text
and the full recipe text (maximum length 4096 tokens; the longest recipe is about 2 600).

- **Device.** By default the GPU with fp16 weights (measured on an RTX 3060 Laptop). The CPU works too
  but is slow, about 18 s per query of 50 candidates against a median of 0.73 s on that GPU; set
  `RECIPES_RAG_RERANKER_DEVICE=cpu` and `RECIPES_RAG_RERANKER_DTYPE=float32`. On 11 dev queries the CPU
  returned the same 10 recipes as the GPU, in a different order for 2.
- **No fallback.** An offline check runs before any query. If the model is not downloaded or the device
  is unusable, a dev run refuses the reranked variants and runs the others, and a test run is refused
  as a whole (except a resumed one with no reranked query left to run). The device is never switched
  silently.
- **Model choice.** Made on 8 feasible dev queries (local dev runs, not in `results/`) with a rule fixed beforehand: reranking p95 at most
  2 s, then ranking quality. `Qwen/Qwen3-Reranker-0.6B` scored higher there (strict P@10 lower bound
  0.500 against 0.438, nDCG@10 0.597 against 0.575) but took 2.72 s at p95; Ettin took 0.97 s.

**Run it.**

```
uv run recipes-search "vegan curry without peanuts" --variant v1
uv run recipes-eval run --split dev                      # dev queries, several at once
uv run recipes-eval variants freeze --reason "why"         # then commit and tag
uv run recipes-eval run --split test                     # needs the freeze; one query at a time
uv run recipes-eval judge run --judge decider --results RUN_ID        # then --judge llm
uv run recipes-eval report results --run RUN_ID          # full report in data/, summary in results/
#   add --supersedes OLD_RUN_ID to mark an earlier run's numbers as preliminary
uv run recipes-eval rerank-compare --run RUN_ID --variant v1 --device cpu   # same top 10 on another device?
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
  the report gives the number of dev runs made before the variant freeze. The reranker model was
  also chosen on dev.
- Latency is measured on the author's laptop with a local database, so it is a comparison between
  variants, not a production figure.

## Evaluation

Block 4 builds the evaluation set and the judges that every pipeline variant is later measured with.
Everything lives in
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
  them stays `unknown`, not wrong, until the run's results are judged.

## Results

Run `test-2c74dfcb-b67a58c0` on the frozen test set: all eight variants on 47 queries (40 `feasible`,
3 `empty`, 4 `contradiction`), 376 results, no failures, 1.86 USD of cloud calls by the system (judges
not included). In `v1` the local reranking step took 729 ms at the median and 1161 ms at p95 (RTX 3060
Laptop). Full tables and intervals are in
[results/test-2c74dfcb-b67a58c0.md](results/test-2c74dfcb-b67a58c0.md).

The table covers the 40 feasible queries. Strict combined P@10 is the share of the 10 slots filled with
a recipe that the judges find to satisfy every constraint and to be on topic; the range runs from "an
unknown judgment is wrong" to "an unknown judgment is right". Confirmed violations is the mean number of
returned recipes per query that the judge clearly marks as breaking a constraint.

| Variant | Strict combined P@10 | Confirmed violations in the top 10 |
|---|---|---|
| `v0_bge` | 0.275 to 0.295 | 4.28 |
| `v0_titan` | 0.378 to 0.403 | 4.45 |
| `v0_qwen` | 0.400 to 0.435 | 3.95 |
| `v1` | 0.682 to 0.728 | 0.60 |
| `v1_no_rerank` | 0.625 to 0.675 | 0.78 |
| `v1_no_fts` | 0.680 to 0.720 | 0.58 |
| `v1_no_filter` | 0.333 to 0.375 | 5.33 |
| `v1_oracle` | 0.660 to 0.710 | 0.63 |

**Pre-registered comparisons** (paired bootstrap over queries, Holm correction; both hold at the lower
and the upper bound; the figures here are the lower bound):

- **G1 holds**: `v1` against `v0_titan` on strict combined P@10, mean difference +0.305
  (95% interval 0.215 to 0.395).
- **G2 holds**: `v1` against `v1_no_filter` on violations@10, mean difference -4.65
  (95% interval -5.50 to -3.83).

**Refusals.** `v1_oracle` refused all 4 contradiction queries and no feasible one; `v1`, which depends
on the LLM parser, refused 3 of the 4. No variant refused a feasible query.

**What to keep in mind**

- The large gain of `v1` comes mainly from the SQL filter. The reranker alone (`v1` against
  `v1_no_rerank`) adds +0.058 strict combined P@10 (95% interval -0.015 to 0.135). This comparison is exploratory and not tested, and the interval
  includes zero.
- Full-text search adds almost nothing on this set (`v1` against `v1_no_fts`: +0.003).
- `v1_oracle` is **not** an upper bound: it scores slightly below `v1`. It gets the ideal constraints,
  but also the search text and keywords written in the query file instead of the parser's; that is a
  likely reason, which has not been tested.
- Diet tags come from ingredient lines only, so a recipe tagged vegan can still mention chicken in its
  directions. A tag is never a guarantee.
- This is a small study: 40 feasible queries, judges validated on about 40 hand-labelled recipes, nine
  queries with low supply and only three `empty` queries.

The earlier run [test-ee37d755-a0b0d77d](results/test-ee37d755-a0b0d77d.md), made without the reranked
variants, is superseded by this one.

## MCP server for Claude Code

`recipes-mcp` is a local [MCP](https://modelcontextprotocol.io) server over stdio. Claude Code is the
agent: it plans, calls the search as often as it needs and writes the answer. The server only runs
the V1 retrieval and makes no LLM call of its own: no parser and no generated answer.

**Prerequisites.** The database (`docker compose up -d`) with Titan embeddings loaded, the Ettin
weights in the local Hugging Face cache, a CUDA GPU for the reranker, and AWS credentials for the
Titan query embedding (`AWS_PROFILE` in `.env`). The server starts without them; the first tool call
that needs a missing part returns an error that names the fix, and the next call tries again.

**Register it** once, from the folder where you run Claude Code (`local` scope keeps the machine
path out of any committed file):

```
claude mcp add --transport stdio --scope local recipes -- uv run --directory <absolute path to this repo> recipes-mcp
```

**Tools.**

- `search_recipes`: `diets` (`vegan`, `vegetarian`, `gluten_free`, `dairy_free`, `nut_free`),
  `require_ingredients` and `exclude_ingredients` (at most 20 phrases), `ranking_text` (a short
  description of the dish, at most 500 characters, without diets or excluded ingredients),
  `keywords` (up to 8 literal terms), `exclude_ids` (up to 100 recipe ids to leave out, for example
  ones already chosen) and `limit` (1 to 10, default 10). It returns up to 10 recipes with id, title
  and ingredient lines, or a refusal with an explanation (a contradiction such as vegan with egg, or
  constraints no recipe meets).
- `get_recipe`: the full text of one recipe (ingredient lines and directions), for checking a
  recipe before using it.

**Limits.** Diet tags and the filters come from ingredient lines only, so a diet tag means that no
line was detected that violates the diet; it is not a guarantee. Ingredient phrases that the
dictionary does not know, or phrases with alternatives ("butter or margarine"), are searched but not
filtered; every response lists them under `not_enforced`. The first call loads the reranker and
takes about half a minute; after that, in a run of `recipes-eval mcp-latency` over the 10 dev
queries on a laptop GPU (RTX 3060 Laptop), 95% of searches finished within one second and the
slowest took about two.

**Example.** Asked "Plan vegan breakfasts for 5 days: 2 sweet and 3 savoury. Use the recipes
tools.", Claude Code made three vegan searches (the third left out the ten recipes its savoury search had
returned)
and opened all five chosen recipes with `get_recipe`. The plan:

| Day | Type | Recipe |
|---|---|---|
| Mon | savoury | Spinach And Sweet Potato Tofu Scramble |
| Tue | sweet | Vegan Oatmeal Pancakes |
| Wed | savoury | Avocado Toast With Tomato-Corn Salsa |
| Thu | savoury | Southwest Breakfast Hash |
| Fri | sweet | Warm Quinoa Breakfast Porridge |

It also dropped one vegan-tagged pancake recipe because one ingredient line offered dairy yoghurt as
an alternative to a plant-based one: exactly the case the diet-tag note describes.

Extracting the shared V1 function changed code under the variant freeze, without changing any
variant's output (characterization tests). `recipes-eval run --split test` is therefore refused
until a new variant freeze.
