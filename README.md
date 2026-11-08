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

> Status: the index (plan block 3) is in place. Evaluation, variants and results come next.

## Data and licensing

The corpus is a 50k sample of [RecipeNLG](https://recipenlg.cs.put.poznan.pl/), which is licensed
for research only. **This repository contains no recipe data**: only code, aggregate metrics and
single examples. You need to request the dataset yourself. The RecipeNLG `NER` column is used only
for evaluation, never by the search system.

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

## Results

Coming with plan blocks 4–10.
