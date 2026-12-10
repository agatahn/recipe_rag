# CLAUDE.md

RAG over recipes with hard constraints (diets, excluded/required ingredients). The goal is a public repo comparing two pipeline variants (V0 vector baseline, V1 hybrid with SQL filters + rerank, plus V1 control variants) on the same corpus and query set. A V2 agent is deferred (decision DP-008). Full plan and design decisions (DP-xxx): `docs/plan.md` and `docs/decisions.md`. These, `docs/features/`, `specs/` and the agent harness in `.claude/` are the author's local working documents, not part of the public repository (gitignored); the public summary is the README section "Design principles and key decisions".

## Language

- **Everything code-related is in English**: identifiers (variables, functions, classes, modules), docstrings, comments, log messages, exception messages, CLI help text, test names, SQL comments, config files, generated reports, commit messages, feature artifacts in `docs/features/` and `specs/`, `docs/constitution.md`, `docs/architecture.md`.
- Conversation with the user and the other project documents in `docs/` are in Polish.

## Commits

Conventional commits in English: `<type>: <description>` with types feat, fix, refactor, docs, test, chore, perf, ci; optional body as a bullet list of what changed.

## Commands

```
uv sync --extra local                     # install deps (Python 3.12); --extra local adds sentence-transformers/torch
uv run hf download cross-encoder/ettin-reranker-150m-v1   # once: the local reranker (never downloaded at run time)
uv run pytest                             # run tests (offline; integration and models deselected)
uv run pytest -m integration              # real PostgreSQL + pgvector via testcontainers (needs Docker)
uv run pytest -m models                   # downloads bge-small for a smoke test
uv run ruff format && uv run ruff check --fix   # format + lint
uv run pyright                            # type check (standard mode)
uv run prepare-data                       # block 1: download RecipeNLG, 50k sample, stats
uv run prepare-data --csv path/full_dataset.csv
uv run tag-recipes                        # block 2: ingredient_terms, all_terms, diets for the sample + coverage report
uv run measure-directions                 # block 2: diet-violating ingredients mentioned only in the directions
docker compose up -d                      # block 3: local PostgreSQL 16 + pgvector on 127.0.0.1:5432
uv run load-index                         # block 3: schema + idempotent load of sample and tags
uv run embed-recipes --model bge|qwen|titan [--limit N | --benchmark [N]]   # block 3: resumable embeddings
uv sync --extra local --extra judge       # block 4: adds the Strands Decider judge (CUDA GPU, about 6 GB)
uv run recipes-eval ground-truth          # block 4: eval.ground_truth from NER + dictionary, crosscheck report
uv run recipes-eval queries propose|import|load   # block 4: candidate queries -> review sheet -> queries.json
uv run recipes-eval reference build       # block 4: unfiltered pools, rejected sample, empty-query control sets
uv run recipes-eval judge check|run --judge decider|llm [--depth N --skip-violators --query ID]   # judgments, cached per pair
uv run recipes-eval validate rephrasing|sample|import|judge-labels|thresholds   # stage-1 validation of the judges
uv run recipes-eval supply                # supply D per feasible query, flags D < 10 (replacements only with --propose-replacements)
uv run recipes-eval empty-review export|import SHEET   # manual review of the empty queries
uv run recipes-eval freeze --reason TEXT | --check     # freeze the test set (then commit and tag eval-freeze-N)
uv run recipes-eval report                # data/eval/reports/set.md
uv run recipes-search "vegan curry" --variant v1_no_rerank [--json]   # block 5: run one variant on one query
uv run recipes-eval run --split dev [--variant NAME ...] [--query ID ...] [--resume RUN_ID]   # block 5: dev run (concurrent); --split test needs the variant freeze
uv run recipes-eval variants freeze --reason TEXT | --check   # freeze the variant configuration (then commit and tag variants-freeze-N)
uv run recipes-eval judge run --judge decider|llm --results RUN_ID   # block 5: judge what a run returned (frozen judges)
uv run recipes-eval report results --run RUN_ID [--with RUN_ID] [--allow-incomplete] [--supersedes RUN_ID]   # block 5: metrics report; summary in results/
uv run recipes-eval rerank-compare --run RUN_ID --variant v1 --device cpu|cuda   # rerank a run's stored candidates again, compare the top 10 (offline)
uv run recipes-mcp                        # block 7: the local stdio MCP server (Claude Code starts it; needs the database, Ettin weights, a CUDA GPU, AWS credentials)
claude mcp add --transport stdio --scope local recipes -- uv run --directory <absolute repo path> recipes-mcp   # register it in Claude Code
uv run recipes-eval mcp-latency --repeat 3 --out PATH   # wall times of server searches over the dev queries (Titan calls)
```

Before considering a change done: `ruff format`, `ruff check`, `pyright` and `pytest` all pass. Ruff replaces black and isort here. Local hooks run ruff on every edited `.py` file and pyright plus pytest at the end of a turn when Python changed.

Kaggle credentials, `AWS_PROFILE` and `RECIPES_RAG_*` overrides go in `.env` (see `.env.example`). Use `127.0.0.1`, not `localhost`, in database URLs: on Windows `localhost` tries IPv6 first and every connection waits for the timeout.

## Layout

- `src/recipes_rag/data/`: download, stratified sampling, stats; entry point `prepare.py`
- `src/recipes_rag/dictionary/`: the ingredient dictionary (`data/ingredients.toml`, the only place for diet rules), loader, matcher, tagging, directions measurement; entry points `tag.py`, `measure_directions.py`
- `src/recipes_rag/config.py`: pydantic-settings `Settings` / `get_settings()`; `db.py`: `connect`, `apply_schema`, `connect_pool` (registers pgvector)
- `src/recipes_rag/core/`: logic shared by variants and the MCP server: `contradictions.py` (`find_conflicts`), `embeddings/` (model registry with fixed prefixes, `build_text`, local and Titan encoders), `llm_calls.py` (cost and latency records), `topics.py` with `data/topics.toml` (the query topic list), `bedrock.py` (retrying Bedrock calls), `query_text.py` (hard constraints and ranking inputs), `parser.py`, `search.py` (vector and hybrid SQL, optional id exclusion), `answer.py`, `retrieval.py` (`retrieve`: the V1 steps up to the reranker, shared by `run_query` and the MCP server), `pipeline.py` (`run_query`, one code path for every variant), `rerank/` (the `Reranker` interface in `base.py`; `local.py`: the local cross-encoder backend and its offline pre-flight check `check_local_reranker`; no paid resource, DP-029) and `data/prompts/` (versioned `parser`, `answer` and `rerank_instruction` prompts)
- `src/recipes_rag/variants/`: the eight variants as switches (`registry.py`), their configuration fingerprint, dependency wiring and the `recipes-search` CLI
- `src/recipes_rag/mcp_server.py`: block 7, the local stdio MCP server for Claude Code: tools `search_recipes` (structured constraints, V1 retrieval up to the reranker, no parser or answer) and `get_recipe`; heavy parts load on the first call that needs them; entry point `recipes-mcp`
- `results/`: committed metrics-only summaries of test runs (no recipe text); written by `recipes-eval report results`
- `src/recipes_rag/index/`: loader, vector store, resumable embedding job, run records; entry points `load_index.py`, `embed.py`
- `sql/schema.sql`: idempotent schema; `docker-compose.yml`: the pinned database image (tests read it from there)
- `src/recipes_rag/eval/`: block 4, evaluation only (never imported by `dictionary/ core/ index/ data/`): ground truth, queries, pools, judges (`judges/`: Decider, Claude Code and Bedrock backends, cache, runner), stage-1 validation (`validation/`), supply, empty review, freeze and report; version-controlled inputs in `eval/data/` (`queries.json`, `annotation_guide.toml`, `thresholds.toml`, `freeze.toml`, `templates.toml`); entry point `recipes-eval` (`cli.py`); block 5 adds `runs/` (runner, variant freeze, pre-flight, `run`, `variants freeze` and `rerank-compare`; block 7 adds `mcp-latency`) and `metrics/` (states, precision, nDCG, parser agreement, bootstrap, costs, report)
- `tests/` mirrors `src/recipes_rag/`
- `data/` (gitignored): `raw/`, `sample/*.parquet`, `tags/`, `stats/` (incl. `embedding_runs.jsonl`, `embeddings.md`), `labels/` (hand-labelled direction roles, local only), `eval/` (review `sheets/` and `reports/` of block 4, local only)
- `docs/features/NNN-<slug>/`: harness feature artifacts, one per plan block from block 6 on (005, ...); `specs/001`–`004`: the earlier Spec Kit features, a frozen record (all local only, gitignored)
- `docs/constitution.md`, `docs/architecture.md` (the system map): local only
- `.claude/`: the agent harness: `harness/` (conventions, templates), `skills/`, `agents/`, `hooks/`, `settings.json` (local only, gitignored)

## Constitution

Non-negotiable design rules, data licensing and the development workflow live in the constitution; it takes precedence over the rest of this file. The file is local only (gitignored); in a fresh public clone the import below resolves to nothing, and the principles are summarised in the README section "Design principles and key decisions":

@docs/constitution.md

## Workflow (agent harness)

Each remaining block of `docs/plan.md` (local) is one feature in `docs/features/NNN-<slug>/` on branch `feat/NNN-<slug>`, one stage per fresh session: `/discover` → `/design` (or `/design-ai` for retrieval, ranking, prompts, models, judges, metrics) → `/spec` → `/plan` → `/build` → `/verify` (per work package, then `/verify FEATURE`). Small changes take the quick track: plan mode, tests first, one `code-reviewer` pass, no feature files. Rules, IDs and templates: `.claude/harness/conventions.md`. The harness replaces the global planner/PRD/TDD agent workflow in this repo (DP-028).

## Stack and conventions

- **Configuration:** pydantic-settings in `config.py`, validated at startup by `get_settings()` (blocks 1–2 entry points still use `python-dotenv`). No `os.environ` reads scattered across modules.
- **Data models:** pydantic at boundaries (LLM structured output, MCP tool inputs/outputs, the variant output contract `{recipe_ids, answer, status}`); `@dataclass(frozen=True)` for internal values.
- **Database:** psycopg 3 + `pgvector` + `psycopg_pool`, raw parameterized SQL, no ORM; the SQL is part of what the project demonstrates. Call `register_vector` on every pooled connection. Schema lives in `sql/schema.sql`. Vector columns read back as `pgvector.Vector`; call `.to_numpy()`. Queries are typed `sql.SQL | sql.Composed| sql.Composed` (psycopg 3.3 rejects plain `str`); run file contents as bytes.
- **External calls (Bedrock):** boto3 with explicit timeouts and `retries={"mode": "adaptive"}`; tenacity (exponential backoff + jitter) only for transient errors such as throttling and timeouts, never for validation errors. Use a bounded `ThreadPoolExecutor` for embedding throughput, not asyncio.
- **MCP server:** official `mcp` SDK 2.x (`MCPServer`, formerly FastMCP; pinned `>=2.3,<3`); tools are thin wrappers over `core/`; every expected failure is a `ToolError` that names the fix or the failed step (the SDK hides other exceptions' text); logs go to stderr, stdout carries only JSON-RPC.
- **Logging:** stdlib `logging`, `log = logging.getLogger(__name__)` per module, configured only in entry points, lazy `%s` formatting, no `print`. Pipeline logs carry `run_id`, `query_id`, `variant`. LLM cost and latency go to the `llm_calls` table, not to logs; exception: the MCP server only logs its step timings and writes no `llm_calls` rows (DP-030).
- **Errors:** custom hierarchy under a single `RecipesRagError` base; always `raise ... from exc` when wrapping; catch narrow exception types; handle errors at boundaries (CLI `main`, MCP tool) and let them propagate elsewhere. Every network call has a timeout. `status="refused"` is a valid domain result, not an exception.
- **Data:** pandas; keep pandas-typed code passing pyright (prefer `.map("\n".join)` / plain iteration over lambdas that pyright cannot type).
- **Tests:** pytest; dictionary edge cases (`eggplant` is not egg, `almond milk` is nuts but not dairy, see plan section 4) get unit tests from day one; hypothesis for dictionary invariants; integration tests run against real Postgres + pgvector via testcontainers and are marked `integration`; Bedrock is stubbed with botocore `Stubber`. Default `uv run pytest` stays fast and offline.
- Lazy-import heavy or network-dependent libraries (e.g. `kagglehub`) so tests run offline.
