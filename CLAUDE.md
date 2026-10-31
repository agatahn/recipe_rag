# CLAUDE.md

RAG over recipes with hard constraints (diets, excluded/required ingredients). The goal is a public repo comparing two pipeline variants (V0 vector baseline, V1 hybrid with SQL filters + rerank, plus V1 control variants) on the same corpus and query set. A V2 agent is deferred (decision DP-008 in [docs/decisions.md](docs/decisions.md)). Full plan and design decisions: [docs/plan.md](docs/plan.md).

## Language

- **Everything code-related is in English**: identifiers (variables, functions, classes, modules), docstrings, comments, log messages, exception messages, CLI help text, test names, SQL comments, config files, generated reports, commit messages.
- Conversation with the user and project documents in `docs/` are in Polish.

## Commits

Conventional commits in English: `<type>: <description>` with types feat, fix, refactor, docs, test, chore, perf, ci; optional body as a bullet list of what changed.

## Commands

```
uv sync                                   # install deps (Python 3.12)
uv run pytest                             # run tests
uv run ruff format && uv run ruff check --fix   # format + lint
uv run pyright                            # type check (standard mode)
uv run prepare-data                       # block 1: download RecipeNLG, 50k sample, stats
uv run prepare-data --csv path/full_dataset.csv
```

Before considering a change done: `ruff format`, `ruff check`, `pyright` and `pytest` all pass. Ruff replaces black and isort here.

Kaggle credentials go in `.env` (see `.env.example`).

## Layout

- `src/recipes_rag/data/`: download, stratified sampling, stats; entry point `prepare.py`
- `tests/` mirrors `src/recipes_rag/`
- `data/` (gitignored): `raw/`, `sample/*.parquet`, `stats/`

Planned packages (see plan, section 9): `dictionary/`, `core/`, `variants/`, `eval/`, `mcp_server.py`.

## Design rules that must not be broken

- The system sees only recipe text (title, ingredient lines, directions). The RecipeNLG `NER` column is **evaluation-only** and must never be used by system code (it lives in the `eval` schema).
- System tags (`ingredient_terms`, `diets`) come from our own dictionary applied to raw ingredient lines.
- Diet tags mean "no violating ingredient detected", not "guaranteed".
- Shared logic lives in `core/`; the MCP server and variants are thin wrappers so variants are compared fairly.
- Contradiction detection (e.g. vegan + required egg) is pure code over the dictionary in `core/`, runs after the parser and before search, and returns `status="refused"` without an LLM call.
- Constraint filtering happens in SQL `WHERE`, before ranking, never in Python after ranking.
- Evaluation queries are in English (the corpus is English).

## Data and licensing

RecipeNLG is research-licensed: commit only code, metrics and single examples, never data files.

## Stack and conventions

Add a dependency together with the plan block that needs it, not ahead of time.

- **Configuration:** pydantic-settings in one config module, validated at startup (introduce it with the Bedrock work in block 3; until then `python-dotenv` in entry points). No `os.environ` reads scattered across modules.
- **Data models:** pydantic at boundaries (LLM structured output, MCP tool inputs/outputs, the variant output contract `{recipe_ids, answer, status}`); `@dataclass(frozen=True)` for internal values.
- **Database:** psycopg 3 + `pgvector` + `psycopg_pool`, raw parameterized SQL, no ORM; the SQL is part of what the project demonstrates. Call `register_vector` on every pooled connection. Schema lives in `sql/schema.sql`.
- **External calls (Bedrock):** boto3 with explicit timeouts and `retries={"mode": "adaptive"}`; tenacity (exponential backoff + jitter) only for transient errors such as throttling and timeouts, never for validation errors. Use a bounded `ThreadPoolExecutor` for embedding throughput, not asyncio.
- **MCP server:** official `mcp` SDK (FastMCP); tools are thin wrappers over `core/`.
- **Logging:** stdlib `logging`, `log = logging.getLogger(__name__)` per module, configured only in entry points, lazy `%s` formatting, no `print`. Pipeline logs carry `run_id`, `query_id`, `variant`. LLM cost and latency go to the `llm_calls` table, not to logs.
- **Errors:** custom hierarchy under a single `RecipesRagError` base; always `raise ... from exc` when wrapping; catch narrow exception types; handle errors at boundaries (CLI `main`, MCP tool) and let them propagate elsewhere. Every network call has a timeout. `status="refused"` is a valid domain result, not an exception.
- **Data:** pandas; keep pandas-typed code passing pyright (prefer `.map("\n".join)` / plain iteration over lambdas that pyright cannot type).
- **Tests:** pytest; dictionary edge cases (`eggplant` is not egg, `almond milk` is nuts but not dairy, see plan section 4) get unit tests from day one; hypothesis for dictionary invariants; integration tests run against real Postgres + pgvector via testcontainers and are marked `integration`; Bedrock is stubbed with botocore `Stubber`. Default `uv run pytest` stays fast and offline.
- Lazy-import heavy or network-dependent libraries (e.g. `kagglehub`) so tests run offline.
