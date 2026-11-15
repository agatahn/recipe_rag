-- Recipes RAG schema. Every statement is idempotent: applying the file again changes nothing.
-- This part is the system schema (spec 002); block 4 appends the eval schema and llm_calls.

CREATE EXTENSION IF NOT EXISTS vector;

-- array_to_string is STABLE, but a generated column needs an IMMUTABLE function (DP-005)
CREATE OR REPLACE FUNCTION immutable_array_to_string(text[], text) RETURNS text
    LANGUAGE sql IMMUTABLE PARALLEL SAFE
    RETURN array_to_string($1, $2);

-- what V0 and V1 see; no column holds the RecipeNLG NER field (constitution I)
CREATE TABLE IF NOT EXISTS recipes (
    id               bigint PRIMARY KEY,
    title            text NOT NULL,
    ingredients      text[] NOT NULL,           -- raw lines
    directions       text[] NOT NULL,
    domain           text,
    text             text NOT NULL,             -- title + ingredients + directions (embedding input)
    text_md5         text GENERATED ALWAYS AS (md5(text)) STORED,  -- guards vector writes
    fts              tsvector GENERATED ALWAYS AS (                -- whole recipe, weighted (DP-005)
                         setweight(to_tsvector('english', title), 'A') ||
                         setweight(to_tsvector('english', immutable_array_to_string(ingredients, ' ')), 'B') ||
                         setweight(to_tsvector('english', immutable_array_to_string(directions, ' ')), 'D')
                     ) STORED,
    ingredient_terms text[] NOT NULL,           -- dictionary terms with ancestor groups (required)
    all_terms        text[] NOT NULL,           -- + base entries of derived products (excluded)
    diets            text[] NOT NULL,           -- {vegan, gluten_free, ...}; empty = nothing checked
    emb_titan        vector(1024),
    emb_titan_tokens int,                       -- input tokens reported by Titan (cost)
    emb_bge          vector(384),
    emb_qwen         vector(1024),
    CONSTRAINT titan_tokens_with_vector CHECK ((emb_titan IS NULL) = (emb_titan_tokens IS NULL))
);

CREATE INDEX IF NOT EXISTS recipes_fts_idx              ON recipes USING gin (fts);
CREATE INDEX IF NOT EXISTS recipes_ingredient_terms_idx ON recipes USING gin (ingredient_terms);
CREATE INDEX IF NOT EXISTS recipes_all_terms_idx        ON recipes USING gin (all_terms);
CREATE INDEX IF NOT EXISTS recipes_diets_idx            ON recipes USING gin (diets);

-- block 4: llm_calls (system) and the eval schema (never read by system code)
-- model calls: written by variants (block 5) and by the LLM judge, through core/llm_calls.py
CREATE TABLE IF NOT EXISTS llm_calls (
    id                  bigserial PRIMARY KEY,
    run_id              text NOT NULL,
    query_id            text NOT NULL,
    variant             text NOT NULL,          -- v0_titan, ..., v1_oracle, judge:llm
    step                text NOT NULL,          -- embed, parse, rerank, answer, judge_topic, judge_constraint
    model               text NOT NULL,
    backend             text NOT NULL,          -- bedrock | claude_code | local
    tokens_in           int,
    tokens_out          int,
    latency_ms          int,
    cost_usd            numeric(10, 6) NOT NULL DEFAULT 0,
    cost_equivalent_usd numeric(10, 6),         -- list-price equivalent on the subscription
    status              text NOT NULL DEFAULT 'ok' CHECK (status IN ('ok', 'error')),
    created_at          timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS llm_calls_run_idx ON llm_calls (run_id, variant);

-- evaluation schema: never read by system code (constitution I)
CREATE SCHEMA IF NOT EXISTS eval;

CREATE TABLE IF NOT EXISTS eval.ground_truth (
    recipe_id        bigint PRIMARY KEY,
    ner              text[] NOT NULL,           -- RecipeNLG NER column
    ingredient_terms text[] NOT NULL,           -- dictionary over NER names, required semantics
    all_terms        text[] NOT NULL,           -- + derived-product bases, excluded semantics
    diets            text[] NOT NULL,
    diets_unknown    text[] NOT NULL,           -- undecidable from NER (alternatives, lost modifiers)
    terms_unknown    text[] NOT NULL,           -- contested terms (research R4)
    unaligned_names  int NOT NULL DEFAULT 0,
    CHECK (NOT (diets && diets_unknown))
);
CREATE INDEX IF NOT EXISTS gt_diets_idx ON eval.ground_truth USING gin (diets);
CREATE INDEX IF NOT EXISTS gt_terms_idx ON eval.ground_truth USING gin (ingredient_terms);
CREATE INDEX IF NOT EXISTS gt_all_terms_idx ON eval.ground_truth USING gin (all_terms);

CREATE TABLE IF NOT EXISTS eval.queries (
    query_id        text PRIMARY KEY,
    text            text NOT NULL,
    kind            text NOT NULL CHECK (kind IN ('feasible', 'empty', 'contradiction')),
    split           text NOT NULL CHECK (split IN ('dev', 'test')),
    topic_kind      text CHECK (topic_kind IN ('concrete', 'abstract')),
    constraints     jsonb NOT NULL,             -- ideal parser output (v1_oracle)
    candidate_count int,                        -- null for contradiction (refused before search)
    template_id     text NOT NULL,
    status          text NOT NULL CHECK (status IN ('active', 'replaced', 'frozen')),
    supply_d        int,
    replaces        text REFERENCES eval.queries (query_id),
    CHECK ((kind = 'feasible') = (topic_kind IS NOT NULL)),
    CHECK ((kind = 'contradiction') = (candidate_count IS NULL))
);

CREATE TABLE IF NOT EXISTS eval.reference (
    query_id  text NOT NULL REFERENCES eval.queries (query_id),
    source    text NOT NULL CHECK (source IN ('pool_unfiltered', 'reference', 'rejected', 'empty_check')),
    rank      int NOT NULL,                     -- unique position: best channel rank first, ties by recipe id
    recipe_id bigint NOT NULL,
    channels  text[] NOT NULL DEFAULT '{}',
    best_rank int,                              -- best rank over the channels; NULL = not from a search (--depth keeps it)
    PRIMARY KEY (query_id, source, rank),
    UNIQUE (query_id, source, recipe_id)
);
ALTER TABLE eval.reference ADD COLUMN IF NOT EXISTS best_rank int;

CREATE TABLE IF NOT EXISTS eval.judgments (
    recipe_id     bigint NOT NULL,
    question_id   text NOT NULL,                -- diet:x | contains:x | contains_derived:x | topic:<query_id>
    judge         text NOT NULL CHECK (judge IN ('decider', 'llm')),
    judge_version text NOT NULL,
    run_id        text NOT NULL,                -- judging run; a context leak discards the whole run
    answer        text NOT NULL,                -- yes | no | cannot_tell | 0..3; raw, no thresholds
    confidence    real,                         -- Decider P(yes)
    created_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (recipe_id, question_id, judge, judge_version)
);
CREATE INDEX IF NOT EXISTS judgments_run_idx ON eval.judgments (run_id);

CREATE TABLE IF NOT EXISTS eval.judgment_failures (
    id            bigserial PRIMARY KEY,
    recipe_id     bigint NOT NULL,
    question_id   text NOT NULL,
    judge         text NOT NULL,
    judge_version text NOT NULL,
    run_id        text NOT NULL,
    reason        text NOT NULL CHECK (reason IN ('timeout', 'throttled', 'invalid_reply', 'context_leak', 'too_long')),
    permanent     boolean NOT NULL DEFAULT false,  -- too_long, or the third invalid_reply (FR-025a)
    raw           text,
    created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval.labels (
    recipe_id             bigint NOT NULL,
    question_id           text NOT NULL,
    answer                text NOT NULL,         -- yes | no | cannot_tell | 0..3
    labeller              text NOT NULL,
    guide_version         int NOT NULL,
    stage                 text NOT NULL CHECK (stage IN ('stage1', 'stage2')),
    query_id              text NOT NULL REFERENCES eval.queries (query_id),
    stratum               text NOT NULL,
    selection_probability real NOT NULL CHECK (selection_probability > 0 AND selection_probability <= 1),
    sheet                 text NOT NULL,
    created_at            timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (recipe_id, question_id, labeller, stage)
);

CREATE TABLE IF NOT EXISTS eval.empty_review (
    query_id   text NOT NULL REFERENCES eval.queries (query_id),
    recipe_id  bigint NOT NULL,
    match      boolean NOT NULL,                  -- the author's answer: the recipe satisfies every hard constraint
    sheet      text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (query_id, recipe_id)
);

CREATE TABLE IF NOT EXISTS eval.results (
    run_id     text NOT NULL,
    query_id   text NOT NULL REFERENCES eval.queries (query_id),
    variant    text NOT NULL,
    status     text NOT NULL CHECK (status IN ('ok', 'refused')),
    recipe_ids bigint[] NOT NULL CHECK (cardinality(recipe_ids) <= 10),
    answer     text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, query_id, variant)
);

-- block 5: reranker endpoint sessions (system; written by core/rerank/endpoint.py, DP-023, DP-026)
CREATE TABLE IF NOT EXISTS reranker_sessions (
    session_id        text PRIMARY KEY,
    endpoint_name     text NOT NULL,
    instance_type     text NOT NULL,
    model_package_arn text NOT NULL,
    state             text NOT NULL CHECK (state IN ('creating', 'in_service', 'failed', 'deleted')),
    closed_by         text CHECK (closed_by IN ('session', 'cleanup', 'time_limit', 'idle_limit')),
    owner             text NOT NULL,                       -- host:pid of the owner process
    created_at        timestamptz NOT NULL DEFAULT now(),
    in_service_at     timestamptz,
    heartbeat_at      timestamptz NOT NULL DEFAULT now(), -- the owner writes it at least every 60 s
    last_call_at      timestamptz,                         -- last rerank call (idle limit)
    deleted_at        timestamptz,
    uptime_s          int,
    cost_usd          numeric(10, 4),
    rerank_calls      int NOT NULL DEFAULT 0,
    run_ids           text[] NOT NULL DEFAULT '{}',
    CHECK ((state = 'deleted') = (deleted_at IS NOT NULL))
);

-- block 5: per-result traces (evaluation; written by the eval runner from the system's trace)
CREATE TABLE IF NOT EXISTS eval.result_traces (
    run_id     text NOT NULL,
    query_id   text NOT NULL REFERENCES eval.queries (query_id),
    variant    text NOT NULL,
    trace      jsonb NOT NULL,   -- parse, mapping, ranking inputs, conflicts, refusal, candidates, rerank
    timings_ms jsonb NOT NULL,   -- {total, embed, parse, search, rerank, answer}
    error      text,             -- set when the query failed after retries (no eval.results row)
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, query_id, variant)
);
CREATE INDEX IF NOT EXISTS result_traces_run_idx ON eval.result_traces (run_id, variant);
