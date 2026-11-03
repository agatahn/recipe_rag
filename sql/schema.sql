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
