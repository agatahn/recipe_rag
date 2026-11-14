"""Fixture recipes for the search SQL tests: unit vectors at known angles and system tags.

Vectors live in a 2-D plane embedded in the model's dimension, so the cosine order is set by the
angle alone: angle 0 is the query direction, larger angles rank lower.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import psycopg

from recipes_rag.core.embeddings.models import BGE, QWEN, TITAN, EmbeddingModel


def plane_vector(model: EmbeddingModel, angle_deg: float) -> np.ndarray:
    vector = np.zeros(model.dimension, dtype=np.float32)
    vector[0] = math.cos(math.radians(angle_deg))
    vector[1] = math.sin(math.radians(angle_deg))
    return vector


def query_vector(model: EmbeddingModel) -> np.ndarray:
    return plane_vector(model, 0.0)


@dataclass(frozen=True)
class FixtureRecipe:
    id: int
    title: str
    angle: float  # same angle for all three models
    ingredients: Sequence[str] = ("water",)
    directions: Sequence[str] = ("Mix.",)
    ingredient_terms: Sequence[str] = ()
    all_terms: Sequence[str] = ()
    diets: Sequence[str] = ()
    extra: dict[str, object] = field(default_factory=dict)


def insert_recipes(conn: psycopg.Connection, recipes: Sequence[FixtureRecipe]) -> None:
    for r in recipes:
        text = "\n".join([r.title, "", *r.ingredients, "", *r.directions])
        conn.execute(
            "INSERT INTO recipes (id, title, ingredients, directions, text, ingredient_terms, all_terms,"
            " diets, emb_titan, emb_titan_tokens, emb_bge, emb_qwen)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                r.id,
                r.title,
                list(r.ingredients),
                list(r.directions),
                text,
                list(r.ingredient_terms),
                list(r.all_terms),
                list(r.diets),
                plane_vector(TITAN, r.angle),
                10,
                plane_vector(BGE, r.angle),
                plane_vector(QWEN, r.angle),
            ),
        )
    conn.commit()
