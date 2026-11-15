"""Values shared by the metric modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TOP_K = 10  # every precision and nDCG metric looks at the first ten returned recipes


@dataclass(frozen=True)
class ResultRow:
    """One stored result: what a variant returned for a query, in rank order."""

    variant: str
    query_id: str
    status: Literal["ok", "refused"]
    recipe_ids: tuple[int, ...]

    @property
    def refused(self) -> bool:
        return self.status == "refused"
