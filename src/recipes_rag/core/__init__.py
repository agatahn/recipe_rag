"""Shared pipeline logic used by the variants and the MCP server."""

from recipes_rag.core.contradictions import Conflict, Constraints, find_conflicts

__all__ = ["Conflict", "Constraints", "find_conflicts"]
