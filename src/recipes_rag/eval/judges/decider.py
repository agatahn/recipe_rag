"""The constraint judge: Strands Decider 2B, local and pinned (research R1, FR-021).

All questions about one recipe go into one model call. Each answer stores the model's more likely
option (`yes` if P(true) >= 0.5) and P(true) itself; thresholds are applied later, never here (J2).
A recipe that does not fit the model's window is a permanent failure, never truncated (FR-025a).
`strands_decider` and `torch` are imported lazily, so the module loads without the `judge` extra.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from recipes_rag.errors import JudgeConfigError
from recipes_rag.eval.judges.base import (
    JudgeResult,
    Judgment,
    JudgmentFailure,
    Question,
    RecipeText,
    decider_version,
    render_recipe,
)

log = logging.getLogger(__name__)

DECIDER_REPO = "StrandsAgents/strands-decider-2B-hobson-v21"
DECIDER_REVISION = "2b52a6235c1b8306bbfa30b00b9d4b74b63a39f5"
BASE_REVISION = "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"
QUESTION_TEMPLATE_VERSION = 1
WINDOW_TOKENS = 4096
YES_AT = 0.5
JUDGE_NAME = "decider"


class DeciderEngine(Protocol):
    """What the judge needs from the model; `StrandsEngine` implements it, tests use a fake."""

    def count_tokens(self, text: str) -> int: ...

    def ask_noul(self, state: str, questions: Mapping[str, str]) -> Mapping[str, float]: ...


class DeciderJudge:
    """A `ConstraintJudge` over a Decider engine."""

    def __init__(self, engine: DeciderEngine, *, guide_version: int) -> None:
        self._engine = engine
        self._guide_version = guide_version

    @property
    def version(self) -> str:
        return decider_version(
            repo=DECIDER_REPO,
            revision=DECIDER_REVISION,
            base_revision=BASE_REVISION,
            question_template_version=QUESTION_TEMPLATE_VERSION,
            guide_version=self._guide_version,
        )

    def judge(self, recipe: RecipeText, questions: Sequence[Question], *, run_id: str) -> JudgeResult:
        state = render_recipe(recipe)
        longest_question = max((self._engine.count_tokens(q.text) for q in questions), default=0)
        if self._engine.count_tokens(state) + longest_question > WINDOW_TOKENS:
            log.warning("recipe %s does not fit the %s-token window", recipe.recipe_id, WINDOW_TOKENS)
            failures = [
                JudgmentFailure(
                    recipe_id=recipe.recipe_id,
                    question_id=q.question_id,
                    judge=JUDGE_NAME,
                    judge_version=self.version,
                    run_id=run_id,
                    reason="too_long",
                    permanent=True,
                )
                for q in questions
            ]
            return JudgeResult([], failures)
        probabilities = self._engine.ask_noul(state, {q.question_id: q.text for q in questions})
        judgments = [
            Judgment(
                recipe_id=recipe.recipe_id,
                question_id=q.question_id,
                judge=JUDGE_NAME,
                judge_version=self.version,
                run_id=run_id,
                answer="yes" if probabilities[q.question_id] >= YES_AT else "no",
                confidence=float(probabilities[q.question_id]),
            )
            for q in questions
        ]
        return JudgeResult(judgments, [])


class StrandsEngine:
    """The real engine: `strands_decider.infer.SystemOneEngine` behind the `DeciderEngine` protocol."""

    def __init__(self, engine: Any) -> None:  # untyped third-party engine
        self._engine = engine

    def count_tokens(self, text: str) -> int:
        return len(self._engine.tok(text, add_special_tokens=False)["input_ids"])

    def ask_noul(self, state: str, questions: Mapping[str, str]) -> dict[str, float]:
        from strands_decider.schema import NoulQuestion

        response = self._engine.ask(
            state, {qid: NoulQuestion(instructions=text) for qid, text in questions.items()}
        )
        return {qid: float(answer.noul) for qid, answer in response.answers.items()}


def resolve_device() -> str:
    """CUDA when available, else CPU (research R1)."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_decider(*, guide_version: int, device: str | None = None) -> DeciderJudge:
    """Download the pinned checkpoint, check that it names the pinned base revision and load it."""
    try:
        from strands_decider.infer import EngineConfig, SystemOneEngine
        from strands_decider.modeling import StrandsDeciderModel, checkpoint_dir
    except ImportError as exc:
        raise JudgeConfigError(
            "the constraint judge needs the 'judge' extra (uv sync --extra judge --extra local)"
        ) from exc
    path = checkpoint_dir(DECIDER_REPO, DECIDER_REVISION)
    model = StrandsDeciderModel.load(path)
    if model.config.base_revision != BASE_REVISION:
        raise JudgeConfigError(
            f"the Decider checkpoint names base revision {model.config.base_revision!r}, "
            f"expected the pinned {BASE_REVISION!r}"
        )
    chosen = device or resolve_device()
    engine = SystemOneEngine(model, EngineConfig(device=chosen, use_prefix_cache=True))
    log.info("Decider loaded on %s at %s (base %s)", chosen, DECIDER_REVISION[:7], BASE_REVISION[:7])
    return DeciderJudge(StrandsEngine(engine), guide_version=guide_version)
