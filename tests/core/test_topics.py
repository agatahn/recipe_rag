from __future__ import annotations

import ast
from pathlib import Path

import pytest

from recipes_rag.core import topics
from recipes_rag.core.topics import load_topics
from recipes_rag.errors import TopicListError


def _block(name: str, kind: str) -> str:
    return "\n".join(
        [
            "[[topic]]",
            f'name = "{name}"',
            f'kind = "{kind}"',
            f'description = "A {name} dish"',
            f'search_phrase = "{name}"',
            f'keywords = ["{name.split()[0]}"]',
        ]
    )


def _toml(concrete: int = 18, abstract: int = 18) -> str:
    blocks = [_block("dish " + chr(97 + i), "concrete") for i in range(concrete)]
    blocks += [_block("style " + chr(97 + i), "abstract") for i in range(abstract)]
    return "\n\n".join(blocks) + "\n"


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "topics.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_list_loads(tmp_path: Path) -> None:
    loaded = load_topics(_write(tmp_path, _toml()))
    assert len(loaded) == 36
    assert loaded[0].name == "dish a"
    assert loaded[0].kind == "concrete"
    assert loaded[0].keywords == ("dish",)


@pytest.mark.parametrize(("concrete", "abstract"), [(17, 18), (18, 23), (23, 18), (18, 17)])
def test_counts_per_kind_must_be_18_to_22(tmp_path: Path, concrete: int, abstract: int) -> None:
    with pytest.raises(TopicListError, match=r"18.*22"):
        load_topics(_write(tmp_path, _toml(concrete, abstract)))


def test_duplicate_name_is_named(tmp_path: Path) -> None:
    text = _toml().replace('name = "dish b"', 'name = "dish a"', 1)
    with pytest.raises(TopicListError, match="dish a"):
        load_topics(_write(tmp_path, text))


def test_name_must_be_lowercase(tmp_path: Path) -> None:
    text = _toml().replace('name = "dish c"', 'name = "Dish C"', 1)
    with pytest.raises(TopicListError, match="Dish C"):
        load_topics(_write(tmp_path, text))


def test_unknown_kind_is_rejected(tmp_path: Path) -> None:
    text = _toml().replace('kind = "concrete"', 'kind = "vague"', 1)
    with pytest.raises(TopicListError, match="kind"):
        load_topics(_write(tmp_path, text))


def test_empty_keywords_are_rejected(tmp_path: Path) -> None:
    text = _toml().replace('keywords = ["dish"]', "keywords = []", 1)
    with pytest.raises(TopicListError, match="keywords"):
        load_topics(_write(tmp_path, text))


def test_missing_field_names_the_topic(tmp_path: Path) -> None:
    text = _toml().replace('description = "A dish a dish"\n', "", 1)
    with pytest.raises(TopicListError, match="dish a"):
        load_topics(_write(tmp_path, text))


def test_missing_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(TopicListError, match=r"topics\.toml"):
        load_topics(tmp_path / "topics.toml")


def test_default_path_is_the_core_data_file() -> None:
    assert topics.DEFAULT_TOPICS_PATH.name == "topics.toml"
    assert topics.DEFAULT_TOPICS_PATH.parent.name == "data"
    assert topics.DEFAULT_TOPICS_PATH.parent.parent.name == "core"


def test_core_topics_does_not_import_the_evaluation_package() -> None:
    tree = ast.parse(Path(topics.__file__).read_text(encoding="utf-8"))
    imported = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imported += [
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    ]
    assert not [name for name in imported if name.startswith("recipes_rag.eval")]


def test_adopted_topic_list_is_valid() -> None:
    loaded = load_topics()
    assert sum(t.kind == "concrete" for t in loaded) == 20
    assert sum(t.kind == "abstract" for t in loaded) == 20
