from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from recipes_rag.errors import EvalInputError
from recipes_rag.eval.sheets import SheetItem, export_sheet, import_sheet

CREATED = "2026-11-08T10:00:00+00:00"


def _items(n: int = 6) -> list[SheetItem]:
    return [
        SheetItem(
            item_id=f"item-{i:02d}",
            readonly={"text": f"vegan risotto {i}", "kind": "feasible"},
            editable={"approved": ""},
        )
        for i in range(n)
    ]


def _label_items() -> list[SheetItem]:
    return [
        SheetItem(
            item_id="recipe-1",
            readonly={"title": "Pasta", "ingredients": ["1 cup flour", "2 eggs"]},
            editable={"answers": {"diet:vegan": "", "diet:gluten_free": ""}},
        )
    ]


def _rewrite(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def test_export_writes_header_and_items(tmp_path: Path) -> None:
    path = tmp_path / "queries_dev_1.toml"
    export_sheet(path, "queries", 7, _items(), created_at=CREATED)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data["sheet"] == "queries_dev_1"
    assert data["kind"] == "queries"
    assert data["seed"] == 7
    assert data["created_at"] == CREATED
    assert len(data["item"]) == 6
    assert data["item"][0]["checksum"]


def test_export_order_is_shuffled_by_seed(tmp_path: Path) -> None:
    def order(seed: int, name: str) -> list[str]:
        path = tmp_path / name
        export_sheet(path, "queries", seed, _items(12), created_at=CREATED)
        return [item["id"] for item in tomllib.loads(path.read_text(encoding="utf-8"))["item"]]

    assert order(1, "a.toml") == order(1, "b.toml")
    assert order(1, "c.toml") != order(2, "d.toml")
    assert order(1, "e.toml") != sorted(order(1, "f.toml"))


def test_import_returns_author_fields(tmp_path: Path) -> None:
    path = tmp_path / "s.toml"
    export_sheet(path, "queries", 1, _items(2), created_at=CREATED)
    _rewrite(path, 'approved = ""', "approved = true")
    result = import_sheet(
        path, "queries", known_ids={"item-00", "item-01"}, allowed={"approved": {True, False}}
    )
    by_id = {item.item_id: item for item in result}
    assert {i.editable["approved"] for i in result} == {True, ""}
    assert by_id["item-00"].readonly["text"] == "vegan risotto 0"


def test_import_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "s.toml"
    export_sheet(path, "queries", 1, _items(3), created_at=CREATED)
    kwargs = {"known_ids": {"item-00", "item-01", "item-02"}, "allowed": {"approved": {True, False}}}
    assert import_sheet(path, "queries", **kwargs) == import_sheet(path, "queries", **kwargs)


def test_import_rejects_edited_readonly_field(tmp_path: Path) -> None:
    path = tmp_path / "s.toml"
    export_sheet(path, "queries", 1, _items(2), created_at=CREATED)
    _rewrite(path, 'text = "vegan risotto 0"', 'text = "vegan risotto edited"')
    with pytest.raises(EvalInputError, match=r"item-00.*text|text.*item-00"):
        import_sheet(path, "queries", known_ids={"item-00", "item-01"}, allowed={"approved": {True, False}})


def test_import_rejects_unknown_item(tmp_path: Path) -> None:
    path = tmp_path / "s.toml"
    export_sheet(path, "queries", 1, _items(2), created_at=CREATED)
    with pytest.raises(EvalInputError, match="item-01"):
        import_sheet(path, "queries", known_ids={"item-00"}, allowed={"approved": {True, False}})


def test_import_rejects_value_outside_allowed_set(tmp_path: Path) -> None:
    path = tmp_path / "s.toml"
    export_sheet(path, "queries", 1, _items(1), created_at=CREATED)
    _rewrite(path, 'approved = ""', 'approved = "maybe"')
    with pytest.raises(EvalInputError, match=r"item-00.*approved|approved.*item-00"):
        import_sheet(path, "queries", known_ids={"item-00"}, allowed={"approved": {True, False}})


def test_import_rejects_wrong_kind(tmp_path: Path) -> None:
    path = tmp_path / "s.toml"
    export_sheet(path, "queries", 1, _items(1), created_at=CREATED)
    with pytest.raises(EvalInputError, match="kind"):
        import_sheet(path, "labels", known_ids={"item-00"}, allowed={})


def test_import_checks_answers_and_question_ids(tmp_path: Path) -> None:
    path = tmp_path / "labels.toml"
    export_sheet(path, "labels", 1, _label_items(), created_at=CREATED)
    _rewrite(path, '"diet:vegan" = ""', '"diet:vegan" = "yes"')
    known = {"answers": {"diet:vegan", "diet:gluten_free"}}
    allowed = {"answers": {"yes", "no", "cannot_tell"}}
    result = import_sheet(path, "labels", known_ids={"recipe-1"}, allowed=allowed, known_keys=known)
    assert result[0].editable["answers"] == {"diet:vegan": "yes", "diet:gluten_free": ""}

    _rewrite(path, '"diet:vegan" = "yes"', '"diet:vegan" = "perhaps"')
    with pytest.raises(EvalInputError, match=r"recipe-1.*diet:vegan"):
        import_sheet(path, "labels", known_ids={"recipe-1"}, allowed=allowed, known_keys=known)

    _rewrite(path, '"diet:vegan" = "perhaps"', '"diet:keto" = "yes"')
    with pytest.raises(EvalInputError, match="diet:keto"):
        import_sheet(path, "labels", known_ids={"recipe-1"}, allowed=allowed, known_keys=known)
