"""The documented edge cases (plan section 4 and the spec Edge Cases) against the packaged dictionary."""

from __future__ import annotations

import pytest

from recipes_rag.dictionary import Dictionary, Diet, match_line

NO_VIOLATION: frozenset[Diet] = frozenset()
DAIRY = frozenset({Diet.DAIRY_FREE, Diet.VEGAN})
MEAT = frozenset({Diet.VEGETARIAN, Diet.VEGAN})
NUTS = frozenset({Diet.NUT_FREE})
GLUTEN = frozenset({Diet.GLUTEN_FREE})

# (line, matched entries in order, diets the line violates)
CASES: list[tuple[str, list[str], frozenset[Diet]]] = [
    # Word-boundary traps
    ("2 eggplants, diced", ["eggplant"], NO_VIOLATION),
    ("1 cup butternut squash", ["butternut squash"], NO_VIOLATION),
    ("Shape into walnut-sized balls", ["walnut sized"], NO_VIOLATION),
    ("1 tsp cream of tartar", ["cream of tartar"], NO_VIOLATION),
    # Longest match wins
    ("2 tbsp peanut butter", ["peanut butter"], NUTS),
    ("1 cup almond milk", ["almond milk"], NUTS),
    ("1 cup coconut milk", ["coconut"], NO_VIOLATION),
    ("1/2 cup coconut oil", ["coconut"], NO_VIOLATION),
    ("1 (8 oz.) pkg. cream cheese", ["cream cheese"], DAIRY),
    # Free-from qualifiers
    ("2 cups gluten-free flour", ["flour"], NO_VIOLATION),
    ("1 cup dairy-free cheddar cheese", ["cheddar"], frozenset({Diet.VEGAN})),
    ("1/4 cup vegan butter", ["butter"], NO_VIOLATION),
    ("1 cup gluten-free bread crumbs", ["bread crumbs"], NO_VIOLATION),
    # Default assumptions
    ("2 cups flour", ["flour"], GLUTEN),
    ("2 tbsp soy sauce", ["soy sauce"], GLUTEN),
    # Plurals, case, hyphenation, punctuation
    ("3 Eggs", ["egg"], frozenset({Diet.VEGAN})),
    ("2 onions,", ["onion"], NO_VIOLATION),
    # Ambiguous ingredients are assumed to violate; a named safe variant keeps the tag
    ("4 cups broth", ["broth"], MEAT),
    ("4 cups vegetable broth", ["vegetable broth"], NO_VIOLATION),
    ("1 cup chocolate chips", ["chocolate"], DAIRY),
    ("1 cup bread crumbs", ["bread crumbs"], GLUTEN),
    ("1 tbsp worcestershire sauce", ["worcestershire sauce"], MEAT),
    ("1/4 cup pesto", ["pesto"], frozenset({Diet.DAIRY_FREE, Diet.VEGAN, Diet.NUT_FREE})),
    ("1/2 cup margarine", ["margarine"], DAIRY),
    # Derived products violate what their base violates
    ("1 tsp onion powder", ["onion powder"], NO_VIOLATION),
    ("4 cups chicken broth", ["chicken broth"], MEAT),
    ("1 cup mayonnaise", ["mayonnaise"], frozenset({Diet.VEGAN})),
    # Found by reviewing frequent corpus lines: hidden gluten and dairy, and look-alike seasonings
    ("1 envelope dry onion soup mix", ["onion soup mix"], GLUTEN),
    ("1 can condensed tomato soup", ["tomato soup"], GLUTEN),
    ("1 can cream of mushroom soup", ["cream of mushroom soup"], DAIRY | GLUTEN),
    ("1 can mushroom soup", ["mushroom soup"], DAIRY | GLUTEN),
    ("1 box yellow cake mix", ["cake mix"], GLUTEN),
    ("1 graham cracker crust", ["pie crust"], GLUTEN),
    ("2 tsp seafood seasoning", ["seafood seasoning"], NO_VIOLATION),
    ("1 tbsp steak seasoning", ["steak seasoning"], NO_VIOLATION),
    # Found by reading the directions measurement: verbs, equipment and size comparisons
    ("Roll into balls", [], NO_VIOLATION),
    ("Place on a cookie sheet", ["cookie sheet"], NO_VIOLATION),
    ("Pour into a muffin pan", ["muffin pan"], NO_VIOLATION),
    ("Slice with a bread knife", ["bread knife"], NO_VIOLATION),
    ("2 dinner rolls", ["bread"], GLUTEN),
    ("add a lump of butter, size of walnut", ["butter", "walnut sized"], DAIRY),
    # Found by reviewing a recipe tagged vegan despite a chicken line: bare poultry cuts and "fryer"
    ("1 fryer, cut up", ["chicken"], MEAT),
    ("4 chicken breasts", ["chicken"], MEAT),
    ("2 lbs. thighs", ["meat cut"], MEAT),
    ("6 drumsticks", ["meat cut"], MEAT),
    (
        "1 fryer or equivalent legs, thighs and breasts, boiled and deboned.",
        ["chicken", "meat cut", "meat cut", "meat cut"],
        MEAT,
    ),
    # A slash in a broken fraction is not an alternative ("l/2kg" is "1/2 kg" with a typo)
    ("2 Tbsp. lemon juice l/2kg leg of lamb", ["lemon", "meat cut", "lamb"], MEAT),
    # Alternatives: violated only if every alternative violates
    ("1 cup milk or almond milk", ["milk", "almond milk"], NO_VIOLATION),
    ("1/2 cup butter or margarine", ["butter", "margarine"], DAIRY),
    ("2 cups chicken or vegetable stock", ["chicken", "vegetable broth"], NO_VIOLATION),
]


@pytest.mark.parametrize(("line", "entries", "violations"), CASES, ids=[c[0] for c in CASES])
def test_edge_case(
    line: str, entries: list[str], violations: frozenset[Diet], packaged_dictionary: Dictionary
) -> None:
    result = match_line(line, packaged_dictionary)
    assert [m.entry for m in result.matches] == entries
    assert result.violations == violations


@pytest.mark.parametrize("line", ["Frosting:", "For the sauce", "FOR THE CRUST:"])
def test_headers_carry_no_terms(line: str, packaged_dictionary: Dictionary) -> None:
    result = match_line(line, packaged_dictionary)
    assert result.is_header
    assert result.matches == ()


def test_group_membership_follows_the_hierarchy(packaged_dictionary: Dictionary) -> None:
    entries = packaged_dictionary.entries
    assert entries["walnut"].ancestors == {"tree nuts", "nuts"}
    assert entries["cheddar"].ancestors == {"cheese", "dairy"}
    assert "dairy" not in entries["almond milk"].ancestors
    assert "nuts" not in entries["coconut"].ancestors
    assert "egg" not in entries["eggplant"].ancestors


def test_packaged_dictionary_keeps_vegan_at_least_as_strict(packaged_dictionary: Dictionary) -> None:
    for entry in packaged_dictionary.entries.values():
        if Diet.VEGETARIAN in entry.effective_violations or Diet.DAIRY_FREE in entry.effective_violations:
            assert Diet.VEGAN in entry.effective_violations, entry.name
