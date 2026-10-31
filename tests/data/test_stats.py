import pandas as pd

from recipes_rag.data.report import render_markdown
from recipes_rag.data.stats import compute_stats, doc_frequency, edge_term_counts, title_ngrams


def make_sample() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "title": ["Easy Chicken Curry", "Chicken Curry", "Eggplant Soup"],
            "ingredients": [
                ["1 lb chicken", "2 Tbsp. flour"],
                ["1 lb chicken", "1 tsp curry powder"],
                ["1 eggplant", "1/2 c. butternut squash"],
            ],
            "directions": [["Cook.", "Serve with soy sauce."], ["Cook."], ["Simmer."]],
            "link": ["a", "b", "c"],
            "source": ["Gathered", "Gathered", "Recipes1M"],
            "domain": ["cookbooks.com", "cookbooks.com", "food.com"],
            "NER": [["chicken", "flour"], ["chicken", "curry powder"], ["eggplant", "butternut squash"]],
        }
    )


def test_title_ngrams_drops_stopwords():
    words, bigrams = title_ngrams("Easy Chicken and Curry")
    assert words == ["chicken", "curry"]
    assert bigrams == ["chicken curry"]


def test_doc_frequency_counts_documents_not_occurrences():
    assert doc_frequency([["a", "a", "b"], ["a"]]) == [("a", 2), ("b", 1)]


def test_edge_terms_use_word_boundaries_and_flag_directions_only():
    rows = {r["term"]: r for r in edge_term_counts(make_sample(), ["egg", "soy sauce", "butter"])}
    assert rows["egg"]["in_ingredients"] == 0  # eggplant to nie jajko
    assert rows["butter"]["in_ingredients"] == 0  # butternut to nie masło
    assert rows["soy sauce"]["directions_only"] == 1


def test_compute_stats_and_report():
    sample = make_sample()
    stats = compute_stats(sample, {"cookbooks.com": 20, "food.com": 10}, full_size=30, seed=42)

    assert stats["overview"] == {
        "full_size": 30,
        "sample_size": 3,
        "seed": 42,
        "domains_full": 2,
        "domains_sample": 2,
    }
    assert stats["quality"]["duplicate_titles"] == 0
    assert stats["top_ner"][0] == ("chicken", 2)
    assert stats["distributions"]["ingredient_lines"]["max"] == 2.0

    md = render_markdown(stats)
    assert "# RecipeNLG: statystyki próbki" in md
    assert "| chicken | 2 | 66.7 |" in md
