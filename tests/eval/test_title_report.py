from __future__ import annotations

from recipes_rag.eval.topics import render_title_report, title_ngrams

TITLES = ["Chicken Risotto", "Mushroom Risotto", "Risotto with Peas", "Beef & Rice 2 Ways"]


def test_unigrams_count_titles_and_drop_stopwords_and_numbers() -> None:
    report = title_ngrams(TITLES)
    unigrams = dict(report[1])
    assert unigrams["risotto"] == 3
    assert unigrams["chicken"] == 1
    assert "with" not in unigrams
    assert "2" not in unigrams


def test_bigrams_need_adjacent_content_words() -> None:
    bigrams = dict(title_ngrams(TITLES)[2])
    assert bigrams["chicken risotto"] == 1
    assert bigrams["mushroom risotto"] == 1
    assert "risotto peas" not in bigrams  # "with" sits between them


def test_ranked_by_count_then_alphabetically() -> None:
    unigrams = title_ngrams(TITLES)[1]
    assert unigrams[0] == ("risotto", 3)
    tail = [word for word, count in unigrams if count == 1]
    assert tail == sorted(tail)


def test_top_is_capped_per_length() -> None:
    titles = [f"dish{chr(97 + i % 26)}{chr(97 + i // 26)} soup" for i in range(300)]
    report = title_ngrams(titles, top=200)
    assert len(report[1]) == 200
    assert len(report[2]) == 200


def test_markdown_holds_words_and_counts_only() -> None:
    text = render_title_report(title_ngrams(TITLES))
    assert "risotto" in text
    assert "3" in text
    assert "Beef & Rice 2 Ways" not in text
    assert "Chicken Risotto" not in text
