"""Pobieranie RecipeNLG z Kaggle (saldenisov/recipenlg)."""

from __future__ import annotations

import logging
from pathlib import Path

KAGGLE_HANDLE = "saldenisov/recipenlg"
CSV_NAME = "full_dataset.csv"

log = logging.getLogger(__name__)


def find_csv(root: Path) -> Path | None:
    """Zwraca ścieżkę do full_dataset.csv w katalogu (rekurencyjnie) albo None."""
    if root.is_file():
        return root if root.name == CSV_NAME else None
    matches = sorted(root.rglob(CSV_NAME))
    return matches[0] if matches else None


def download_recipenlg(raw_dir: Path, force: bool = False) -> Path:
    """Pobiera zbiór do raw_dir (pomija, jeśli CSV już tam jest) i zwraca ścieżkę do CSV.

    Wymaga poświadczeń Kaggle: ~/.kaggle/kaggle.json albo zmiennych
    KAGGLE_USERNAME + KAGGLE_KEY (lub KAGGLE_API_TOKEN).
    """
    existing = find_csv(raw_dir) if raw_dir.exists() and not force else None
    if existing:
        log.info("CSV już pobrany: %s", existing)
        return existing

    import kagglehub  # import leniwy: testy i --csv nie potrzebują sieci

    raw_dir.mkdir(parents=True, exist_ok=True)
    log.info("Pobieram %s do %s (ok. 2 GB po rozpakowaniu)...", KAGGLE_HANDLE, raw_dir)
    try:
        path = kagglehub.dataset_download(
            KAGGLE_HANDLE, force_download=force, output_dir=str(raw_dir)
        )
    except Exception as exc:
        raise RuntimeError(
            "Nie udało się pobrać zbioru z Kaggle. Sprawdź poświadczenia "
            "(~/.kaggle/kaggle.json lub KAGGLE_USERNAME/KAGGLE_KEY) "
            "albo podaj plik ręcznie przez --csv."
        ) from exc

    csv_path = find_csv(Path(path))
    if csv_path is None:
        raise FileNotFoundError(f"Brak {CSV_NAME} w pobranym katalogu: {path}")
    return csv_path
