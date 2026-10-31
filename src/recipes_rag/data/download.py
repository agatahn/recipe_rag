"""Download RecipeNLG from Kaggle (saldenisov/recipenlg)."""

from __future__ import annotations

import logging
from pathlib import Path

from recipes_rag.errors import DownloadError

KAGGLE_HANDLE = "saldenisov/recipenlg"
CSV_NAME = "full_dataset.csv"

log = logging.getLogger(__name__)


def find_csv(root: Path) -> Path | None:
    """Return the path to full_dataset.csv under root (recursive), or None."""
    if root.is_file():
        return root if root.name == CSV_NAME else None
    matches = sorted(root.rglob(CSV_NAME))
    return matches[0] if matches else None


def download_recipenlg(raw_dir: Path, force: bool = False) -> Path:
    """Download the dataset into raw_dir (skipped if the CSV is already there) and return the CSV path.

    Requires Kaggle credentials: ~/.kaggle/kaggle.json or the
    KAGGLE_USERNAME + KAGGLE_KEY (or KAGGLE_API_TOKEN) environment variables.
    """
    existing = find_csv(raw_dir) if raw_dir.exists() and not force else None
    if existing:
        log.info("CSV already downloaded: %s", existing)
        return existing

    import kagglehub  # lazy import: tests and --csv need no network

    raw_dir.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s to %s (about 2 GB unpacked)...", KAGGLE_HANDLE, raw_dir)
    try:
        path = kagglehub.dataset_download(KAGGLE_HANDLE, force_download=force, output_dir=str(raw_dir))
    except Exception as exc:  # kagglehub raises many unrelated types; wrap them all
        raise DownloadError(
            "Could not download the dataset from Kaggle. Check credentials "
            "(~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY) "
            "or pass the file manually with --csv."
        ) from exc

    csv_path = find_csv(Path(path))
    if csv_path is None:
        raise DownloadError(f"{CSV_NAME} not found in the downloaded directory: {path}")
    return csv_path
