"""Plan block 1: download RecipeNLG, draw a 50k sample stratified by domain, compute statistics.

uv run prepare-data                       # download from Kaggle into data/raw
uv run prepare-data --csv path/full_dataset.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from recipes_rag.data.download import download_recipenlg
from recipes_rag.data.report import render_markdown
from recipes_rag.data.sampling import build_sample
from recipes_rag.data.stats import compute_stats
from recipes_rag.errors import RecipesRagError

DEFAULT_N = 50_000
DEFAULT_SEED = 42

log = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, help="existing full_dataset.csv (skips the download)")
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="working directory (default: data)")
    p.add_argument("--n", type=int, default=DEFAULT_N, help=f"sample size (default: {DEFAULT_N})")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"random seed (default: {DEFAULT_SEED})")
    p.add_argument("--force-download", action="store_true", help="download again even if the CSV exists")
    args = p.parse_args(argv)
    if args.n <= 0:
        p.error("--n must be positive")
    if args.csv is not None and not args.csv.is_file():
        p.error(f"file not found: {args.csv}")
    return args


def run(args: argparse.Namespace) -> Path:
    csv_path = args.csv or download_recipenlg(args.data_dir / "raw", force=args.force_download)
    result = build_sample(csv_path, n=args.n, seed=args.seed)

    sample_dir = args.data_dir / "sample"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / f"recipes_{args.n // 1000}k_seed{args.seed}.parquet"
    result.sample.to_parquet(sample_path, index=False)
    log.info("Sample: %s", sample_path)

    stats = compute_stats(result.sample, result.full_domain_counts, result.full_size, args.seed)
    stats_dir = args.data_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    (stats_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = stats_dir / "stats.md"
    report_path.write_text(render_markdown(stats), encoding="utf-8")
    log.info("Statistics: %s", report_path)
    return report_path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    load_dotenv()  # .env from the current directory; variables already set in the environment win
    try:
        run(parse_args(argv))
    except RecipesRagError as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
