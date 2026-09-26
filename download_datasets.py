#!/usr/bin/env python3
"""Download the Amazon Reviews 2014 files used by DiffGRM experiments."""

from __future__ import annotations

import argparse
import gzip
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Iterable, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BASE_URL = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles"
DEFAULT_CATEGORIES = (
    "Sports_and_Outdoors",
    "Beauty",
    "Toys_and_Games",
)
AVAILABLE_CATEGORIES = (
    "Books",
    "Electronics",
    "Movies_and_TV",
    "CDs_and_Vinyl",
    "Clothing_Shoes_and_Jewelry",
    "Home_and_Kitchen",
    "Kindle_Store",
    "Sports_and_Outdoors",
    "Cell_Phones_and_Accessories",
    "Health_and_Personal_Care",
    "Toys_and_Games",
    "Video_Games",
    "Tools_and_Home_Improvement",
    "Beauty",
    "Apps_for_Android",
    "Office_Products",
    "Pet_Supplies",
    "Automotive",
    "Grocery_and_Gourmet_Food",
    "Patio_Lawn_and_Garden",
    "Baby",
    "Digital_Music",
    "Musical_Instruments",
    "Amazon_Instant_Video",
)

_PRINT_LOCK = Lock()
_CONTENT_RANGE_TOTAL = re.compile(r"/([0-9]+)$")


@dataclass(frozen=True)
class DownloadTask:
    category: str
    file_type: str
    url: str
    output_path: Path


def _log(message: str) -> None:
    with _PRINT_LOCK:
        print(message, flush=True)


def _file_name(category: str, file_type: str) -> str:
    if file_type == "reviews":
        return f"reviews_{category}_5.json.gz"
    if file_type == "metadata":
        return f"meta_{category}.json.gz"
    raise ValueError(f"Unsupported file type: {file_type}")


def build_tasks(
    categories: Sequence[str], cache_dir: Path, files: str = "all"
) -> list[DownloadTask]:
    file_types = {
        "all": ("reviews", "metadata"),
        "reviews": ("reviews",),
        "metadata": ("metadata",),
    }[files]
    tasks = []
    for category in categories:
        raw_dir = cache_dir / "AmazonReviews2014" / category / "raw"
        for file_type in file_types:
            file_name = _file_name(category, file_type)
            tasks.append(
                DownloadTask(
                    category=category,
                    file_type=file_type,
                    url=f"{BASE_URL}/{file_name}",
                    output_path=raw_dir / file_name,
                )
            )
    return tasks


def verify_gzip(path: Path, chunk_size: int = 1024 * 1024) -> None:
    """Read through a gzip stream so its trailer and CRC are validated."""
    with gzip.open(path, "rb") as stream:
        while stream.read(chunk_size):
            pass


def _remote_total_size(response, resumed_bytes: int) -> int | None:
    content_range = response.headers.get("Content-Range")
    if content_range:
        match = _CONTENT_RANGE_TOTAL.search(content_range)
        if match:
            return int(match.group(1))
    content_length = response.headers.get("Content-Length")
    if content_length:
        return resumed_bytes + int(content_length)
    return None


def _format_size(size: int | None) -> str:
    if size is None:
        return "unknown size"
    value = float(size)
    for unit in ("B", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TiB"


def _stream_download(
    task: DownloadTask,
    part_path: Path,
    timeout: float,
    chunk_size: int,
) -> None:
    resumed_bytes = part_path.stat().st_size if part_path.exists() else 0
    headers = {"User-Agent": "DiffGRM-dataset-downloader/1.0"}
    if resumed_bytes:
        headers["Range"] = f"bytes={resumed_bytes}-"

    request = Request(task.url, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        status = getattr(response, "status", response.getcode())
        is_resumed = resumed_bytes > 0 and status == 206
        if not is_resumed:
            resumed_bytes = 0
        total_size = _remote_total_size(response, resumed_bytes)
        mode = "ab" if is_resumed else "wb"
        action = "Resuming" if is_resumed else "Downloading"
        _log(
            f"[{task.category}] {action} {task.output_path.name} "
            f"({_format_size(total_size)})"
        )

        downloaded = resumed_bytes
        next_report = downloaded + 64 * 1024 * 1024
        with part_path.open(mode) as output:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                output.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    if total_size:
                        percent = downloaded * 100.0 / total_size
                        _log(
                            f"[{task.category}] {task.output_path.name}: "
                            f"{percent:.1f}%"
                        )
                    else:
                        _log(
                            f"[{task.category}] {task.output_path.name}: "
                            f"{_format_size(downloaded)}"
                        )
                    next_report += 64 * 1024 * 1024

        if total_size is not None and downloaded != total_size:
            raise OSError(
                f"Incomplete download for {task.output_path.name}: "
                f"received {downloaded} of {total_size} bytes"
            )


def download_task(
    task: DownloadTask,
    *,
    force: bool = False,
    verify: bool = True,
    retries: int = 5,
    timeout: float = 60.0,
    chunk_size: int = 1024 * 1024,
) -> Path:
    task.output_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = task.output_path.with_name(task.output_path.name + ".part")

    if force:
        task.output_path.unlink(missing_ok=True)
        part_path.unlink(missing_ok=True)
    elif task.output_path.exists():
        try:
            if verify:
                verify_gzip(task.output_path, chunk_size)
            _log(f"[{task.category}] Using cached {task.output_path.name}")
            return task.output_path
        except (gzip.BadGzipFile, EOFError, OSError) as error:
            _log(
                f"[{task.category}] Cached file is invalid, downloading again: "
                f"{error}"
            )
            task.output_path.unlink(missing_ok=True)

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            _stream_download(task, part_path, timeout, chunk_size)
            os.replace(part_path, task.output_path)
            if verify:
                _log(f"[{task.category}] Verifying {task.output_path.name}")
                verify_gzip(task.output_path, chunk_size)
            _log(f"[{task.category}] Ready: {task.output_path}")
            return task.output_path
        except HTTPError as error:
            last_error = error
            if error.code == 416:
                part_path.unlink(missing_ok=True)
        except (URLError, TimeoutError, gzip.BadGzipFile, EOFError, OSError) as error:
            last_error = error
            if task.output_path.exists():
                task.output_path.unlink(missing_ok=True)

        if attempt < retries:
            delay = min(2 ** (attempt - 1), 16)
            _log(
                f"[{task.category}] Attempt {attempt}/{retries} failed for "
                f"{task.output_path.name}: {last_error}. Retrying in {delay}s"
            )
            time.sleep(delay)

    raise RuntimeError(
        f"Failed to download {task.url} after {retries} attempts"
    ) from last_error


def _resolve_categories(requested: Iterable[str]) -> tuple[str, ...]:
    categories = tuple(requested)
    if "all" in categories:
        if len(categories) != 1:
            raise ValueError("Use --categories all without other category names")
        return AVAILABLE_CATEGORIES

    invalid = sorted(set(categories) - set(AVAILABLE_CATEGORIES))
    if invalid:
        raise ValueError(
            f"Unknown categories: {', '.join(invalid)}. "
            "Run with --list-categories to see valid names."
        )
    return categories


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download Amazon Reviews 2014 review and metadata files into the "
            "cache layout expected by DiffGRM."
        )
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=list(DEFAULT_CATEGORIES),
        help="Category names, or 'all' (default: DiffGRM reproduction categories)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("cache"),
        help="DiffGRM cache root (default: ./cache)",
    )
    parser.add_argument(
        "--files",
        choices=("all", "reviews", "metadata"),
        default="all",
        help="Which raw files to download (default: all)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Number of concurrent downloads (default: 3)",
    )
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip the gzip CRC/integrity pass after downloading",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print URLs and output paths without downloading",
    )
    parser.add_argument("--list-categories", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_categories:
        print("\n".join(AVAILABLE_CATEGORIES))
        return 0
    if args.workers < 1 or args.retries < 1:
        print("--workers and --retries must be at least 1", file=sys.stderr)
        return 2

    try:
        categories = _resolve_categories(args.categories)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2

    cache_dir = args.cache_dir.expanduser().resolve()
    tasks = build_tasks(categories, cache_dir, args.files)
    if args.dry_run:
        for task in tasks:
            print(f"{task.url} -> {task.output_path}")
        return 0

    failures = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(tasks))) as executor:
        futures = {
            executor.submit(
                download_task,
                task,
                force=args.force,
                verify=not args.no_verify,
                retries=args.retries,
                timeout=args.timeout,
            ): task
            for task in tasks
        }
        try:
            for future in as_completed(futures):
                task = futures[future]
                try:
                    future.result()
                except Exception as error:
                    failures.append((task, error))
                    _log(f"[{task.category}] ERROR: {error}")
        except KeyboardInterrupt:
            _log("Interrupted. Partial .part files were kept for the next run.")
            return 130

    if failures:
        print(f"{len(failures)} download(s) failed:", file=sys.stderr)
        for task, error in failures:
            print(f"  {task.url}: {error}", file=sys.stderr)
        return 1

    print(f"All {len(tasks)} files are ready under {cache_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
