"""
Statistics of the linked addresses in an output directory of entity_linking
(see entity_linking.Stats), over every BZK address field and for each of
them: the linking, search and disambiguation statuses, tags, the type of the
entity each address is linked to, that type for the addresses not linked to
their finest parsed entity, and the country they lie in.

Output rows of older versions of entity_linking lack the classification and
country of some linked entities (e.g. pre-linked ones, camps, or the common
parent of tied candidates); these are looked up in the geo duckdb.

Each output file is summarized by one of up to MAX_WORKERS worker processes,
whose statistics the main process merges.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import logging
import multiprocessing
import os
from pathlib import Path
from typing import Optional

import duckdb
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from modules.entity_linking import EntityDescription, Stats, _read_jsonl, describe_entities, iris_to_describe

logger = logging.getLogger("entity_linking_stats")

MAX_WORKERS = 32
DEFAULT_NUM_WORKERS = min(MAX_WORKERS, os.process_cpu_count() or 1)

# Rows held back by a worker until the entities they are linked to are
# looked up in the geo duckdb, all at once (see _file_stats)
DESCRIBE_BATCH_SIZE = 5_000

# The geo duckdb connection of a worker process (see _initialize_worker)
_connection: Optional[duckdb.DuckDBPyConnection] = None


def _initialize_worker(geo_db_path: str, log_level: int) -> None:
    global _connection
    logging.basicConfig(level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    # one thread per worker, the workers already running in parallel
    _connection = duckdb.connect(config={"threads": 1})
    _connection.execute(f"ATTACH DATABASE '{geo_db_path}' AS geo_db (READ_ONLY)")


def _file_stats(path: str) -> tuple[Stats, int]:
    """The statistics of the rows of an output file, and their number."""
    stats = Stats()
    rows = 0
    # of the entities rows are linked to, as far as they were looked up
    descriptions: dict[str, EntityDescription] = {}
    pending_rows = []
    pending_iris = set()

    def observe_pending_rows():
        if pending_iris:
            descriptions.update(describe_entities(_connection, pending_iris))
        for pending_row in pending_rows:
            stats.observe_row(pending_row, descriptions)
        pending_rows.clear()
        pending_iris.clear()

    for row in _read_jsonl(Path(path), log_invalid=True):
        rows += 1
        iris = iris_to_describe(row) - descriptions.keys()
        if not iris:
            stats.observe_row(row, descriptions)
            continue
        pending_rows.append(row)
        pending_iris.update(iris)
        if len(pending_rows) >= DESCRIBE_BATCH_SIZE:
            observe_pending_rows()
    observe_pending_rows()
    return stats, rows


def collect_stats(paths: list[Path], geo_db_path: str, num_workers: int = DEFAULT_NUM_WORKERS) -> Stats:
    """The statistics of the rows of the given output files, each summarized by a worker process."""
    num_workers = max(1, min(num_workers, MAX_WORKERS, len(paths)))
    logger.info("Collecting the statistics of %d files with %d worker processes", len(paths), num_workers)
    stats = Stats()
    rows = 0
    failed_paths = []
    # spawned like entity_linking.LinkingPool's, duckdb holding threads a fork would not carry over
    with ProcessPoolExecutor(
        max_workers=num_workers, mp_context=multiprocessing.get_context("spawn"), initializer=_initialize_worker,
        initargs=(geo_db_path, logging.getLogger().getEffectiveLevel()),
    ) as executor, logging_redirect_tqdm():
        futures = {executor.submit(_file_stats, str(path)): path for path in paths}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Collecting statistics", unit="file"):
            path = futures[future]
            try:
                file_stats, file_rows = future.result()
            except Exception:
                logger.exception("Could not collect the statistics of %s", path)
                failed_paths.append(path)
                continue
            stats.merge(file_stats)
            rows += file_rows
    logger.info("Collected the statistics of %d rows (%d addresses)", rows, stats.observed_addresses)
    if failed_paths:
        logger.warning(
            "The statistics of %d files could not be collected: %s",
            len(failed_paths), ", ".join(str(path) for path in failed_paths))
    return stats


def main(argv=None):
    arg_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arg_parser.add_argument("output_dir", type=str, help="An output directory of entity_linking")
    arg_parser.add_argument("-P", "--file-pattern", type=str, default="*.jsonl",
                            help="Pattern of the output files, searched recursively in output_dir")
    arg_parser.add_argument("--geo-db-path", type=str, default="geo.duckdb")
    arg_parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS,
                            help=f"Worker processes, each summarizing one file at a time (at most {MAX_WORKERS})")
    arg_parser.add_argument("--max-rows", type=int, default=None,
                            help="Rows of the longer tables (e.g. countries) of the printed summary, the rest summed "
                                 "into one; all by default")
    arg_parser.add_argument("--json", type=str, default=None, help="Also write every count to this json file")
    args = arg_parser.parse_args(argv)
    if not 1 <= args.num_workers <= MAX_WORKERS:
        arg_parser.error(f"--num-workers must be between 1 and {MAX_WORKERS}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    output_dir = Path(args.output_dir)
    assert output_dir.is_dir(), f"{output_dir} is not a directory"
    paths = sorted(path for path in output_dir.rglob(args.file_pattern) if path.is_file())
    stats = collect_stats(paths, args.geo_db_path, args.num_workers)
    print(stats.summary(max_rows=args.max_rows))
    if args.json is not None:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(stats.to_dict(), f, ensure_ascii=False, indent=2)
        logger.info("Wrote the counts to %s", args.json)


if __name__ == "__main__":
    main()
