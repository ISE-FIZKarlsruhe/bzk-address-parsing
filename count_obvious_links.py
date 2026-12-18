"""
Counts how many addresses get an "obvious" link (see modules/obvious_link.py)
after each normalization of modules/address_normalization.py.

The raw addresses come from a duckdb such as the one unique_address_occurrences.sql
expects: a table (bzk_raw by default) holding them in the columns ADDRESS_COLUMNS.

For each normalization function:
1. The raw addresses are normalized and their occurrences summed up by
   normalized value. Empty values are discarded.
2. Each normalized value goes through a very simple parsing: its stop words are
   removed and, of the words left,
     - two are taken for a city followed by a country;
     - one is of Unknown type, and may only be linked to a city, a country, or a
       camp or ghetto;
     - any other number is not parsed, so the value gets no obvious link.
3. The parsed values are linked as entity_linking does, and the links checked
   with is_obvious_link. Those whose second word cannot stand for a country are
   not linked at all, since they cannot pass the check (see CountryNames).

Run from the root of the repository, with the geo duckdb and the search index
already built:
    python count_obvious_links.py bzk.duckdb data/obvious_links.json

Linking takes hours for the millions of addresses of the whole BZK. The links
already checked are kept in --checks-cache, so that an interrupted run can be
resumed. Delete it after changing how addresses are linked or checked. It holds
addresses, unlike the output, which only holds counts (cache/ is gitignored).

Output:
    {
      "created_at": ..., "database": ..., "table": ...,
      "raw": {"distinct_values": ..., "occurrences": ...},
      "failed_parses": number of distinct parses whose linking raised an
        exception, counted as without an obvious link and retried by the next run,
      "normalizations": {
        function name: {
          "distinct_values": {
            "total": ..., "obvious_link": ..., "no_obvious_link": ...,
            "by_word_count": {word count: {"total": ..., "obvious_link": ..., "no_obvious_link": ...}},
            "obvious_links_by_type": {"City": ..., "Country": ..., "Camp": ...}
          },
          "occurrences": the same, weighing each value by its number of occurrences
        }
      }
    }
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import batched
import json
import logging
import multiprocessing
from pathlib import Path
import sqlite3
from typing import Iterable, Mapping, Optional

import duckdb
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from tqdm.contrib.logging import tqdm_logging_redirect

from modules.abbrev_list_expander import expand_abbreviations
import modules.address_normalization as an
from modules.entity_linking import (
    _WORD_PATTERN, DEFAULT_NUM_WORKERS, LinkingOutcome, LinkingPool, build_camp_matcher, build_disambiguator,
    build_geo_db_searcher, link_field)
from modules.geo_db_search import _remove_stop_words
from modules.obvious_link import (
    CAMP_ENTITY_TYPE, _are_words_within, _is_city, _is_country, _max_edits, _normalized_forms, _place,
    _without_camp_terms, _words, is_obvious_link, unambiguous_places)

logger = logging.getLogger("count_obvious_links")

NORMALIZATIONS: tuple[an.NormalizationFunction, ...] = (
    an.normalize_nfc,
    an.normalize_collapsed,
    an.normalize_separators,
    an.normalize_lowercase_nonumbers,
    an.normalize_german_ascii,
    an.normalize_separators_german_ascii,
)

# By number of words
WORD_COUNT_NAMES = {0: "no_words", 1: "one_word", 2: "two_words"}
MORE_WORDS_NAME = "more_than_two_words"
LINKED_TYPES = ("City", "Country", CAMP_ENTITY_TYPE)

# Any of entity_linking.FIELD_PREFIXES, which the linking does not depend on
_FIELD_PREFIX = "vbp"
_PARSING_CHUNK_SIZE = 5_000
_CHECKS_PER_COMMIT = 500


# ---------------------------------------------------------------------------
# Addresses
# ---------------------------------------------------------------------------

def load_raw_value_counts(database_path: str | Path, table: str) -> dict[str, int]:
    """The distinct raw addresses with their number of occurrences."""
    quoted_table = '"' + table.replace('"', '""') + '"'
    with duckdb.connect(str(database_path), read_only=True) as connection:
        return dict(connection.execute(f"""
            SELECT place, count(*)
            FROM (UNPIVOT {quoted_table} ON {', '.join(an.ADDRESS_COLUMNS)} INTO NAME source_column VALUE place)
            GROUP BY place
        """).fetchall())


def count_normalized_values(
    raw_counts: Mapping[str, int], function: an.NormalizationFunction, executor: Optional[ProcessPoolExecutor] = None,
) -> Counter[str]:
    """The distinct values left by a normalization function, with their number of occurrences."""
    counts: Counter[str] = Counter()
    for raw, normalized in an.normalize_addresses(list(raw_counts), {"normalized": function}, executor).items():
        counts[normalized["normalized"]] += raw_counts[raw]
    counts.pop("", None)
    return counts


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def split_words(normalized: str) -> list[str]:
    """
    The words of a normalized value, without stop words. They may be separated
    by spaces or by the separators entity_linking splits words at (e.g. "/").
    """
    words = _WORD_PATTERN.findall(_remove_stop_words(normalized))
    return [word for word in words if any(c.isalnum() for c in word)]


def parsed_row(text: str) -> dict:
    """
    One or two space separated words as a row of parsed addresses for
    link_field: a place of Unknown type, or a city and a country.
    """
    city, *country = text.split(" ")
    row = {
        "address_id": text,
        "prefix": _FIELD_PREFIX,
        f"{_FIELD_PREFIX}.raw": text,
        # link_field does not read Unknown entities, but takes the City of a
        # single word address with this status for one
        f"{_FIELD_PREFIX}.status": "fully_parsed",
        f"{_FIELD_PREFIX}.City.text": city,
    }
    if country:
        row[f"{_FIELD_PREFIX}.Country.text"], = country
    return row


class CountryNames:
    """
    Rules out the two word addresses which cannot get an obvious link, as most
    of them (e.g. "Bad Homburg"), without the cost of linking them.

    is_obvious_link requires every word to be accounted for, and only a country
    can account for the second one. That country must have been found by its
    abbreviation, or by a name which the word fuzzily matches. The exceptions,
    never ruled out, are the addresses mentioning a camp or ghetto, and those
    which are the name of a country as a whole (e.g. "Saudi Arabia").
    """
    def __init__(self, names: Iterable[str]):
        # by number of words, which names must share with the text to match it
        self._forms: dict[int, list[str]] = defaultdict(list)
        for form in {form for name in names for form in _normalized_forms(name)}:
            self._forms[len(form.split())].append(form)
        self._matches: dict[str, bool] = {}

    @classmethod
    def load(cls, geo_db_path: str | Path) -> "CountryNames":
        with duckdb.connect(str(geo_db_path), read_only=True) as connection:
            names = connection.execute("""
                SELECT DISTINCT geographical_names.name
                FROM geographical_names JOIN geographical_entities USING (iri)
                WHERE list_contains(possible_entity_types, 'Country')
            """).fetchall()
        # countries next to a camp are looked up by the listed words instead
        return cls([*(name for name, in names), *(word for word, _ in unambiguous_places())])

    def may_match(self, text: str) -> bool:
        """Whether the text abbreviates a place or fuzzily matches a name, as is_fuzzy_match."""
        if text not in self._matches:
            self._matches[text] = self._may_match(text)
        return self._matches[text]

    def _may_match(self, text: str) -> bool:
        text, iri = expand_abbreviations(text)
        if iri is not None:
            return True
        max_edits = [_max_edits(word) for word in _words(text)]
        return any(
            _are_words_within(max_edits, query_form.split(), form.split())
            for query_form in _normalized_forms(text)
            for form, _, _ in process.extract(
                query_form, self._forms.get(len(max_edits), ()), scorer=Levenshtein.distance,
                score_cutoff=sum(max_edits), limit=None)
        )

    def rules_out(self, text: str) -> bool:
        city, *country = text.split(" ")
        return (
            len(country) > 0
            and not set(_words(text)) <= set(_words(city))
            and _without_camp_terms(text) == text
            and not self.may_match(country[0])
            and not self._may_match(text)
        )


# Of a parsing worker process (see _initialize_parsing_worker)
_country_names: Optional[CountryNames] = None


def _initialize_parsing_worker(country_names: CountryNames) -> None:
    global _country_names
    _country_names = country_names


def _parse_chunk(normalized_values: Iterable[str]) -> list[tuple[int, Optional[str]]]:
    """
    The number of words of each value along with those words, separated by
    spaces, or None if they are not to be linked.
    """
    parsed = []
    for normalized in normalized_values:
        words = split_words(normalized)
        text = " ".join(words)
        to_link = len(words) in (1, 2) and not _country_names.rules_out(text)
        parsed.append((len(words), text if to_link else None))
    return parsed


@dataclass
class Counts:
    """Of distinct normalized values, and of their occurrences."""
    distinct_values: int = 0
    occurrences: int = 0

    def add(self, distinct_values: int, occurrences: int) -> None:
        self.distinct_values += distinct_values
        self.occurrences += occurrences


@dataclass
class ParsedValues:
    """The values left by a normalization function."""
    # by number of words (see WORD_COUNT_NAMES)
    by_word_count: dict[str, Counts] = field(
        default_factory=lambda: {name: Counts() for name in (*WORD_COUNT_NAMES.values(), MORE_WORDS_NAME)})
    # of the values to link, by their words, separated by spaces
    to_link: dict[str, Counts] = field(default_factory=dict)


def parse_values(counts: Mapping[str, int], executor: ProcessPoolExecutor) -> ParsedValues:
    parsed_values = ParsedValues()
    parsed_chunks = executor.map(_parse_chunk, batched(counts, _PARSING_CHUNK_SIZE))
    parsed = (item for chunk in parsed_chunks for item in chunk)
    for occurrences, (word_count, text) in zip(counts.values(), parsed, strict=True):
        parsed_values.by_word_count[WORD_COUNT_NAMES.get(word_count, MORE_WORDS_NAME)].add(1, occurrences)
        if text is not None:
            parsed_values.to_link.setdefault(text, Counts()).add(1, occurrences)
    return parsed_values


# ---------------------------------------------------------------------------
# Links
# ---------------------------------------------------------------------------

def linked_type(outcome: LinkingOutcome) -> Optional[str]:
    """Which of LINKED_TYPES an address was linked to, None if to none of them."""
    if outcome.iri is None:
        return None
    if outcome.entity_type == CAMP_ENTITY_TYPE:
        return CAMP_ENTITY_TYPE
    entity = outcome.address.linked_to.finest_grain_entity
    if _is_country(_place(entity)):
        return "Country"
    return "City" if _is_city(entity) else None


def obvious_link_type(row: dict, camp_matcher, geo_db_searcher, disambiguator) -> Optional[str]:
    """The type (see linked_type) of the obvious link of a parsed row, None if it has none."""
    outcome = link_field(row, row["prefix"], camp_matcher, geo_db_searcher, disambiguator)
    type_ = linked_type(outcome)
    return type_ if type_ is not None and is_obvious_link(outcome, geo_db_searcher) else None


class ChecksCache:
    """The obvious link type of each parsed value already checked, in a sqlite database."""
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        self._connection.execute("CREATE TABLE IF NOT EXISTS checks (text TEXT PRIMARY KEY, obvious_link_type TEXT)")

    def load(self) -> dict[str, Optional[str]]:
        return dict(self._connection.execute("SELECT text, obvious_link_type FROM checks"))

    def save(self, checks: Iterable[tuple[str, Optional[str]]]) -> None:
        with self._connection:
            self._connection.executemany("INSERT OR REPLACE INTO checks VALUES (?, ?)", checks)

    def close(self) -> None:
        self._connection.close()


def _failed_check(row: dict, exception: Exception) -> Exception:
    logger.error("Could not link %r: %r", row["address_id"], exception)
    return exception


def check_links(
    texts: Iterable[str], cache: ChecksCache, search_index_path: str, geo_db_path: str, num_workers: int,
) -> dict[str, Optional[str]]:
    """
    The type of the obvious link (see obvious_link_type) of each parsed value,
    from the cache if already there. Those which could not be linked are missing.
    """
    checks = cache.load()
    texts = list(dict.fromkeys(texts))
    pending = [text for text in texts if text not in checks]
    logger.info("%d distinct parsed values to link, %d of them already checked", len(texts), len(texts) - len(pending))
    if pending:
        camp_matcher = build_camp_matcher()
        geo_db_searcher = build_geo_db_searcher(search_index_path, geo_db_path=geo_db_path)
        disambiguator = build_disambiguator(geo_db_path)
        try:
            with LinkingPool(camp_matcher, geo_db_searcher, disambiguator, num_workers) as pool, \
                    tqdm_logging_redirect(total=len(pending), desc="Checking links") as progress_bar:
                results = zip(pending, pool.map(obvious_link_type, map(parsed_row, pending), on_error=_failed_check))
                for batch in batched(results, _CHECKS_PER_COMMIT):
                    new_checks = [(text, type_) for text, type_ in batch if not isinstance(type_, Exception)]
                    cache.save(new_checks)
                    checks.update(new_checks)
                    progress_bar.update(len(batch))
        finally:
            geo_db_searcher.finalize()
            disambiguator.close()
    return {text: checks[text] for text in texts if text in checks}


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def summarize(parsed_values: ParsedValues, checks: Mapping[str, Optional[str]]) -> dict:
    """The counts of a normalization function, in the format of the output (see the module docstring)."""
    obvious_by_word_count = {name: Counts() for name in parsed_values.by_word_count}
    obvious_by_type = {type_: Counts() for type_ in LINKED_TYPES}
    for text, counts in parsed_values.to_link.items():
        type_ = checks.get(text)
        if type_ is not None:
            word_count_name = WORD_COUNT_NAMES[len(text.split(" "))]
            for obvious in (obvious_by_word_count[word_count_name], obvious_by_type[type_]):
                obvious.add(counts.distinct_values, counts.occurrences)

    def link_counts(total: int, obvious: int) -> dict[str, int]:
        return {"total": total, "obvious_link": obvious, "no_obvious_link": total - obvious}

    summary = {}
    for measure in ("distinct_values", "occurrences"):
        totals = {name: getattr(counts, measure) for name, counts in parsed_values.by_word_count.items()}
        obvious = {name: getattr(counts, measure) for name, counts in obvious_by_word_count.items()}
        summary[measure] = {
            **link_counts(sum(totals.values()), sum(obvious.values())),
            "by_word_count": {name: link_counts(totals[name], obvious[name]) for name in totals},
            "obvious_links_by_type": {type_: getattr(counts, measure) for type_, counts in obvious_by_type.items()},
        }
    return summary


def main(argv=None):
    arg_parser = argparse.ArgumentParser(
        description="Counts how many addresses get an obvious link after each normalization.")
    arg_parser.add_argument("database", type=str, help="The duckdb holding the raw addresses")
    arg_parser.add_argument("output_json", type=str)
    arg_parser.add_argument("--table", type=str, default="bzk_raw", help="The table holding the raw addresses")
    arg_parser.add_argument("--checks-cache", type=str, default="cache/obvious_link_checks.sqlite")
    arg_parser.add_argument("--search-index-path", type=str, default=".geo_db_search_index/tantivy_index")
    arg_parser.add_argument("--geo-db-path", type=str, default="geo.duckdb")
    arg_parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    args = arg_parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    raw_counts = load_raw_value_counts(args.database, args.table)
    raw = {"distinct_values": len(raw_counts), "occurrences": sum(raw_counts.values())}
    logger.info("Loaded %(distinct_values)d distinct raw addresses (%(occurrences)d occurrences)", raw)

    parsed_values: dict[str, ParsedValues] = {}
    # spawned rather than forked, as for LinkingPool
    with ProcessPoolExecutor(
            args.num_workers, multiprocessing.get_context("spawn"),
            _initialize_parsing_worker, (CountryNames.load(args.geo_db_path),)) as executor:
        for function in NORMALIZATIONS:
            counts = count_normalized_values(raw_counts, function, executor)
            parsed_values[function.__name__] = parse_values(counts, executor)
            logger.info("%s: %d distinct values, %d distinct parsed values to link", function.__name__, len(counts),
                        len(parsed_values[function.__name__].to_link))
    del raw_counts

    to_link = {text for values in parsed_values.values() for text in values.to_link}
    with closing(ChecksCache(args.checks_cache)) as cache:
        # sorted so that the order is the same in every run
        checks = check_links(sorted(to_link), cache, args.search_index_path, args.geo_db_path, args.num_workers)
    failed_parses = len(to_link) - len(checks)
    if failed_parses:
        logger.warning("%d parsed values could not be linked; run again to retry them", failed_parses)

    result = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "database": Path(args.database).name,
        "table": args.table,
        "raw": raw,
        "failed_parses": failed_parses,
        "normalizations": {name: summarize(values, checks) for name, values in parsed_values.items()},
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.info("Results written to %s", output_path)


if __name__ == "__main__":
    main()
