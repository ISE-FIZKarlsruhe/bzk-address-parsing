"""
TEMPORARY SCRIPT: applies to the output files of a previous run of
modules.entity_linking the changes made to it since, without linking again:

- The synthetic iris of regional terms (see geo_db_search.is_regional_term_entity)
  are never written: "{prefix}.{EntityType}.iri" (and its closest geonames
  id) is set to null for every entity matched as one, and an address linked
  to one, which should never happen, is left unlinked ("{prefix}.iri" set to
  null, as is "{prefix}.entity_type", tagged "unresolved" and given the
  disambiguation status of entity_linking.regional_term_disambiguation_status),
  an error being logged.
- The search status of addresses tagged as not a location is just
  TAGGED_NOT_A_LOCATION, without the tags that used to follow it in
  parentheses (e.g. "TAGGED_NOT_A_LOCATION (deportation, missing)"), which
  "{prefix}.tags" already holds.
- As a sanity check, an error is logged for every iri left once the regional
  term iris are dropped (of an address, its entities or its ambiguous
  candidates) that is neither a geonames nor a wikidata iri.
- "{prefix}.closest_geonames_id" for the iri every address is linked to, and
  "{prefix}.{EntityType}.closest_geonames_id" for that of every entity linked
  (see entity_linking.closest_geonames_id), an error being logged for every
  iri it cannot be established for. That of a camp/ghetto comes from the
  camps reference (see CampMatch.closest_geonames_id), and any other from the
  geo duckdb.
- Addresses disambiguated by common parent are typed by the classification of
  that parent (see entity_linking.classification_name), which is not linked
  as the entity type picked for it by Disambiguator._link_to_common_parent
  ("{prefix}.{EntityType}.iri" is set to null) unless the two agree.
- Every linked address of rows of versions writing no
  "{prefix}.classification" gets it, and "{prefix}.country", from the geo
  duckdb (a camp/ghetto too, as entity_linking._unsearched_entity_metadata
  does), so that the statistics count none of them as "Not in output".
- A camp/ghetto address with no country (its iri not being in the geo
  duckdb, e.g. a wikidata iri) gets that of its closest geonames entity
  ("{prefix}.country" and "{prefix}.Camp.country", see
  entity_linking.camp_country), a warning being logged when that has none.
- A camp/ghetto address linked to a geonames iri found since not to exist
  anymore (see fix_invalid_camp_geonames.FIXED_INVALID_IDS, e.g. Sobibór's),
  or to that of the town of the camp (see camp_search.GEONAMES_TOWN_IDS,
  e.g. Lichtenburg's), is linked to the iri the camp matcher now gives that
  camp, its wikidata iri, before its closest geonames id, classification and country are
  established as above (the closest geonames id of a camp, from the current
  camps reference, then no longer being one of those either).

Every file of input_path (a previous output directory, or one output file)
is written, fixed, to the same relative path under output_dir, along with a
log (entity_linking.log) of the fix and of the same statistics a run of
entity_linking logs. A file already fixed into output_dir is skipped, so an
interrupted fix can be resumed.

Usage: python fix_linking_outputs.py <previous output dir> <new output dir>
"""

import argparse
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Iterator, Optional

from tqdm.contrib.logging import tqdm_logging_redirect

from modules.camp_search import DEFAULT_CAMPS_REFERENCE_PATH, CampMatch
from modules.entity_linking import (
    CAMP_CLASSIFICATION_NAME, DEFAULT_STATS_INTERVAL_SECONDS, ENTITY_TYPE_COLUMNS, FIELD_PREFIXES,
    FINAL_STATS_MAX_ROWS, LOG_FILE_NAME, PERIODIC_STATS_MAX_ROWS, DisambiguationStatus, SearchStatus, Stats, regional_term_disambiguation_status,
    _clean_optional_str, _read_jsonl, _row_label, build_camp_matcher, build_geo_db_searcher, classification_name,
    closest_geonames_id, is_exception_row, prefixes_in_row, resolve_camp_closest_geonames_id, resolve_camp_country,
)
from modules.entity_linking_eval_metrics import normalize_iri
from modules.geo_db_search import REGIONAL_TERM_IRI_PREFIX, GeoDBSearch, geo_db_iri
from fix_invalid_camp_geonames import RELINKED_IRIS, _previous_places_by_geonames_iri

logger = logging.getLogger("entity_linking")

# The entity types "{prefix}.{EntityType}.iri" columns are written for (see
# entity_linking.apply_outcome_to_row)
ENTITY_IRI_TYPES = [*ENTITY_TYPE_COLUMNS, CAMP_CLASSIFICATION_NAME]

# Iris looked up in the geo duckdb at once
LOOKUP_BATCH_SIZE = 5_000

# The iris an address or entity may be linked to, once normalized (see
# normalize_iri): geonames and wikidata ones
_LINKABLE_IRI_REGEX = re.compile(r"^https://(?:sws\.geonames\.org/\d+|www\.wikidata\.org/entity/Q\d+)$")


class GeoDBEntity:
    """What the fix needs of an entity of the geo duckdb."""
    __slots__ = ("classification", "country", "closest_geonames_id")

    def __init__(self, classification, country, closest_geonames_id):
        self.classification = classification
        self.country = country
        self.closest_geonames_id = closest_geonames_id


class EntityLookup:
    """
    The entities iris refer to: camps/ghettos by the camps reference, and
    every other in the geo duckdb, looked up in batches (see prefetch) and
    cached; GeoDBSearch.entity_by_iri writes its cache to disk on every
    lookup, too slow for a whole corpus. Regional terms are never looked up,
    their iris being dropped (see fix_row).
    """
    def __init__(
        self, geo_db_searcher: GeoDBSearch, camps_by_iri: dict[str, CampMatch],
        camps_by_invalid_iri: Optional[dict[str, CampMatch]] = None,
    ):
        self.geo_db_searcher = geo_db_searcher
        self.camps_by_iri = camps_by_iri
        # the camp each geonames iri of fix_invalid_camp_geonames.RELINKED_IRIS
        # was given to (see _camps_by_invalid_iri)
        self.camps_by_invalid_iri = camps_by_invalid_iri or {}
        # normalized iri -> GeoDBEntity, or None if not in the geo duckdb
        self._entities: dict[str, Optional[GeoDBEntity]] = {}

    def prefetch(self, iris: set[str]) -> None:
        iris = {normalize_iri(iri) for iri in iris} - self._entities.keys()
        iris = sorted(iris)
        for start in range(0, len(iris), LOOKUP_BATCH_SIZE):
            batch = iris[start:start + LOOKUP_BATCH_SIZE]
            lookup_iris = {geo_db_iri(iri): iri for iri in batch}
            for iri in batch:
                self._entities[iri] = None
            # as entity_linking.describe_entities, with the closest geonames id
            rows = self.geo_db_searcher.connection.execute(
                """
                SELECT e.iri, e.classification, COALESCE(h.country_name, c.country_name), e.closest_geonames_id
                FROM (
                    SELECT iri, classification, iso_country_code, closest_geonames_id
                    FROM geo_db.geographical_entities
                    WHERE iri IN (SELECT unnest(?))
                ) e
                    LEFT JOIN geo_db.country_data c ON e.iso_country_code = c.iso_code
                    LEFT JOIN geo_db.historical_country_data h ON e.iri = h.iri
                """,
                [list(lookup_iris)]).fetchall()
            for iri, classification, country, geonames_id in rows:
                self._entities[lookup_iris[iri]] = GeoDBEntity(classification, country, geonames_id)

    def entity(self, iri: str) -> Optional[GeoDBEntity]:
        normalized = normalize_iri(iri)
        if normalized not in self._entities:
            self.prefetch({normalized})
        return self._entities[normalized]

    def closest_geonames_id(self, iri: str, is_camp: bool, address_id: str, entity_type: str) -> Optional[int]:
        """
        See entity_linking.resolve_closest_geonames_id and
        resolve_camp_closest_geonames_id, which log the same errors.
        """
        if is_camp:
            camp_match = self.camps_by_iri.get(normalize_iri(iri))
            if camp_match is not None:
                return resolve_camp_closest_geonames_id(camp_match, address_id)
            logger.error(
                "Address %s: could not establish the closest geonames id of the camp/ghetto %s: "
                "it is not in the camps reference", address_id, iri)
            return None
        entity = self.entity(iri)
        geonames_id = closest_geonames_id(iri, entity)
        if geonames_id is None:
            reason = "it is not in the geo duckdb" if entity is None else "the geo duckdb has none for it"
            logger.error(
                "Address %s: could not establish the closest geonames id of the %s entity %s: %s",
                address_id, entity_type, iri, reason)
        return geonames_id


def _address_id(row: dict, prefix: str) -> str:
    """As entity_linking._link_field names the address in its log messages."""
    card_id = row.get("card_id", row.get("filename"))
    return str(row.get("address_id", f"{card_id}/{FIELD_PREFIXES[prefix].name}"))


def _iris_of_row(row: dict) -> set[str]:
    """Every iri of a row whose entity fix_row may need (see EntityLookup.prefetch)."""
    iris = set()
    for prefix in prefixes_in_row(row):
        for column in (f"{prefix}.iri", *(f"{prefix}.{name}.iri" for name in ENTITY_IRI_TYPES)):
            iri = _clean_optional_str(row.get(column))
            if isinstance(iri, str) and not iri.startswith(REGIONAL_TERM_IRI_PREFIX):
                iris.add(iri)
    return iris


def _with_inserted(row: dict, insertions: dict[str, list[tuple[str, object]]]) -> dict:
    """
    `row` with the (key, value) pairs of insertions[anchor] right after the
    anchor column, as entity_linking.apply_outcome_to_row orders them, or
    replacing the value of a column already there (e.g. of a row fixed before).
    """
    pending = {key: value for pairs in insertions.values() for key, value in pairs}
    output = {}
    for key, value in row.items():
        if key in output:
            # already inserted after its anchor
            continue
        output[key] = pending.pop(key, value)
        for new_key, _ in insertions.get(key, ()):
            if new_key in pending:
                output[new_key] = pending.pop(new_key)
    output.update(pending)
    return output


def _check_iris(row: dict, prefix: str, address_id: str) -> None:
    """Sanity check: logs an error for every iri of the address in `row` that is neither a geonames nor a wikidata one."""
    columns = (f"{prefix}.iri", *(f"{prefix}.{name}.iri" for name in ENTITY_IRI_TYPES))
    iris = [(column, row.get(column)) for column in columns]
    iris += [(f"{prefix}.ambiguous_iris", iri) for iri in row.get(f"{prefix}.ambiguous_iris") or ()]
    for column, iri in iris:
        iri = _clean_optional_str(iri)
        if iri is not None and not (isinstance(iri, str) and _LINKABLE_IRI_REGEX.match(normalize_iri(iri))):
            logger.error("Address %s: %s holds %r, which is neither a geonames nor a wikidata iri", address_id, column, iri)


def _drop_regional_term_iris(row: dict, prefix: str, address_id: str) -> int:
    """
    Sets to null the synthetic regional term iris of the address in `row`
    (see entity_linking._linked_entity_metadata), and how many addresses were
    linked to one (0 or 1), leaving them unlinked.
    """
    for name in ENTITY_IRI_TYPES:
        entity_iri = _clean_optional_str(row.get(f"{prefix}.{name}.iri"))
        if isinstance(entity_iri, str) and entity_iri.startswith(REGIONAL_TERM_IRI_PREFIX):
            logger.debug(
                "Address %s: %s matched as the regional term %s; leaving its iri out", address_id, name, entity_iri)
            row[f"{prefix}.{name}.iri"] = None
            if f"{prefix}.{name}.closest_geonames_id" in row:
                row[f"{prefix}.{name}.closest_geonames_id"] = None
    iri = _clean_optional_str(row.get(f"{prefix}.iri"))
    if not (isinstance(iri, str) and iri.startswith(REGIONAL_TERM_IRI_PREFIX)):
        return 0
    disambiguation_status = regional_term_disambiguation_status(
        row.get(f"{prefix}.disambiguation_status") == DisambiguationStatus.DISAMBIGUATED_BY_COMMON_PARENT,
        row.get(f"{prefix}.possible_links_count"))
    logger.error(
        "Address %s: linked to the regional term %s, which cannot be linked; leaving the address unlinked (%s)",
        address_id, iri, disambiguation_status)
    row[f"{prefix}.iri"] = None
    row[f"{prefix}.entity_type"] = None
    row[f"{prefix}.disambiguation_status"] = disambiguation_status
    # written by entity_linking.apply_outcome_to_row only for linked addresses
    for column in ("classification", "country", "closest_geonames_id"):
        row.pop(f"{prefix}.{column}", None)
    tags = list(row.get(f"{prefix}.tags") or ())
    if "unresolved" not in tags:
        row[f"{prefix}.tags"] = ["unresolved", *tags]
    return 1


def _camps_by_invalid_iri(camp_matcher, camps_reference_path: Path) -> dict[str, CampMatch]:
    """
    The camp, as the camp matcher now gives it, each geonames iri of
    fix_invalid_camp_geonames.RELINKED_IRIS was given to before its id was
    deemed invalid or that of a town; left out (an error being logged) if given to several.
    """
    camps_by_wikidata_iri: dict[str, CampMatch] = {}
    for camp_match in camp_matcher._index.values():
        camps_by_wikidata_iri.setdefault(normalize_iri(camp_match.wikidata_iri), camp_match)
    camps = {}
    for iri, places in _previous_places_by_geonames_iri(camps_reference_path).items():
        if len(places) != 1:
            logger.error("The invalid or town geonames iri %s was given to several camps, %s; not relinking it", iri, sorted(places))
            continue
        camp_match = camps_by_wikidata_iri.get(normalize_iri(next(iter(places))))
        if camp_match is not None:
            camps[iri] = camp_match
    logger.info(
        "Relinking camps linked to invalid or town geonames iris: %s",
        {iri: camp_match.iri for iri, camp_match in camps.items()})
    return camps


def _relink_invalid_camp_iri(row: dict, prefix: str, address_id: str, lookup: EntityLookup) -> int:
    """
    Links a camp/ghetto address linked to an invalid or town geonames iri (see the
    module docstring) to the iri of its camp, in place; returns 1 if it did.
    """
    iri = normalize_iri(_clean_optional_str(row.get(f"{prefix}.iri")))
    if row.get(f"{prefix}.entity_type") != CAMP_CLASSIFICATION_NAME or iri not in RELINKED_IRIS:
        return 0
    camp_match = lookup.camps_by_invalid_iri.get(iri)
    if camp_match is None:
        logger.error("Address %s: cannot tell which camp its invalid or town geonames iri %s stands for", address_id, iri)
        return 0
    logger.info(
        "Address %s: camp linked to the invalid or town geonames iri %s relinked to %s (%r)",
        address_id, iri, camp_match.iri, camp_match.label)
    camp_prefix = f"{prefix}.{CAMP_CLASSIFICATION_NAME}"
    row[f"{prefix}.iri"] = camp_match.iri
    if normalize_iri(_clean_optional_str(row.get(f"{camp_prefix}.iri"))) == iri:
        row[f"{camp_prefix}.iri"] = camp_match.iri
    # the classification and country of the entity of the iri the camp was
    # linked to (e.g. a town's) no longer apply: those of the camp's iri, as
    # entity_linking._unsearched_entity_metadata gives them, its country
    # being that of its closest geonames entity if none (see fix_row)
    entity = lookup.entity(camp_match.iri)
    classification = entity.classification if entity is not None else None
    country = entity.country if entity is not None else None
    for column, value in ((f"{prefix}.classification", classification), (f"{prefix}.country", country)):
        if column in row:
            row[column] = value
    # written only when known, by entity_linking.apply_outcome_to_row
    for column, value in ((f"{camp_prefix}.classification", classification), (f"{camp_prefix}.country", country)):
        if value is None:
            row.pop(column, None)
        elif column in row:
            row[column] = value
    return 1


def fix_row(row: dict, lookup: EntityLookup) -> tuple[dict, int, int, int]:
    """
    The row with the changes of the module docstring, how many of its
    addresses were retyped, how many were unlinked from a regional term, and
    how many camps were relinked from an invalid or town geonames iri.
    """
    row = dict(row)
    insertions: dict[str, list[tuple[str, object]]] = {}
    retyped = 0
    unlinked = 0
    relinked = 0
    for prefix in prefixes_in_row(row):
        address_id = _address_id(row, prefix)
        unlinked += _drop_regional_term_iris(row, prefix, address_id)
        relinked += _relink_invalid_camp_iri(row, prefix, address_id, lookup)
        search_status = row.get(f"{prefix}.search_status")
        if isinstance(search_status, str) and search_status.startswith(f"{SearchStatus.NO_LOCATION} ("):
            row[f"{prefix}.search_status"] = SearchStatus.NO_LOCATION
        _check_iris(row, prefix, address_id)
        iri = _clean_optional_str(row.get(f"{prefix}.iri"))
        address_insertions = []
        classification = row.get(f"{prefix}.classification")
        if iri is not None and f"{prefix}.classification" not in row:
            # as entity_linking.apply_outcome_to_row writes them for every linked address
            entity = lookup.entity(iri)
            classification = entity.classification if entity is not None else None
            address_insertions += [
                (f"{prefix}.classification", classification),
                (f"{prefix}.country", entity.country if entity is not None else None),
            ]
        if iri is not None and row.get(f"{prefix}.disambiguation_status") == DisambiguationStatus.DISAMBIGUATED_BY_COMMON_PARENT:
            linked_as = row.get(f"{prefix}.entity_type")
            common_parent_type = classification_name(classification)
            if common_parent_type != linked_as:
                entity_iri_column = f"{prefix}.{linked_as}.iri"
                if normalize_iri(_clean_optional_str(row.get(entity_iri_column))) == normalize_iri(iri):
                    logger.debug(
                        "Address %s: common parent %s is classified as %s (%s), not as the %s it was linked as; "
                        "leaving it out of the %s iri",
                        address_id, iri, common_parent_type, classification, linked_as, linked_as)
                    row[entity_iri_column] = None
                row[f"{prefix}.entity_type"] = common_parent_type
                retyped += 1
        entity_type = row.get(f"{prefix}.entity_type")
        is_camp_address = entity_type == CAMP_CLASSIFICATION_NAME
        # each iri resolved once per address, as entity_linking resolves the
        # address' from the metadata of its entity
        resolved: dict[tuple[str, bool], Optional[int]] = {}

        def resolve(entity_iri: str, is_camp: bool, type_name: str) -> Optional[int]:
            key = (normalize_iri(entity_iri), is_camp)
            if key not in resolved:
                resolved[key] = lookup.closest_geonames_id(entity_iri, is_camp, address_id, type_name)
            return resolved[key]

        # A camp/ghetto not in the geo duckdb itself gets the country of its
        # closest geonames entity, as in entity_linking._unsearched_entity_metadata
        camp_country = None
        country_column = f"{prefix}.country"
        country = row.get(country_column) if country_column in row else dict(address_insertions).get(country_column)
        if iri is not None and is_camp_address and _clean_optional_str(country) is None:
            camp_match = lookup.camps_by_iri.get(normalize_iri(iri))
            geonames_id = resolve(iri, True, entity_type)
            if camp_match is not None and geonames_id is not None:
                camp_country = resolve_camp_country(camp_match, geonames_id, lookup.geo_db_searcher, address_id)
            if camp_country is not None:
                if country_column in row:
                    row[country_column] = camp_country
                else:
                    address_insertions = [
                        (key, camp_country if key == country_column else value) for key, value in address_insertions]
        for name in ENTITY_IRI_TYPES:
            entity_iri_column = f"{prefix}.{name}.iri"
            entity_iri = _clean_optional_str(row.get(entity_iri_column))
            if entity_iri is not None:
                geonames_id = resolve(entity_iri, is_camp_address and name == CAMP_CLASSIFICATION_NAME, name)
                insertions.setdefault(entity_iri_column, []).append(
                    (f"{prefix}.{name}.closest_geonames_id", geonames_id))
                entity_country_column = f"{prefix}.{name}.country"
                if (
                    name == CAMP_CLASSIFICATION_NAME and camp_country is not None
                    and _clean_optional_str(row.get(entity_country_column)) is None
                ):
                    # written after the closest geonames id, as by entity_linking.apply_outcome_to_row
                    insertions[entity_iri_column].append((entity_country_column, camp_country))
        if iri is not None:
            address_insertions.append((f"{prefix}.closest_geonames_id", resolve(iri, is_camp_address, entity_type)))
            anchor = f"{prefix}.country" if f"{prefix}.country" in row else f"{prefix}.disambiguation_status"
            insertions.setdefault(anchor, []).extend(address_insertions)
    return _with_inserted(row, insertions), retyped, unlinked, relinked


def _discover_files(input_path: Path, output_dir: Path, file_pattern: str) -> list[tuple[Path, Path]]:
    """(input file, output file) pairs, mirroring their paths under output_dir (see entity_linking._discover_input_files)."""
    if input_path.is_dir():
        resolved_output_dir = output_dir.resolve()
        paths = sorted(
            path for path in input_path.rglob(file_pattern)
            if path.is_file() and not path.resolve().is_relative_to(resolved_output_dir))
        return [(path, output_dir / path.relative_to(input_path)) for path in paths]
    return [(input_path, output_dir / input_path.name)]


def _count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for line in f if line.strip())


def _iter_fixed_rows(path: Path, lookup: EntityLookup, counts: dict) -> Iterator[dict]:
    """The fixed rows of a file, looking the iris they need up in batches first."""
    iris = set()
    for row in _read_jsonl(path, log_invalid=False):
        iris |= _iris_of_row(row)
    lookup.prefetch(iris)
    for row in _read_jsonl(path, log_invalid=True):
        try:
            fixed, retyped, unlinked, relinked = fix_row(row, lookup)
            counts["retyped_addresses"] += retyped
            counts["unlinked_regional_term_addresses"] += unlinked
            counts["relinked_invalid_camp_addresses"] += relinked
        except Exception:
            logger.exception("Fixing the row of %s in %s raised an exception; writing it unchanged", _row_label(row), path)
            counts["unfixed_rows"] += 1
            fixed = row
        yield fixed


def main(argv=None):
    arg_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arg_parser.add_argument("input_path", type=str, help="Output directory (or file) of a previous run of entity_linking")
    arg_parser.add_argument("output_dir", type=str, help=f"Directory the fixed files are written to, along with {LOG_FILE_NAME}")
    arg_parser.add_argument("-P", "--file-pattern", type=str, default="*.jsonl")
    arg_parser.add_argument("--search-cache-db", type=str, default=":memory:")
    arg_parser.add_argument("--search-index-path", type=str, default=".geo_db_search_index/tantivy_index")
    arg_parser.add_argument("--geo-db-path", type=str, default="geo.duckdb")
    arg_parser.add_argument("--camps-reference", type=str, default=str(DEFAULT_CAMPS_REFERENCE_PATH))
    arg_parser.add_argument("--stats-interval", type=float, default=DEFAULT_STATS_INTERVAL_SECONDS,
                            help="Seconds between logs of the statistics of the rows fixed so far")
    args = arg_parser.parse_args(argv)

    input_path = Path(args.input_path)
    assert input_path.exists(), f"{input_path} does not exist"
    output_dir = Path(args.output_dir)
    assert not (input_path.is_dir() and input_path.resolve() == output_dir.resolve()), \
        "output_dir must differ from input_path; the files are not fixed in place"
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(output_dir / LOG_FILE_NAME, mode="a"), logging.StreamHandler()],
        force=True,
    )
    logger.info("Starting fix of entity linking outputs with arguments:\n%s", json.dumps(vars(args), indent=2))

    files = _discover_files(input_path, output_dir, args.file_pattern)
    pending = [(path, output_path) for path, output_path in files if not output_path.exists()]
    for path, output_path in files:
        if output_path.exists():
            logger.info("Skipping %s, already fixed into %s", path, output_path)
    total_rows = sum(_count_lines(path) for path, _ in pending)
    logger.info("Discovered %d files, %d of them with %d rows to fix", len(files), len(pending), total_rows)
    if not pending:
        logger.info("Nothing left to fix")
        return

    camp_matcher = build_camp_matcher(args.camps_reference)
    camps_by_iri: dict[str, CampMatch] = {}
    for camp_match in camp_matcher._index.values():
        camps_by_iri.setdefault(normalize_iri(camp_match.iri), camp_match)
    geo_db_searcher = build_geo_db_searcher(args.search_index_path, args.search_cache_db, args.geo_db_path)
    lookup = EntityLookup(
        geo_db_searcher, camps_by_iri, _camps_by_invalid_iri(camp_matcher, Path(args.camps_reference)))

    # Rows of the fixed files skipped above included
    stats = Stats()
    for _, output_path in files:
        if output_path.exists():
            for row in _read_jsonl(output_path, log_invalid=True):
                stats.observe_row(row)
    exception_rows = 0
    counts = {
        "retyped_addresses": 0, "unlinked_regional_term_addresses": 0, "relinked_invalid_camp_addresses": 0,
        "unfixed_rows": 0}
    try:
        with tqdm_logging_redirect(total=total_rows, desc="Fixing rows") as progress_bar:
            last_stats_time = time.monotonic()
            for path, output_path in pending:
                logger.info("Fixing %s into %s", path, output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                temporary_path = output_path.with_name(output_path.name + ".tmp")
                with temporary_path.open("w", encoding="utf-8") as out_f:
                    for output_row in _iter_fixed_rows(path, lookup, counts):
                        out_f.write(json.dumps(output_row, ensure_ascii=False) + "\n")
                        stats.observe_row(output_row)
                        if is_exception_row(output_row):
                            exception_rows += 1
                        progress_bar.update(1)
                        if time.monotonic() - last_stats_time >= args.stats_interval:
                            logger.info(
                                "Statistics so far (%d rows with exceptions in the fixed files):\n%s",
                                exception_rows, stats.summary(by_field=False, max_rows=PERIODIC_STATS_MAX_ROWS))
                            last_stats_time = time.monotonic()
                os.replace(temporary_path, output_path)
                logger.info("Finished fixing %s", path)
    finally:
        geo_db_searcher.finalize()
        logger.info(
            "Final statistics (%d rows with exceptions in the fixed files):\n%s",
            exception_rows, stats.summary(max_rows=FINAL_STATS_MAX_ROWS))
        logger.info(
            "Retyped %d addresses disambiguated by common parent; unlinked %d addresses linked to a regional term; "
            "relinked %d camp addresses linked to an invalid or town geonames iri; %d rows could not be fixed",
            counts["retyped_addresses"], counts["unlinked_regional_term_addresses"],
            counts["relinked_invalid_camp_addresses"], counts["unfixed_rows"])
    if exception_rows:
        logger.warning(
            "%d rows had exceptions when linked; run entity_linking again on the fixed output directory to retry them",
            exception_rows)
    logger.info("Fix of entity linking outputs complete")


if __name__ == "__main__":
    main()
