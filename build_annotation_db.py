"""
This script builds a duckdb with the two tables 
that should be added to the bzk annotation tool for reviewing the 
address links. It can be used on the output of entity_linking.py.

The duckdb will have the following two tables

addressLinksToReview:
    # the filename identifying the card this row corresponds to
    filename: string
    # the full name of the corresponding bzk field (eg. Victim Birth Place)
    field: string
    # the raw full address, as written on the card
    raw_address: string
    # the iri the address was linked to; null (as are the following
    # columns, up to ambiguous_iris) when the address was not linked
    iri: Optional[string]
    # the part of the address that was matched to this entity
    matched_part : string
    # the alternate name for this entity that matched part of the address
    alternate_name : string
    # the language of this alternate_name
    alternate_name_lang : Optional[string]
    # whether the alternate name is preferred
    is_alternate_name_preferred : Optional[string]
    # the iris of the candidates disambiguation could not choose between,
    # for an address left ambiguous (and so not linked), or linked to the
    # common parent of those candidates; null otherwise
    ambiguous_iris : Optional[list[string]]

geoData:
    # the iri of the linked (or candidate) entity
    iri: string
    # the closest geonames id corresponding to the iri
    closest_geonames_id : int

    # The default name for this entity
    # For wikidata entities, this should be the default label
    # For geonames entities, this should be the default name
    display_name : string

    # the display string for the entity's classification
    # for geonames entities, this is the same as classification id
    # for wikidata entities, this is the label for the corresponding 
    # class
    classification_display : string
    # the raw classification string
    # For geonames entities, this is FEATURE_CLASS.FEATURE_CODE (eg. P.PPL)
    # For wikidata entities, this is the class iri
    classification_id : string

    # iso code for the country corresponding to this entity
    country_code : string
    # url to the country on geonames
    country_url : string
    # Default label for the country on geonames
    country_name : string

    # Data regarding the admin 1 division
    # must all be set, unless the entity does not have an 
    # admin 1 division due to being a country
    #
    # admin code for level 1
    admin1_code : Optional[string]
    # url to the admin level 1 division on geonames
    admin1_url : Optional[string]
    # default label for the admin level 1 division on geonames
    admin1_name : Optional[string]

    # Similar logic goes for admin divisions 1 to 5
    admin2_code : Optional[string]
    admin2_url : Optional[string]
    admin2_name : Optional[string]
    admin3_code : Optional[string]
    admin3_url : Optional[string]
    admin3_name : Optional[string]
    admin4_code : Optional[string]
    admin4_url : Optional[string]
    admin4_name : Optional[string]
    admin5_code : Optional[string]
    admin5_url : Optional[string]
    admin5_name : Optional[string]

    # geodesic coordinates
    latitude : float
    longitude : float

    # population size
    population : int

    
The geoData table will be filled with all entities that are linked 
on the addressLinksToReview table, as well as the candidates listed in
its ambiguous_iris. All the data
can be retrieved from the local geo.duckdb.
Where a wikidata iri is not sufficient to fill all the values 
in the table, the closest geonames id will be used to attempt
to fill the remaining values.

The script will take an input file with a list of card ids to include
(newline separated), the directory where the output of 
entity_linking.py is found, and the filename to output the db.

If the output file already exists, the script fails without doing
anything.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Iterable, NamedTuple, Optional

import duckdb
import pandas as pd
from tqdm import tqdm

from modules.camp_search import DEFAULT_CAMPS_REFERENCE_PATH
from modules.entity_linking import (
    _FINEST_FIRST_ENTITY_TYPES, CAMP_CLASSIFICATION_NAME, FIELD_PREFIXES, DisambiguationStatus, _clean_optional_str,
    parse_field_entities, prefixes_in_row)
from modules.entity_linking_eval_metrics import normalize_iri
from modules.geo_db_search import _GEONAMES_IRI_REGEX, REGIONAL_TERM_IRI_PREFIX, geo_db_iri

logger = logging.getLogger("build_annotation_db")

# English labels in wikidata of the classes of the wikidata entities in the
# geo duckdb (see build_geonames_db.WIKIDATA_TARGET_CLASSES) and of the camps
# and ghettos in the camps reference. Camp classes missing here are displayed
# by the label of their higher class (see CampReference).
WIKIDATA_CLASS_LABELS = {
    "http://www.wikidata.org/entity/Q486972": "human settlement",
    "http://www.wikidata.org/entity/Q253019": "Ortsteil",
    "http://www.wikidata.org/entity/Q262166": "municipality in Germany",
    "http://www.wikidata.org/entity/Q82794": "region",
    "http://www.wikidata.org/entity/Q123705": "neighborhood",
    "http://www.wikidata.org/entity/Q2583015": "ghetto in Nazi-occupied Europe",
    "http://www.wikidata.org/entity/Q328468": "Nazi concentration camp",
    "http://www.wikidata.org/entity/Q153813": "extermination camp",
    "http://www.wikidata.org/entity/Q55118208": "internment Camp for Romani people",
    "http://www.wikidata.org/entity/Q6190055": "Jewish ghettos in German-occupied Poland",
    "http://www.wikidata.org/entity/Q15644358": "Arbeitslager",
    "http://www.wikidata.org/entity/Q678820": "Youth concentration camp",
}

# Languages of the camps reference label used as a camp's display name, in
# order of preference; failing all, its first label is used.
CAMP_LABEL_LANGUAGES = ("en", "de")

# Languages an alternate name is reported in, in order of preference, when
# the geo duckdb holds it in several (see fetch_alternate_names).
ALTERNATE_NAME_LANGUAGES = ("de", "en")

MAX_ADMIN_LEVEL = 5

ADDRESS_LINKS_TABLE = "addressLinksToReview"
GEO_DATA_TABLE = "geoData"

_CREATE_TABLES_SQL = f"""
CREATE TABLE "{ADDRESS_LINKS_TABLE}" (
    filename VARCHAR NOT NULL,
    field VARCHAR NOT NULL,
    raw_address VARCHAR NOT NULL,
    iri VARCHAR,
    matched_part VARCHAR,
    alternate_name VARCHAR,
    alternate_name_lang VARCHAR,
    is_alternate_name_preferred BOOLEAN,
    ambiguous_iris VARCHAR[]
);
CREATE TABLE "{GEO_DATA_TABLE}" (
    iri VARCHAR PRIMARY KEY,
    closest_geonames_id INTEGER,
    display_name VARCHAR,
    classification_display VARCHAR,
    classification_id VARCHAR,
    country_code VARCHAR,
    country_url VARCHAR,
    country_name VARCHAR,
    {", ".join(
        f"admin{level}_code VARCHAR, admin{level}_url VARCHAR, admin{level}_name VARCHAR"
        for level in range(1, MAX_ADMIN_LEVEL + 1))},
    latitude DOUBLE,
    longitude DOUBLE,
    population BIGINT
);
"""

# The "filename" of a jsonl row, read without parsing the whole row, so that
# the rows of cards not to include are skipped cheaply.
_FILENAME_PATTERN = re.compile(r'"filename":\s*"([^"\\]*)"')


def geonames_url(geonames_id: Optional[int]) -> Optional[str]:
    return f"https://www.geonames.org/{geonames_id}" if geonames_id is not None else None


def card_key(card_id: str) -> str:
    """Identifies a card both by its filename (e.g. "1939_01_31_6_0.jpg") and by the filename's stem."""
    return Path(card_id.strip()).stem


def field_display_name(prefix: str) -> str:
    """The full name of the BZK field of a column prefix, e.g. "Victim Birth Place" for "vbp"."""
    return re.sub(r"(?<!^)(?=[A-Z])", " ", FIELD_PREFIXES[prefix].value)


def read_card_keys(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8") as f:
        return {card_key(line) for line in f if line.strip()}


class AddressLink(NamedTuple):
    filename: str
    field: str
    raw_address: str
    # normalized (see normalize_iri); None when the address is not linked
    iri: Optional[str]
    matched_part: Optional[str]
    alternate_name: Optional[str]
    # As written in the linking output, which older versions of
    # entity_linking did not write; see geo_data_row.
    closest_geonames_id: Optional[int]
    # normalized; see ambiguous_iris
    ambiguous_iris: Optional[tuple[str, ...]]


def ambiguous_iris(row: dict, prefix: str) -> Optional[tuple[str, ...]]:
    """
    The candidates disambiguation could not choose between ("{prefix}.ambiguous_iris"),
    of an address left ambiguous or linked to their common parent (see
    Disambiguator._link_to_common_parent); None for any other address.
    """
    if row.get(f"{prefix}.disambiguation_status") not in (
            DisambiguationStatus.AMBIGUOUS, DisambiguationStatus.DISAMBIGUATED_BY_COMMON_PARENT):
        return None
    return tuple(normalize_iri(iri) for iri in row.get(f"{prefix}.ambiguous_iris") or ())


def address_link(row: dict, prefix: str) -> Optional[AddressLink]:
    """
    The link of an address field of a row, to the iri the address is linked
    to ("{prefix}.iri"), with the text and alternate name of the finest
    entity linked to that same iri, but for the common parent of tied
    candidates (see Disambiguator._link_to_common_parent), which no part of
    the address matched. An address that is not linked (e.g. an ambiguous
    one, whose entity columns are those of the first candidate) gets a link
    with no iri, to show it was not linked; an empty one, none.
    """
    raw_address = _clean_optional_str(row.get(f"{prefix}.raw"))
    if raw_address is None:
        return None
    filename = row.get("filename", row.get("card_id"))
    field = field_display_name(prefix)
    candidate_iris = ambiguous_iris(row, prefix)
    address_iri = normalize_iri(_clean_optional_str(row.get(f"{prefix}.iri")))
    # older versions of entity_linking wrote the synthetic iris of regional terms
    if address_iri is None or address_iri.startswith(REGIONAL_TERM_IRI_PREFIX):
        return AddressLink(
            filename=filename, field=field, raw_address=raw_address, iri=None, matched_part=None, alternate_name=None,
            closest_geonames_id=None, ambiguous_iris=candidate_iris)
    if row.get(f"{prefix}.disambiguation_status") == DisambiguationStatus.DISAMBIGUATED_BY_COMMON_PARENT:
        return AddressLink(
            filename=filename, field=field, raw_address=raw_address, iri=address_iri, matched_part=None, alternate_name=None,
            closest_geonames_id=_optional_int(row.get(f"{prefix}.closest_geonames_id")), ambiguous_iris=candidate_iris)
    # The output keeps one iri per entity type, that of the last entity of
    # that type (see entity_linking.apply_outcome_to_row); so is the text kept here.
    matched_parts = {
        entity.entity_type.name: entity.raw_text for entity in parse_field_entities(row, prefix).entities}
    linked_entity_type = next(
        (
            entity_type
            for entity_type in [CAMP_CLASSIFICATION_NAME, *(entity_type.name for entity_type in _FINEST_FIRST_ENTITY_TYPES)]
            if normalize_iri(_clean_optional_str(row.get(f"{prefix}.{entity_type}.iri"))) == address_iri
        ),
        None)
    # Camps are matched against the whole address (or its city, when that
    # fails, see camp_search.CampReferenceMatcher.match)
    matched_part = matched_parts.get(linked_entity_type, raw_address)
    entity_prefix = f"{prefix}.{linked_entity_type}"
    return AddressLink(
        filename=filename,
        field=field,
        raw_address=raw_address,
        iri=address_iri,
        matched_part=matched_part,
        alternate_name=_clean_optional_str(row.get(f"{entity_prefix}.match_matched_name")),
        closest_geonames_id=_optional_int(_first_known(
            row.get(f"{prefix}.closest_geonames_id"), row.get(f"{entity_prefix}.closest_geonames_id"))),
        ambiguous_iris=candidate_iris,
    )


def _optional_int(value) -> Optional[int]:
    value = _clean_optional_str(value)
    return int(value) if value is not None else None


# The card keys to include, in a worker process (see _initialize_worker)
_card_keys: frozenset[str] = frozenset()


def _initialize_worker(card_keys: frozenset[str], log_level: int) -> None:
    global _card_keys
    _card_keys = card_keys
    logging.basicConfig(level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")


def _file_links(path: Path) -> tuple[list[AddressLink], set[str]]:
    """The links of the rows of a linking output file of included cards, and the keys of those cards."""
    links = []
    found_keys = set()
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            filename_match = _FILENAME_PATTERN.search(line)
            if filename_match is not None and card_key(filename_match.group(1)) not in _card_keys:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                logger.error("Skipping invalid json at line %d of %s: %s", line_number, path, e)
                continue
            key = card_key(str(row.get("filename", row.get("card_id"))))
            if key not in _card_keys:
                continue
            found_keys.add(key)
            for prefix in prefixes_in_row(row):
                link = address_link(row, prefix)
                if link is not None:
                    links.append(link)
    return links, found_keys


def collect_links(
    linking_output_dir: Path, file_pattern: str, card_keys: set[str], num_workers: int
) -> list[AddressLink]:
    """The links of the included cards in every linking output file, read in parallel."""
    paths = sorted(path for path in linking_output_dir.rglob(file_pattern) if path.is_file())
    logger.info("Reading %d linking output files in %s", len(paths), linking_output_dir)
    links: set[AddressLink] = set()
    found_keys = set()
    with ProcessPoolExecutor(
        num_workers, initializer=_initialize_worker, initargs=(frozenset(card_keys), logger.getEffectiveLevel())
    ) as executor:
        for file_links, file_keys in tqdm(executor.map(_file_links, paths), total=len(paths), desc="Reading files"):
            links.update(file_links)
            found_keys |= file_keys
    missing_keys = card_keys - found_keys
    if missing_keys:
        logger.warning(
            "%d of the %d card ids are in no linking output file, e.g. %s",
            len(missing_keys), len(card_keys), sorted(missing_keys)[:10])
    return sorted(links, key=lambda link: (link.filename, link.field, link.iri or "", link.matched_part or ""))


class CampReference(NamedTuple):
    label: str
    classification: Optional[str]
    higher_classification: Optional[str]
    closest_geonames_id: Optional[int]
    latitude: Optional[float]
    longitude: Optional[float]

    @property
    def classification_display(self) -> Optional[str]:
        return WIKIDATA_CLASS_LABELS.get(self.classification, WIKIDATA_CLASS_LABELS.get(self.higher_classification))


def load_camps_reference(path: Path) -> dict[str, CampReference]:
    """The camps and ghettos of the camps reference, keyed by normalized wikidata iri."""
    camps = {}
    for place, group in pd.read_csv(path, dtype=str).groupby("place"):
        labels = dict(zip(group["labelLang"], group["label"]))
        label = next((labels[lang] for lang in CAMP_LABEL_LANGUAGES if lang in labels), group["label"].iloc[0])
        closest_ids = group["closest_geonames_id"].dropna()
        # the coordinates of the camp itself in wikidata; one pair per camp
        coordinates = group[["latitude", "longitude"]].dropna()
        camps[normalize_iri(place)] = CampReference(
            label=label,
            classification=_clean_optional_str(group["class"].iloc[0]),
            higher_classification=_clean_optional_str(group["higherClass"].iloc[0]),
            closest_geonames_id=int(closest_ids.iloc[0]) if len(closest_ids) > 0 else None,
            latitude=float(coordinates["latitude"].iloc[0]) if len(coordinates) > 0 else None,
            longitude=float(coordinates["longitude"].iloc[0]) if len(coordinates) > 0 else None,
        )
    return camps


def _fetch_dicts(connection: duckdb.DuckDBPyConnection, query: str, parameters=None) -> list[dict]:
    rows = connection.execute(query, parameters).fetchall()
    columns = [description[0] for description in connection.description]
    return [dict(zip(columns, row)) for row in rows]


def fetch_entities(connection: duckdb.DuckDBPyConnection, iris: Iterable[str]) -> dict[str, dict]:
    """
    What geoData needs of the entities of the given iris in the geo duckdb,
    keyed by iri as the geo duckdb stores it (see geo_db_iri). The country is
    that of geo_db.geographical_entities_with_countries, without that view
    leaving out the entities with no country.
    """
    rows = _fetch_dicts(
        connection,
        """
        SELECT
            e.iri, e.name, e.classification, e.coordinates.latitude AS latitude,
            e.coordinates.longitude AS longitude, e.population, e.closest_geonames_id, e.admin_codes,
            CASE WHEN h.iri IS NOT NULL THEN h.iso_code ELSE c.iso_code END AS country_code,
            CASE WHEN h.iri IS NOT NULL THEN h.country_name ELSE c.country_name END AS country_name,
            CASE WHEN h.iri IS NOT NULL THEN h.geonames_id ELSE c.geonames_id END AS country_geonames_id
        FROM (
            SELECT * FROM geo.geographical_entities WHERE iri IN (SELECT unnest(?))
        ) e
            LEFT JOIN geo.country_data c ON e.iso_country_code = c.iso_code
            LEFT JOIN geo.historical_country_data h ON e.iri = h.iri
        """,
        [sorted({geo_db_iri(iri) for iri in iris})])
    return {row["iri"]: row for row in rows}


def admin_branch_keys(entity: dict) -> dict[int, str]:
    """
    The key of each admin division the entity lies in, by admin level, as
    fetch_admin_divisions matches it: "{country code}|{admin1 code}|...|{adminN code}".
    Codes of only zeros (e.g. "00" for a country's admin1 code) stand for no
    division at their level, as in build_geonames_db._CREATE_ADMIN_DIVISIONS_SQL.
    """
    admin_codes = entity["admin_codes"] or {}
    codes = [_clean_optional_str(admin_codes.get(f"admin{level}_code")) or "" for level in range(1, MAX_ADMIN_LEVEL + 1)]
    country_code = entity["country_code"] or ""
    return {
        level: "|".join([country_code, *codes[:level]])
        for level in range(1, MAX_ADMIN_LEVEL + 1)
        if codes[level - 1].lstrip("0") != ""
    }


def fetch_admin_divisions(connection: duckdb.DuckDBPyConnection, branch_keys: Iterable[str]) -> dict[str, dict]:
    """
    The name and geonames id of the admin division of each branch key (see
    admin_branch_keys): its ADM{N} entity (ADM{N}H only lacking one, then by
    population), as in build_geonames_db._CREATE_ADMIN_DIVISIONS_SQL, but by
    its default name on geonames, and also where some of its higher admin
    codes are empty (e.g. "00"), which admin_divisions leaves out.
    """
    rows = _fetch_dicts(
        connection,
        """
        WITH divisions AS (
            SELECT
                iri, name, geonames_id, classification, population,
                array_to_string(list_prepend(
                    coalesce(iso_country_code, ''),
                    list_transform(
                        [admin_codes.admin1_code, admin_codes.admin2_code, admin_codes.admin3_code,
                         admin_codes.admin4_code, admin_codes.admin5_code][1:CAST(substr(classification, 6, 1) AS INTEGER)],
                        c -> coalesce(c, ''))
                ), '|') AS branch_key
            FROM geo.geographical_entities
            WHERE classification IN ('A.ADM1', 'A.ADM1H', 'A.ADM2', 'A.ADM2H', 'A.ADM3', 'A.ADM3H',
                                     'A.ADM4', 'A.ADM4H', 'A.ADM5', 'A.ADM5H')
        )
        SELECT branch_key, name, geonames_id
        FROM divisions
        WHERE branch_key IN (SELECT unnest(?))
        QUALIFY row_number() OVER (
            PARTITION BY branch_key ORDER BY classification LIKE '%H' ASC, population DESC NULLS LAST, iri
        ) = 1
        """,
        [sorted(set(branch_keys))])
    return {row["branch_key"]: row for row in rows}


def fetch_alternate_names(connection: duckdb.DuckDBPyConnection, links: list[AddressLink]) -> dict[tuple[str, str], dict]:
    """
    The language and preference of each alternate name of the links, keyed
    by (iri as the geo duckdb stores it, name). A name the geo duckdb holds
    in several languages is taken in the first of ALTERNATE_NAME_LANGUAGES
    it is in, or else in one it is preferred in, if any.
    """
    names = sorted({
        (geo_db_iri(link.iri), link.alternate_name) for link in links
        if link.iri is not None and link.alternate_name is not None})
    if not names:
        return {}
    connection.register("link_names", pd.DataFrame(names, columns=["iri", "name"], dtype=object))
    try:
        rows = _fetch_dicts(
            connection,
            """
            SELECT n.iri, n.name, nullif(n.isolanguage, '') AS isolanguage, n.is_preferred_name
            FROM geo.geographical_names n
                JOIN link_names USING (iri, name)
            QUALIFY row_number() OVER (
                PARTITION BY n.iri, n.name
                ORDER BY list_position(?, n.isolanguage) ASC NULLS LAST, n.is_preferred_name DESC NULLS LAST, n.name_id
            ) = 1
            """,
            [list(ALTERNATE_NAME_LANGUAGES)])
    finally:
        connection.unregister("link_names")
    return {(row["iri"], row["name"]): row for row in rows}


def _closest_geonames_id(
    iri: str, output_id: Optional[int], entity: Optional[dict], camp: Optional[CampReference]
) -> Optional[int]:
    """
    As the linking output gives it, or else as entity_linking.closest_geonames_id
    or entity_linking.resolve_camp_closest_geonames_id would.
    """
    if output_id is not None:
        return output_id
    if entity is not None and entity["closest_geonames_id"] is not None:
        return int(entity["closest_geonames_id"])
    geonames_match = _GEONAMES_IRI_REGEX.match(iri)
    if geonames_match is not None:
        return int(geonames_match.group(1))
    if camp is not None:
        if camp.closest_geonames_id is None:
            logger.warning(
                "Entity with iri %r matches a camp which has no geonames id",
                iri
            )
        return camp.closest_geonames_id
    else:
        logger.warning(
            "Entity with iri %r has no geonames id",
            iri
        )
        return None


def _first_known(*values):
    return next((value for value in values if value is not None), None)


def geo_data_row(
    iri: str,
    closest_geonames_id: Optional[int],
    entity: Optional[dict],
    closest_entity: Optional[dict],
    camp: Optional[CampReference],
    admin_divisions: dict[str, dict],
) -> dict:
    """
    The geoData row of a linked iri, from its entity in the geo duckdb and,
    where that is missing (e.g. a camp only in wikidata) or lacks a value
    (e.g. the coordinates of a wikidata entity), the camps reference and the
    entity of its closest geonames id. The country and admin divisions come
    together from whichever of the two has a country. The population of a
    wikidata entity is never taken from its closest geonames entity, which
    is a broader place (e.g. the municipality of an Ortsteil), so it is left
    unknown when wikidata gives none.
    """
    is_wikidata = "wikidata.org/" in iri
    classification_id = _first_known(
        entity and entity["classification"], camp and camp.classification,
        closest_entity and closest_entity["classification"])
    if camp is not None and classification_id == camp.classification:
        classification_display = camp.classification_display
    elif is_wikidata and classification_id == (entity and entity["classification"]):
        classification_display = WIKIDATA_CLASS_LABELS.get(classification_id, classification_id)
    else:
        classification_display = classification_id
    location = entity if entity is not None and entity["country_code"] is not None else closest_entity
    row = {
        "iri": iri,
        "closest_geonames_id": closest_geonames_id,
        "display_name": _first_known(
            entity and entity["name"], camp and camp.label, closest_entity and closest_entity["name"]),
        "classification_display": classification_display,
        "classification_id": classification_id,
        "country_code": location and _clean_optional_str(location["country_code"]),
        "country_url": geonames_url(location and location["country_geonames_id"]),
        "country_name": location and location["country_name"],
    }
    branch_keys = admin_branch_keys(location) if location is not None else {}
    for level in range(1, MAX_ADMIN_LEVEL + 1):
        branch_key = branch_keys.get(level)
        division = admin_divisions.get(branch_key) if branch_key is not None else None
        row[f"admin{level}_code"] = branch_key.rsplit("|", 1)[1] if branch_key is not None else None
        row[f"admin{level}_url"] = geonames_url(division and division["geonames_id"])
        row[f"admin{level}_name"] = division and division["name"]
    # taken as a pair, so that a camp missing from the geo duckdb gets its own
    # coordinates rather than those of its closest geonames entity (its town)
    coordinate_sources = (
        entity and (entity["latitude"], entity["longitude"]),
        camp and (camp.latitude, camp.longitude),
        closest_entity and (closest_entity["latitude"], closest_entity["longitude"]),
    )
    row["latitude"], row["longitude"] = next(
        (coordinates for coordinates in coordinate_sources if coordinates and None not in coordinates), (None, None))
    row["population"] = entity and entity["population"]
    if not is_wikidata and row["population"] is None:
        row["population"] = closest_entity and closest_entity["population"]
    return row


def build_geo_data(
    connection: duckdb.DuckDBPyConnection, links: list[AddressLink], camps: dict[str, CampReference]
) -> list[dict]:
    """The geoData rows of every iri linked in `links`, and of every candidate in their ambiguous_iris."""
    output_ids = {}
    for link in links:
        if link.iri is not None and output_ids.get(link.iri) is None:
            output_ids[link.iri] = link.closest_geonames_id
    for link in links:
        for iri in link.ambiguous_iris or ():
            # the output gives no closest geonames id for a candidate
            output_ids.setdefault(iri, None)
    entities = fetch_entities(connection, output_ids)
    closest_ids = {}
    for iri, output_id in output_ids.items():
        entity = entities.get(geo_db_iri(iri))
        closest_ids[iri] = _closest_geonames_id(iri, output_id, entity, camps.get(iri))
        if entity is None and iri not in camps:
            logger.warning("Linked iri %s is neither in the geo duckdb nor in the camps reference", iri)
    closest_iris = {f"https://sws.geonames.org/{geonames_id}" for geonames_id in closest_ids.values() if geonames_id is not None}
    entities.update(fetch_entities(connection, closest_iris - entities.keys()))
    branch_keys = {
        branch_key
        for entity in entities.values() if entity["country_code"] is not None
        for branch_key in admin_branch_keys(entity).values()
    }
    admin_divisions = fetch_admin_divisions(connection, branch_keys)
    rows = []
    for iri, closest_id in closest_ids.items():
        entity = entities.get(geo_db_iri(iri))
        closest_entity = entities.get(f"https://sws.geonames.org/{closest_id}") if closest_id is not None else None
        rows.append(geo_data_row(iri, closest_id, entity, closest_entity, camps.get(iri), admin_divisions))
    return rows


def address_link_rows(connection: duckdb.DuckDBPyConnection, links: list[AddressLink]) -> list[dict]:
    """The addressLinksToReview rows of `links`."""
    alternate_names = fetch_alternate_names(connection, links)
    rows = []
    for link in links:
        name = alternate_names.get((geo_db_iri(link.iri), link.alternate_name), {}) if link.iri is not None else {}
        rows.append({
            "filename": link.filename,
            "field": link.field,
            "raw_address": link.raw_address,
            "iri": link.iri,
            "matched_part": link.matched_part,
            "alternate_name": link.alternate_name,
            "alternate_name_lang": name.get("isolanguage"),
            "is_alternate_name_preferred": name.get("is_preferred_name"),
            "ambiguous_iris": list(link.ambiguous_iris) if link.ambiguous_iris is not None else None,
        })
    return rows


def _log_missing_values(table: str, rows: list[dict], columns: Iterable[str]) -> None:
    for column in columns:
        missing = sum(row[column] is None for row in rows)
        if missing:
            logger.warning("%s: %d of %d rows have no %s", table, missing, len(rows), column)


def write_db(output_path: Path, address_links: list[dict], geo_data: list[dict]) -> None:
    """
    Writes both tables into a new duckdb at `output_path`, through a
    temporary file so that a failed run leaves nothing there.
    """
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    temporary_path.unlink(missing_ok=True)
    try:
        with duckdb.connect(str(temporary_path)) as connection:
            connection.execute(_CREATE_TABLES_SQL)
            for table, rows in ((ADDRESS_LINKS_TABLE, address_links), (GEO_DATA_TABLE, geo_data)):
                if not rows:
                    continue
                connection.register("new_rows", pd.DataFrame(rows, dtype=object))
                connection.execute(f'INSERT INTO "{table}" BY NAME SELECT * FROM new_rows')
                connection.unregister("new_rows")
        os.replace(temporary_path, output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def main(argv=None):
    arg_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arg_parser.add_argument(
        "card_ids", type=str,
        help="File with the ids of the cards to include, one per line: their filenames, with or without extension")
    arg_parser.add_argument("linking_output_dir", type=str, help="Output directory of entity_linking.py")
    arg_parser.add_argument("output_db", type=str, help="The duckdb to create; must not exist")
    arg_parser.add_argument("-P", "--file-pattern", type=str, default="*.jsonl",
                            help="Pattern of the linking output files, searched recursively")
    arg_parser.add_argument("--geo-db-path", type=str, default="geo.duckdb")
    arg_parser.add_argument("--camps-reference", type=str, default=str(DEFAULT_CAMPS_REFERENCE_PATH))
    arg_parser.add_argument("--num-workers", type=int, default=os.cpu_count())
    args = arg_parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    output_path = Path(args.output_db)
    if output_path.exists():
        logger.error("%s already exists", output_path)
        sys.exit(1)
    linking_output_dir = Path(args.linking_output_dir)
    assert linking_output_dir.is_dir(), f"{linking_output_dir} is not a directory"

    card_keys = read_card_keys(Path(args.card_ids))
    logger.info("Including %d cards", len(card_keys))
    links = collect_links(linking_output_dir, args.file_pattern, card_keys, args.num_workers)
    linked_iris = {link.iri for link in links if link.iri is not None}
    logger.info(
        "Found %d addresses, %d of them not linked, and the rest linked to %d distinct iris",
        len(links), sum(link.iri is None for link in links), len(linked_iris))

    camps = load_camps_reference(Path(args.camps_reference))
    with duckdb.connect() as connection:
        connection.execute(f"ATTACH DATABASE '{args.geo_db_path}' AS geo (READ_ONLY)")
        address_links = address_link_rows(connection, links)
        geo_data = build_geo_data(connection, links, camps)

    _log_missing_values(
        ADDRESS_LINKS_TABLE, [row for row in address_links if row["iri"] is not None],
        ["matched_part", "alternate_name", "alternate_name_lang"])
    _log_missing_values(GEO_DATA_TABLE, geo_data, [
        "closest_geonames_id", "display_name", "classification_id", "country_code", "admin1_name",
        "latitude", "population"])
    write_db(output_path, address_links, geo_data)
    logger.info(
        "Wrote %d address links and %d entities to %s", len(address_links), len(geo_data), output_path)


if __name__ == "__main__":
    main()