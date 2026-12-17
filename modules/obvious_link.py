"""
Checks whether an address link is "obvious", i.e. certain enough to be trusted
without further review (see is_obvious_link).
"""

import csv
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Mapping, Optional
import unicodedata

from modules.abbrev_list_expander import expand_abbreviations
from modules.camp_search import _TERM_PATTERNS
from modules.geo_db_search import (
    GeoDBSearch, IndexSearchResult, _remove_stop_words, ascii_normalize, geo_db_iri, geodesic_distance_km,
    levenshtein, normalized_search_strings)
from modules.geo_disambiguation import (
    _admin_code_level, _admin_codes_match_up_to_parent, _is_admin_division, _is_populated_place)
from modules.pipeline.geographical_entity import GeographicalEntity, GeographicalEntityType
from modules.pipeline.linked_data import LinkedAddress, LinkedEntity, RawEntity
from modules.pipeline.storage.encoding_util import decode_from_dict

if TYPE_CHECKING:
    # only for annotations, so that entity_linking can import this module
    from modules.entity_linking import LinkingOutcome

# Maps each word (or name) considered unambiguous, despite other places
# sharing it, to the iri of the place it stands for
UNAMBIGUOUS_PLACES_PATH = Path(__file__).parents[1] / "reference_data" / "unambiguous_places.csv"

# Words with fewer letters must match exactly
MIN_LETTERS_FOR_EDIT = 6
MAX_EDITS_PER_WORD = 1
MAX_NEIGHBORHOOD_DISTANCE = 2
# Fuzzy matches this close to each other are the same place, listed twice
SAME_PLACE_MAX_DISTANCE_KM = 1

# LinkingOutcome.entity_type of an address linked to a camp or ghetto
CAMP_ENTITY_TYPE = "Camp"
# Unknown is what parsing leaves single word addresses as, mostly cities
_CITY_ENTITY_TYPES = (GeographicalEntityType.City, GeographicalEntityType.Unknown)

# Largest edit distance the search index supports for a whole name
_MAX_INDEX_EDIT_DISTANCE = 2
# Names retrieved by each phase of the search for other fuzzy matches
_FUZZY_MATCH_SEARCH_LIMIT = 200


def is_obvious_link(outcome: "LinkingOutcome", geo_db_searcher: GeoDBSearch) -> bool:
    """
    Whether the link of an address, as returned by entity_linking.link_field
    (with keep_address=True), is obvious: its names match almost to the
    letter, they account for every word of the address, and the place is
    either the only one they could refer to or one manually listed as
    unambiguous.

    An address linked without a search (a camp or ghetto, or a place already
    linked during parsing) can only be obvious through the manual list.
    """
    if outcome.iri is None:
        return False
    return (
        has_low_edit_distance(outcome)
        and is_every_word_accounted_for(outcome, geo_db_searcher)
        and (is_listed_as_unambiguous(outcome) or is_only_fuzzy_match(outcome, geo_db_searcher))
    )


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def has_low_edit_distance(outcome: "LinkingOutcome") -> bool:
    """Whether every entity of the address fuzzily matches the name it was linked by (see is_fuzzy_match)."""
    link = outcome.address.linked_to
    if link is None:
        # Linked without a search, so there is no matched name to compare:
        # is_listed_as_unambiguous compares the listed one instead
        return True
    return all(
        # linked by iri rather than by name (e.g. "USA"), so there is no name to compare
        entity.linked_to.search_phase == "pre_linked"
        or is_fuzzy_match(entity.linked_to.nfc_query, entity.linked_to.nfc_alt_name)
        for entity in link.entities
    )


def is_every_word_accounted_for(outcome: "LinkingOutcome", geo_db_searcher: GeoDBSearch) -> bool:
    """
    Whether every word of the address is a stop word or part of its matched
    city (or camp) or country. The camp/ghetto terms of an address linked to
    one (e.g. "KZ Auschwitz") are part of its match.
    """
    address = outcome.address
    if address.linked_to is not None:
        matched_texts = [
            entity.raw_text for entity in address.linked_to.entities if _is_city(entity) or _is_country(_place(entity))]
    else:
        matched_texts = [
            _unsearched_place_text(outcome),
            *(entity.raw_text for entity in address.entities if _is_unsearched_country(entity, geo_db_searcher))]
    accounted_words = {word for text in matched_texts for word in _words(text)}
    return all(word in accounted_words for word in _words(_address_text(outcome)))


def is_listed_as_unambiguous(outcome: "LinkingOutcome") -> bool:
    """Whether the linked place fuzzily matches its own entry in the list of unambiguous places."""
    link = outcome.address.linked_to
    if link is not None:
        name = link.finest_grain_entity.linked_to.nfc_query
    else:
        name, _ = expand_abbreviations(_unsearched_place_text(outcome))
    return geo_db_iri(outcome.iri) in _listed_iris(name)


def is_only_fuzzy_match(outcome: "LinkingOutcome", geo_db_searcher: GeoDBSearch) -> bool:
    """
    Whether the linked place is the only fuzzy match of its name within
    MAX_NEIGHBORHOOD_DISTANCE of the country listed in the address, or
    worldwide if none is listed. Always False for a place linked without a search.
    """
    link = outcome.address.linked_to
    if link is None:
        return False
    listed_countries = _listed_country_codes(link)
    search_countries = (
        countries_within_neighborhood(
            listed_countries, MAX_NEIGHBORHOOD_DISTANCE, geo_db_searcher.neighboring_countries)
        if listed_countries else None
    )
    linked_place = _place(link.finest_grain_entity)
    matches = _find_fuzzy_matches(
        link.finest_grain_entity.raw_text, linked_place, search_countries, geo_db_searcher)
    return len(matches) > 0 and all(_is_same_place(linked_place, match) for match in matches)


# ---------------------------------------------------------------------------
# Addresses linked without a search
# ---------------------------------------------------------------------------

def _address_text(outcome: "LinkingOutcome") -> str:
    """The full address, without its camp/ghetto terms if linked to a camp or ghetto."""
    text = outcome.address.full_address or ""
    return _without_camp_terms(text) if outcome.entity_type == CAMP_ENTITY_TYPE else text


def _unsearched_place_text(outcome: "LinkingOutcome") -> str:
    """
    The text naming the place an address was linked to without a search: that
    of the entity parsing linked, or else of the city. The whole address if
    parsing found neither (e.g. "KZ Auschwitz"), without camp/ghetto terms.
    """
    linked_iri = geo_db_iri(outcome.iri)
    entities = outcome.address.entities
    for entity in entities:
        if entity.pre_linked_iri is not None and geo_db_iri(entity.pre_linked_iri) == linked_iri:
            return entity.raw_text
    for entity in entities:
        if entity.entity_type in _CITY_ENTITY_TYPES:
            return _without_camp_terms(entity.raw_text)
    return _address_text(outcome)


def _is_unsearched_country(entity: RawEntity, geo_db_searcher: GeoDBSearch) -> bool:
    """
    Whether an entity which was not searched for names a country, going by the
    iri it was given during parsing or by the list of unambiguous places.
    """
    if entity.entity_type not in (GeographicalEntityType.Country, GeographicalEntityType.AboveCity):
        return False
    iris = {entity.pre_linked_iri} if entity.pre_linked_iri is not None else _listed_iris(entity.raw_text)
    places = [geo_db_searcher.entity_by_iri(iri) for iri in iris]
    return any(place is not None and _is_country(place) for place in places)


def _without_camp_terms(text: str) -> str:
    for pattern in _TERM_PATTERNS.values():
        text = pattern.sub(" ", text)
    return text


# ---------------------------------------------------------------------------
# Fuzzy matching
# ---------------------------------------------------------------------------

def is_fuzzy_match(query: str, name: str) -> bool:
    """
    Whether two names are equal word by word, allowing MAX_EDITS_PER_WORD
    edits in the words of the query with at least MIN_LETTERS_FOR_EDIT
    letters. Case, diacritics, punctuation and stop words are ignored.
    """
    max_edits = [_max_edits(word) for word in _words(query)]
    return any(
        _are_words_within(max_edits, query_form.split(), name_form.split())
        for query_form in _normalized_forms(query)
        for name_form in _normalized_forms(name)
    )


def _max_edits(word: str) -> int:
    return MAX_EDITS_PER_WORD if sum(c.isalpha() for c in word) >= MIN_LETTERS_FOR_EDIT else 0


def _are_words_within(max_edits: list[int], query_words: list[str], name_words: list[str]) -> bool:
    return len(max_edits) == len(query_words) == len(name_words) and all(
        levenshtein(query_word, name_word, max_distance=limit) <= limit
        for limit, query_word, name_word in zip(max_edits, query_words, name_words)
    )


def _normalized_forms(text: str) -> list[str]:
    """The text without stop words, normalized with and without the german rules for umlauts."""
    return normalized_search_strings(_remove_stop_words(unicodedata.normalize("NFC", text)))


def _words(text: str) -> list[str]:
    """The normalized words of a text, without stop words."""
    return ascii_normalize(_remove_stop_words(unicodedata.normalize("NFC", text))).split()


def _find_fuzzy_matches(
    query: str, linked_place: GeographicalEntity, country_codes: Optional[set[str]], geo_db_searcher: GeoDBSearch,
) -> list[GeographicalEntity]:
    """
    The places with a name fuzzily matching the query (see is_fuzzy_match),
    only in the given countries if any. Stops at the first phase of the
    search to find a place other than the linked one.
    """
    found: list[GeographicalEntity] = []
    query, _ = expand_abbreviations(query)

    def collect(result: IndexSearchResult) -> bool:
        for match in result.matches:
            if not is_fuzzy_match(result.nfc_query, match.nfc_name):
                continue
            place = decode_from_dict(match.retrieved_data["entity"], GeographicalEntity)
            # a name is retrieved along with every place sharing it, in any country
            if country_codes is None or not country_codes.isdisjoint(place.all_country_iso_codes):
                found.append(place)
        return any(not _is_same_place(linked_place, place) for place in found)

    geo_db_searcher.search_index.search(
        query,
        distance_threshold=min(_MAX_INDEX_EDIT_DISTANCE, sum(_max_edits(word) for word in _words(query))),
        similarity_threshold=0.0,
        callback=collect,
        limit=_FUZZY_MATCH_SEARCH_LIMIT,
        country_codes=country_codes,
        strict_country_filtering=True,
    )
    return found


def _is_same_place(a: GeographicalEntity, b: GeographicalEntity) -> bool:
    """
    Whether two entities stand for the same place, and so are not distinct
    matches: geonames often lists a town both as a populated place and as the
    municipality or district containing it, and the geo duckdb holds some
    places from both geonames and wikidata.
    """
    return (
        a.iri == b.iri
        or _is_district_around(a, b) or _is_district_around(b, a)
        or _are_at_same_location(a, b)
    )


def _are_at_same_location(a: GeographicalEntity, b: GeographicalEntity) -> bool:
    return (
        a.coordinates is not None and b.coordinates is not None
        and geodesic_distance_km(a.coordinates, b.coordinates) <= SAME_PLACE_MAX_DISTANCE_KM
    )


def _is_district_around(district: GeographicalEntity, place: GeographicalEntity) -> bool:
    """Whether the first entity is an admin division below the state level which contains the second."""
    return (
        _is_admin_division(district)
        and _admin_code_level(district) >= 2
        and not set(district.all_country_iso_codes).isdisjoint(place.all_country_iso_codes)
        and _admin_codes_match_up_to_parent(district, place)
    )


# ---------------------------------------------------------------------------
# Countries
# ---------------------------------------------------------------------------

def countries_within_neighborhood(
    country_codes: Iterable[str], max_distance: int, neighboring_countries: Mapping[str, Iterable[str]],
) -> set[str]:
    """
    The countries within a neighborhood distance of any of the given ones
    (included, at distance 0): the minimum number of land borders to cross to
    travel between two countries, infinite for those not connected by land.
    """
    reached = set(country_codes)
    frontier = reached
    for _ in range(max_distance):
        frontier = {neighbor for code in frontier for neighbor in neighboring_countries.get(code, ())} - reached
        reached |= frontier
    return reached


def _listed_country_codes(link: LinkedAddress) -> set[str]:
    """
    The countries named in the address; for a historical country (e.g.
    Czechoslovakia), also the current ones on its former territory.
    """
    places = [_place(entity) for entity in link.entities if _is_country(_place(entity))]
    return {
        code
        for place in places
        for code in (*place.all_country_iso_codes, *place.successor_country_iso_codes)
        if code
    }


def _place(entity: LinkedEntity) -> GeographicalEntity:
    return entity.linked_to.geographical_name.entity


def _is_country(place: GeographicalEntity) -> bool:
    return GeographicalEntityType.Country in place.possible_entity_types


def _is_city(entity: LinkedEntity) -> bool:
    # Former cities may be classified as part of another one (e.g. Elberfeld)
    return entity.entity_type in _CITY_ENTITY_TYPES and _is_populated_place(_place(entity))


# ---------------------------------------------------------------------------
# Unambiguous places
# ---------------------------------------------------------------------------

@cache
def unambiguous_places() -> tuple[tuple[str, str], ...]:
    """The (word, iri) pairs of UNAMBIGUOUS_PLACES_PATH."""
    with UNAMBIGUOUS_PLACES_PATH.open("r", encoding="utf-8", newline="") as f:
        return tuple((row["word"], geo_db_iri(row["iri"])) for row in csv.DictReader(f))


def _listed_iris(name: str) -> set[str]:
    """The iris of the unambiguous places whose word the name fuzzily matches (see is_fuzzy_match)."""
    return {iri for word, iri in unambiguous_places() if is_fuzzy_match(name, word)}
