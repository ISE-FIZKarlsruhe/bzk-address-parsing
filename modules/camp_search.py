"""
Matches full addresses against a reference list of concentration camps and
ghettos retrieved from wikidata (reference_data/wikidata_camps_and_ghettos.csv).
"""

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Optional
import json
import os
import re

import pandas as pd

from modules.address_tagging import GHETTO_TERM_PATTERN
from modules.geo_db_search import ENTITY_LINKING_LOGGER, ascii_normalize, german_normalize, similarity_and_distance, _remove_stop_words
from modules.pipeline.geographical_entity import GeographicalEntityType
from modules.pipeline.linked_data import AddressProcessingData, BZKFieldName

DEFAULT_CAMPS_REFERENCE_PATH = Path("reference_data/wikidata_camps_and_ghettos.csv")
DEFAULT_CAMPS_INDEX_PATH = Path("cache/camp_index.json")

# Geonames no longer recognizes these ids although they are on wikidata (as
# the geonames id of a camp/ghetto, or of the place one is located in)
GEONAMES_INVALID_IDS = {
    "11862441", # Auschwitz I
    "758724", # Sobibór extermination camp
    "629534", # Budslaw, the town of the Budsław ghetto
}

# Geonames ids wikidata gives camps that are those of the town (a populated
# place, "P.PPL*") the camp was in rather than of the camp itself: kept as the
# closest geonames id of the camp (see CampMatch.closest_geonames_id), which
# is linked to its wikidata iri instead.
GEONAMES_TOWN_IDS = {
    "3101797", # Chełmno, for the Chełmno extermination camp
    "2842550", # Sachsenburg, for the Sachsenburg concentration camp
    "2944727", # Breitenau, for the Breitenau concentration camp
    "2878087", # Lichtenburg, for the Lichtenburg concentration camp
    "625431", # Malyy Trostenets, for the Maly Trostenets extermination camp
    "2903869", # Hinzert, for the Hinzert concentration camp
}

KZ_REGEX = re.compile(
    r"\b(K\.?\s*Z\.?|Konzentrationslager|KonzLager|KonzLgr)\b",
    re.IGNORECASE
)

# Names too ambiguous to match a camp/ghetto by alone, i.e. unless the address
# mentions the term of its class (see CampReferenceMatcher._lookup)
NAME_EXCLUDE_LIST = {
    # the city of Warsaw, also the name of the Warsaw concentration camp
    "warschau",
    "warszawa",
    "warsaw",
}

# wikidata's "higherClass" for every row of a given place is consistently
# either the concentration camp branch or the ghetto branch (a place can have
# rows in both, e.g. Theresienstadt was administered as both).
_HIGHER_CLASS_TAGS = {
    "http://www.wikidata.org/entity/Q328468": "concentration_camp",
    "http://www.wikidata.org/entity/Q2583015": "ghetto",
}

# The term of each class of place, stripped from both the indexed labels and
# the queries (see CampReferenceMatcher._normalized_keys); its presence in an
# address is the signal that it names a place of that class.
_TERM_PATTERNS = {
    "concentration_camp": KZ_REGEX,
    "ghetto": GHETTO_TERM_PATTERN,
}

# Classes in the order they are looked up when a key matches a place of each,
# or one administered as both (e.g. Theresienstadt): concentration camp names
# are their own, unlike ghetto names (see CampReferenceMatcher._lookup).
_TAG_PRIORITY = ("concentration_camp", "ghetto")

# A German label naming a ghetto by its town's adjective (e.g. "Warschauer
# Ghetto"), which addresses name by the town instead (e.g. "Warschau/Ghetto").
# Only the word right before the term is taken for the adjective, so as not to
# truncate a town merely ending in "er" (e.g. "Ghetto Eger").
_GERMAN_TOWN_ADJECTIVE_REGEX = re.compile(r"\b(\w{3,})er(?=[\s-]+Gh?etto\b)", re.IGNORECASE)


@dataclass(frozen=True)
class CampMatch:
    iri: str
    label: str
    wikidata_iri: str
    # "concentration_camp" and/or "ghetto", per _HIGHER_CLASS_TAGS; only the
    # one it was matched as for a match (see CampReferenceMatcher._lookup).
    tags: frozenset[str] = frozenset()
    # GND (Gemeinsame Normdatei) iri, when wikidata links one for this place.
    # Kept as an extra field alongside `iri` rather than as a fallback for it,
    # since `iri` already falls back to the wikidata iri when no geonames id
    # is available.
    gnd_iri: Optional[str] = None
    # Id of the geonames entity closest to this place: that of `iri` when it
    # is a geonames iri, else the "closest_geonames_id" of the reference
    # (the place's own geonames id or, failing that, that of the nearest of
    # its P131 ancestors in wikidata that has one); None when neither is known.
    closest_geonames_id: Optional[int] = None


class CampReferenceMatcher:
    """
    Matches full addresses against a reference list of concentration camps and
    ghettos retrieved from wikidata, preferring a linked geonames id over the
    bare wikidata IRI when one is available.
    """
    logger = ENTITY_LINKING_LOGGER.getChild("CampReferenceMatcher")

    def __init__(
            self, csv_path: Path | str = DEFAULT_CAMPS_REFERENCE_PATH,
            index_path: Path | str = DEFAULT_CAMPS_INDEX_PATH):
        self.csv_path = Path(csv_path)
        # where initialize writes the index built from csv_path, for copies to
        # load it from (see __setstate__)
        self.index_path = Path(index_path)
        # the place indexed under each key, per class of place (see _TAG_PRIORITY)
        self._index: dict[str, dict[str, CampMatch]] = {}
        self._keys_by_length: dict[int, list[str]] = defaultdict(list)

    def __getstate__(self):
        # The index is rather large, so it is not pickled along (e.g. when
        # sent to a worker process); each copy loads it from index_path instead.
        state = self.__dict__.copy()
        del state["_index"], state["_keys_by_length"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._load_index()

    def _save_index(self):
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        raw_index = {
            key: {
                tag: {
                    "iri": match.iri, "label": match.label, "wikidata_iri": match.wikidata_iri,
                    "tags": sorted(match.tags), "gnd_iri": match.gnd_iri,
                    "closest_geonames_id": match.closest_geonames_id,
                }
                for tag, match in matches.items()
            }
            for key, matches in self._index.items()
        }
        # written to a temporary file first, so that an interrupted write
        # does not leave a truncated index behind
        temporary_path = self.index_path.with_suffix(f".json.{os.getpid()}.tmp")
        with temporary_path.open("w", encoding="utf-8") as f:
            json.dump(raw_index, f, ensure_ascii=False)
        temporary_path.replace(self.index_path)

    def _load_index(self):
        with self.index_path.open("r", encoding="utf-8") as f:
            raw_index = json.load(f)
        self._index = {
            key: {
                tag: CampMatch(
                    iri=data["iri"], label=data["label"], wikidata_iri=data["wikidata_iri"],
                    tags=frozenset(data["tags"]), gnd_iri=data["gnd_iri"],
                    closest_geonames_id=data["closest_geonames_id"])
                for tag, data in matches.items()
            }
            for key, matches in raw_index.items()
        }
        self._index_keys_by_length()

    def _index_keys_by_length(self):
        self._keys_by_length = defaultdict(list)
        for key in self._index:
            self._keys_by_length[len(key)].append(key)

    # Preferred languages for the human-readable label kept in CampMatch.label,
    # when a normalized key is shared by several label translations of the
    # same camp/ghetto.
    _LABEL_LANG_PRIORITY = {"de": 0, "en": 1}

    # Bounds for the fuzzy fallback in match(): only tolerate a single-character
    # edit (typo/OCR error), and only on keys long enough that a one-character
    # difference is unlikely to turn one place into another unrelated one.
    # Kept deliberately conservative since a wrong camp/ghetto match is worse
    # than a missed one.
    _FUZZY_MAX_DISTANCE = 1
    _FUZZY_MIN_KEY_LENGTH = 6

    # Bound for the substring fallback in match(): only keys at least this
    # long are considered, so a short/generic reference name (e.g. an
    # abbreviation) doesn't spuriously match as a substring of an unrelated
    # address.
    _SUBSTRING_MIN_KEY_LENGTH = 6

    def initialize(self):
        self.logger.info("Loading camp/ghetto reference list from %s", self.csv_path)
        df = pd.read_csv(self.csv_path, dtype=str)
        grouped = df.groupby("place")
        places = set(df["place"].unique())

        # "partOf" links a place to its parent (e.g. a sub-camp to its main
        # camp); only links to another place actually in this reference list
        # are usable, since there is no data for anything else.
        parent_of: dict[str, set[str]] = {}
        for place_iri, group in grouped:
            parents = {p for p in group["partOf"].dropna().unique() if p in places}
            if parents:
                parent_of[place_iri] = parents

        own_geoname: dict[str, str] = {}
        for place_iri, group in grouped:
            geoname_ids = group["geoname"].dropna()
            if len(geoname_ids) > 0:
                geoname_id = geoname_ids.iloc[0]
                if geoname_id in GEONAMES_INVALID_IDS:
                    self.logger.warning("Ignoring invalid geonames id %s for %s", geoname_id, place_iri)
                elif geoname_id in GEONAMES_TOWN_IDS:
                    self.logger.debug(
                        "Linking %s to its wikidata iri: its geonames id %s is that of its town", place_iri, geoname_id)
                else:
                    own_geoname[place_iri] = geoname_id
        resolved_geoname = self._propagate_geoname_ids(parent_of, own_geoname)

        ambiguous_keys = set()
        for place_iri, group in grouped:
            preferred_iri = self._preferred_iri(place_iri, resolved_geoname)
            gnd_iri = self._gnd_iri(group)
            closest_geonames_id = self._closest_geonames_id(place_iri, group, resolved_geoname)
            tags = frozenset(
                _HIGHER_CLASS_TAGS[higher_class]
                for higher_class in group["higherClass"].dropna().unique()
                if higher_class in _HIGHER_CLASS_TAGS
            )
            labels = group[["label", "labelLang"]].dropna(subset=["label"])
            labels = labels.iloc[labels["labelLang"].map(lambda lang: self._LABEL_LANG_PRIORITY.get(lang, 99)).argsort(kind="stable")]
            for label, lang in zip(labels["label"], labels["labelLang"]):
                if label.strip() == "":
                    continue
                match = CampMatch(
                    iri=preferred_iri, label=label, wikidata_iri=place_iri, tags=tags, gnd_iri=gnd_iri,
                    closest_geonames_id=closest_geonames_id)
                # Keys are only ambiguous within a class: a ghetto and a
                # concentration camp sharing a town's name (e.g. Warsaw) are
                # told apart by the term the address mentions.
                for key in self._label_keys(label, lang):
                    for tag in tags:
                        if (key, tag) in ambiguous_keys:
                            continue
                        matches = self._index.setdefault(key, {})
                        existing = matches.get(tag)
                        if existing is not None:
                            if existing.wikidata_iri != place_iri:
                                if self._is_ancestor(place_iri, existing.wikidata_iri, parent_of):
                                    # This place is the parent of the already-indexed
                                    # one; the parent's entry takes precedence.
                                    self.logger.debug(
                                        "Key %r (%s): parent %s replaces child %s",
                                        key, tag, place_iri, existing.wikidata_iri)
                                    matches[tag] = match
                                elif self._is_ancestor(existing.wikidata_iri, place_iri, parent_of):
                                    # The already-indexed place is the parent of this
                                    # one; keep the parent's entry.
                                    self.logger.debug(
                                        "Key %r (%s): keeping parent %s over child %s",
                                        key, tag, existing.wikidata_iri, place_iri)
                                else:
                                    # Same label used by more than one unrelated
                                    # camp/ghetto; too ambiguous to use for matching
                                    # full addresses.
                                    self.logger.debug(
                                        "Key %r (%s) is ambiguous between unrelated places %s and %s; dropping it",
                                        key, tag, existing.wikidata_iri, place_iri)
                                    del matches[tag]
                                    ambiguous_keys.add((key, tag))
                            # else: keep the already-indexed, higher-priority label
                            continue
                        matches[tag] = match
        self._index = {key: matches for key, matches in self._index.items() if matches}

        self._index_keys_by_length()
        self._save_index()
        without_closest_geonames_id = sorted({
            match.wikidata_iri
            for matches in self._index.values() for match in matches.values()
            if match.closest_geonames_id is None})
        if without_closest_geonames_id:
            self.logger.warning(
                "%d indexed places have no closest geonames id (see CampMatch.closest_geonames_id): %s",
                len(without_closest_geonames_id), without_closest_geonames_id)
        self.logger.info(
            "Indexed %d keys for %d places (%d places with a resolved geonames id, %d ambiguous keys dropped), saved to %s",
            len(self._index), len(places), len(resolved_geoname), len(ambiguous_keys), self.index_path)

    @staticmethod
    def _propagate_geoname_ids(parent_of: dict[str, set[str]], own_geoname: dict[str, str]) -> dict[str, str]:
        """
        Fill in missing geoname ids using the "partOf" hierarchy: a place
        with no geoname id of its own inherits its parent's, and a place
        whose own children unanimously agree on one geoname id inherits it
        too. A place left without a value (no own id, and either no
        relatives with one or relatives that disagree) stays unresolved
        rather than being guessed at.
        """
        children_of: dict[str, set[str]] = {}
        for child, parents in parent_of.items():
            for parent in parents:
                children_of.setdefault(parent, set()).add(child)

        resolved = dict(own_geoname)
        changed = True
        while changed:
            changed = False
            for parent, children in children_of.items():
                if resolved.get(parent) is not None:
                    continue
                child_values = {resolved[child] for child in children if resolved.get(child) is not None}
                if len(child_values) == 1:
                    resolved[parent] = next(iter(child_values))
                    changed = True
                if len(child_values) > 1:
                    CampReferenceMatcher.logger.warning(
                        "Conflicting geonames ids among children of %s: %s", parent, child_values)
                # else: no, or conflicting, values among children; leave unresolved.
            for child, parents in parent_of.items():
                if resolved.get(child) is not None:
                    continue
                parent_values = {resolved[parent] for parent in parents if resolved.get(parent) is not None}
                if len(parent_values) == 1:
                    resolved[child] = next(iter(parent_values))
                    changed = True
        return resolved

    @staticmethod
    def _is_ancestor(candidate_ancestor: str, place: str, parent_of: dict[str, set[str]]) -> bool:
        """Whether `candidate_ancestor` is `place`'s parent, grandparent, ..."""
        visited = set()
        to_visit = list(parent_of.get(place, ()))
        while to_visit:
            current = to_visit.pop()
            if current == candidate_ancestor:
                return True
            if current in visited:
                continue
            visited.add(current)
            to_visit.extend(parent_of.get(current, ()))
        return False

    @staticmethod
    def _preferred_iri(place_iri: str, resolved_geoname: dict[str, str]) -> str:
        geoname_id = resolved_geoname.get(place_iri)
        if geoname_id is not None:
            return f"https://sws.geonames.org/{geoname_id}"
        return place_iri

    @staticmethod
    def _closest_geonames_id(
            place_iri: str, group: pd.DataFrame, resolved_geoname: dict[str, str]) -> Optional[int]:
        """See CampMatch.closest_geonames_id."""
        geoname_id = resolved_geoname.get(place_iri)
        if geoname_id is None:
            closest_ids = group["closest_geonames_id"].dropna()
            if len(closest_ids) > 0:
                geoname_id = closest_ids.iloc[0]
        return int(geoname_id) if geoname_id is not None else None

    @staticmethod
    def _gnd_iri(group: pd.DataFrame) -> Optional[str]:
        gnd_ids = group["gnd"].dropna()
        if len(gnd_ids) > 0:
            return f"https://d-nb.info/gnd/{gnd_ids.iloc[0]}"
        return None

    @staticmethod
    def _normalized_keys(text: str) -> set[str]:
        """
        The keys a label is indexed under, or a query looked up with: the text
        normalized, with its camp/ghetto terms stripped (see _TERM_PATTERNS),
        both from labels and from queries, so that the term's presence, wording
        or position (e.g. "Ghetto Litzmannstadt" vs "Litzmannstadt/Getto")
        never keeps a name from matching. The term is a signal of which class
        of place to look up instead (see _lookup).
        """
        for pattern in _TERM_PATTERNS.values():
            text = pattern.sub(" ", text)
        text = _remove_stop_words(text)
        return {
            key
            for key in (ascii_normalize(text), german_normalize(text))
            if key
        }

    @classmethod
    def _label_keys(cls, label: str, lang: str) -> set[str]:
        """
        The keys a label is indexed under (see _normalized_keys), plus, for a
        German label naming a ghetto by its town's adjective (e.g. "Warschauer
        Ghetto"), those of the town itself (e.g. "Warschau").
        """
        keys = cls._normalized_keys(label)
        if lang == "de":
            town_label = _GERMAN_TOWN_ADJECTIVE_REGEX.sub(r"\1", label)
            if town_label != label:
                keys |= cls._normalized_keys(town_label)
        return keys

    @staticmethod
    def _signals(full_address: Optional[str], tags: Iterable[str]) -> frozenset[str]:
        """
        The classes of place (see _TAG_PRIORITY) the address names by their
        term: those it is tagged with (see address_tagging.tag_address) or
        whose term it mentions (see _TERM_PATTERNS).
        """
        signals = {tag for tag in tags if tag in _TERM_PATTERNS}
        if full_address:
            signals.update(tag for tag, pattern in _TERM_PATTERNS.items() if pattern.search(full_address))
        return frozenset(signals)

    def _lookup(self, key: str, signals: frozenset[str]) -> Optional[CampMatch]:
        """
        The place indexed under `key` the address may be taken to name, given
        the classes of place it signals (see _signals), tagged only with the
        class it is matched as; None if there is none.

        A class the address signals is looked up first. Otherwise, a ghetto is
        never matched: a ghetto is usually a specific district of an otherwise
        ordinary town, so its reference-list entry is often keyed on that
        town's bare name (e.g. "Litzmannstadt"/"Lodz"), which is not enough
        evidence that the address is about the ghetto rather than the town. A
        concentration camp is, its name being its own, unless the name is too
        ambiguous on its own (see NAME_EXCLUDE_LIST). A place of both classes
        (e.g. Theresienstadt) is matched as a concentration camp unless only
        the ghetto is signalled.
        """
        matches = self._index.get(key)
        if not matches:
            return None
        for tag in sorted(matches, key=lambda tag: (tag not in signals, _TAG_PRIORITY.index(tag))):
            if tag not in signals:
                if tag == "ghetto":
                    self.logger.debug(
                        "Key %r: rejected ghetto %s: address does not mention a ghetto term", key, matches[tag])
                    continue
                if key in NAME_EXCLUDE_LIST:
                    self.logger.debug(
                        "Key %r: rejected %s %s: name too ambiguous without a %s term",
                        key, tag, matches[tag], tag)
                    continue
            return replace(matches[tag], tags=frozenset((tag,)))
        return None

    def _skip_search(self, address: AddressProcessingData, tags : list[str]) -> bool:
        if address.bzk_field_name.is_current_address():
            self.logger.debug(
                "Skipping camp search for address %s: field %s is a current address",
                address.id, address.bzk_field_name)
             # People cannot currently reside in a concentration camp or ghetto
            return True
        elif address.bzk_field_name == BZKFieldName.VICTIM_DEATH_PLACE:
            self.logger.debug(
                "Proceeding to camp search for address %s even without explicit camp or ghetto tag: address is a death place",
                address.id)
            return False
        elif address.bzk_field_name.is_birthplace():
            # Birth places however are treated differently. 
            # Some people were born in the camps and ghettos and these people could show as presecutees and/or applicants
            if "concentration_camp" in tags:
                self.logger.debug(
                    "Proceeding to camp search for address %s: birthplace is explicitly marked as a concentration camp",
                    address.id)
                return False
            elif "ghetto" in tags:
                self.logger.debug(
                    "Proceeding to camp search for address %s: birthplace is explicitly marked as a ghetto",
                    address.id)
                return False
        else:
            self.logger.warning("Unrecognized field %r for address %s", address.bzk_field_name, address.id)
        
        return True


    def match(self, address: AddressProcessingData, tags : list[str]) -> Optional[CampMatch]:
        if self._skip_search(address, tags):
            self.logger.debug(
                "Skipping camp search for address %s",
                address.id)
            return None
        
        signals = self._signals(address.full_address, tags)
        queries = [address.full_address]
        for entity in address.entities:
            if entity.entity_type == GeographicalEntityType.City:
                queries.append(entity.raw_text)
                break
        self.logger.debug(
            "Camp search for address %s with queries %s (tags %s, signals %s)",
            address.id, queries, tags, sorted(signals))
        for query in queries:
            if not query:
                continue
            keys = self._normalized_keys(query)
            self.logger.debug("Phase 'exact' for %r: keys %s", query, keys)
            for key in keys:
                match = self._lookup(key, signals)
                if match is not None:
                    self.logger.debug("Phase 'exact' for %r matched key %r: %s", query, key, match)
                    return match
            self.logger.debug("Phase 'exact' for %r found no match", query)
            # Exact match misses small typos/OCR errors, so fall back to a bounded
            # fuzzy match. The reference list is small enough (a few thousand
            # unique keys) that a length-bucketed scan is cheap, so this doesn't
            # need a dedicated search index the way GeoDBSearch's much larger
            # geonames data does.
            self.logger.debug(
                "Phase 'fuzzy' for %r: keys %s, max distance %d, min key length %d",
                query, keys, self._FUZZY_MAX_DISTANCE, self._FUZZY_MIN_KEY_LENGTH)
            match = self._fuzzy_match(keys, signals)
            self.logger.debug("Phase 'fuzzy' for %r retrieved %s", query, match)
            if match is not None:
                return match
            
            if len(address.entities) == 0 or signals:
                # substring match is expensive and therefore should only be used 
                # if there are no parsed entities that can be matched or if the address
                # mentions a concentration camp or ghetto term.
                
                # Full addresses often carry more than just the place name (e.g.
                # a street or a surrounding region), so also accept a reference
                # name appearing as a whole-word substring of the query.
                self.logger.debug(
                    "Phase 'substring' for %r: keys %s, min key length %d (entities: %d, signals: %s)",
                    address.full_address, keys, self._SUBSTRING_MIN_KEY_LENGTH, len(address.entities),
                    sorted(signals))
                match = self._substring_match(keys, signals)
                self.logger.debug("Phase 'substring' for %r retrieved %s", address.full_address, match)
                if match is not None:
                    return match
            else:
                self.logger.debug(
                    "Phase 'substring' for %r skipped: address has parsed entities and no camp/ghetto term",
                    address.full_address)
        return None

    def _fuzzy_match(self, keys: set[str], signals: frozenset[str]) -> Optional[CampMatch]:
        best_match = None
        best_similarity = -1.0
        for key in keys:
            if len(key) < self._FUZZY_MIN_KEY_LENGTH:
                continue
            for length in range(len(key) - self._FUZZY_MAX_DISTANCE, len(key) + self._FUZZY_MAX_DISTANCE + 1):
                for candidate_key in self._keys_by_length.get(length, ()):
                    edit_distance, similarity = similarity_and_distance(
                        key, candidate_key, self._FUZZY_MAX_DISTANCE)
                    if edit_distance <= self._FUZZY_MAX_DISTANCE and similarity > best_similarity:
                        candidate_match = self._lookup(candidate_key, signals)
                        if candidate_match is None:
                            continue
                        self.logger.debug(
                            "Fuzzy candidate %r for key %r: distance %d, similarity %.3f (new best)",
                            candidate_key, key, edit_distance, similarity)
                        best_similarity = similarity
                        best_match = candidate_match
        return best_match

    def _substring_match(self, keys: set[str], signals: frozenset[str]) -> Optional[CampMatch]:
        best_match = None
        best_key_length = -1
        for normalized_query in keys:
            for index_key in self._index:
                if len(index_key) < self._SUBSTRING_MIN_KEY_LENGTH:
                    continue
                if len(index_key) <= best_key_length:
                    # Already found an equally-specific or more specific match.
                    continue
                if re.search(rf"\b{re.escape(index_key)}\b", normalized_query):
                    candidate_match = self._lookup(index_key, signals)
                    if candidate_match is None:
                        continue
                    self.logger.debug(
                        "Substring candidate %r found in %r (new best)", index_key, normalized_query)
                    best_match = candidate_match
                    best_key_length = len(index_key)
        return best_match
