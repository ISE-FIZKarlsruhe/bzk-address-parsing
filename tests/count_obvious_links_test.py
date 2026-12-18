from types import SimpleNamespace

import duckdb

from count_obvious_links import (
    ChecksCache, CountryNames, ParsedValues, count_normalized_values, linked_type, load_raw_value_counts, parsed_row,
    split_words, summarize)
from modules.address_normalization import ADDRESS_COLUMNS, normalize_german_ascii
from modules.pipeline.geographical_entity import GeographicalEntityType


def test_load_raw_value_counts(tmp_path):
    path = tmp_path / "test.duckdb"
    with duckdb.connect(str(path)) as connection:
        connection.execute(f"CREATE TABLE bzk_raw (BZKNr VARCHAR, {', '.join(f'{c} VARCHAR' for c in ADDRESS_COLUMNS)})")
        connection.execute("INSERT INTO bzk_raw VALUES ('1', 'Köln', NULL, 'Köln', 'Berlin', NULL)")
    assert load_raw_value_counts(path, "bzk_raw") == {"Köln": 2, "Berlin": 1}


def test_count_normalized_values():
    # values left empty are discarded
    assert count_normalized_values({"Köln": 2, "KOELN 5": 3, "12": 4}, normalize_german_ascii) == {"koeln": 5}


def test_split_words():
    assert split_words("Krakau/Polen") == ["Krakau", "Polen"]
    assert split_words("krakau in polen") == ["krakau", "polen"]
    assert split_words("Baden-Baden") == ["Baden-Baden"]
    assert split_words("Hof - Kr. Hof, Bayern") == ["Hof", "Hof", "Bayern"]


def test_parsed_row():
    row = parsed_row("Krakau Polen")
    assert (row["vbp.City.text"], row["vbp.Country.text"]) == ("Krakau", "Polen")
    assert "vbp.Country.text" not in parsed_row("Krakau")


def test_country_names():
    names = CountryNames(["Polen", "Deutschland", "Saudi Arabia"])
    assert names.rules_out("Bad Homburg")
    assert names.rules_out("Polen Krakau")
    assert not names.rules_out("Krakau Polen")
    assert not names.rules_out("Köln deutschlnd")
    # found by its abbreviation
    assert not names.rules_out("Prag CSR")
    # a country as a whole, a camp, and a single word
    assert not names.rules_out("Saudi Arabia")
    assert not names.rules_out("KZ Auschwitz")
    assert not names.rules_out("Homburg")


def test_linked_type():
    def outcome(*place_types, entity_type=GeographicalEntityType.Unknown):
        place = SimpleNamespace(possible_entity_types=place_types, classification=None)
        entity = SimpleNamespace(
            entity_type=entity_type, linked_to=SimpleNamespace(geographical_name=SimpleNamespace(entity=place)))
        return SimpleNamespace(
            iri="iri", entity_type=entity_type.name,
            address=SimpleNamespace(linked_to=SimpleNamespace(finest_grain_entity=entity)))
    assert linked_type(outcome(GeographicalEntityType.City)) == "City"
    assert linked_type(outcome(GeographicalEntityType.Country)) == "Country"
    assert linked_type(outcome(GeographicalEntityType.State)) is None
    assert linked_type(SimpleNamespace(iri="iri", entity_type="Camp")) == "Camp"
    assert linked_type(SimpleNamespace(iri=None, entity_type="City")) is None


def test_checks_cache(tmp_path):
    path = tmp_path / "cache" / "checks.sqlite"
    cache = ChecksCache(path)
    cache.save([("Krakau", "City"), ("Homburg", None)])
    cache.close()
    cache = ChecksCache(path)
    assert cache.load() == {"Krakau": "City", "Homburg": None}
    cache.close()


def test_summarize():
    values = ParsedValues()
    for text, word_count_name, occurrences in (
            ("Krakau", "one_word", 5), ("Homburg", "one_word", 2), ("Krakau Polen", "two_words", 3),
            ("Krakau Polen", "two_words", 1), (None, "two_words", 4), (None, "more_than_two_words", 7)):
        values.by_word_count[word_count_name].add(1, occurrences)
        if text is not None:
            values.to_link.setdefault(text, type(values.by_word_count["one_word"])()).add(1, occurrences)
    # "Homburg" was checked, and an unchecked value counts as not obvious
    summary = summarize(values, {"Krakau": "City", "Homburg": None, "Krakau Polen": "City"})
    distinct = summary["distinct_values"]
    assert (distinct["total"], distinct["obvious_link"], distinct["no_obvious_link"]) == (6, 3, 3)
    assert distinct["by_word_count"]["two_words"] == {"total": 3, "obvious_link": 2, "no_obvious_link": 1}
    assert distinct["obvious_links_by_type"] == {"City": 3, "Country": 0, "Camp": 0}
    assert summary["occurrences"]["obvious_link"] == 9
    assert summary["occurrences"]["total"] == 22


if __name__ == "__main__":
    from pathlib import Path
    from tempfile import TemporaryDirectory
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            with TemporaryDirectory() as directory:
                test(*[Path(directory)] if test.__code__.co_argcount else [])
            print(f"{name} passed.")
