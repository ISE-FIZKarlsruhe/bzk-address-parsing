from types import SimpleNamespace

from modules.obvious_link import (
    countries_within_neighborhood, has_low_edit_distance, is_every_word_accounted_for, is_fuzzy_match,
    is_listed_as_unambiguous, is_obvious_link, unambiguous_places)
from modules.pipeline.geographical_entity import GeographicalEntityType

City, Country, State = GeographicalEntityType.City, GeographicalEntityType.Country, GeographicalEntityType.State
AboveCity = GeographicalEntityType.AboveCity
BERLIN_IRI = "https://sws.geonames.org/2950159"
FRANKFURT_IRI = "https://sws.geonames.org/2925533"
POLAND_IRI = "https://sws.geonames.org/798544"
AUSCHWITZ_IRI = "https://sws.geonames.org/7701596"

NEIGHBORS = {"DE": ("PL", "FR"), "PL": ("DE", "UA"), "UA": ("PL", "RO"), "RO": ("UA",), "FR": ("DE",), "AU": ()}


def _entity(text, entity_type, name=None, iri="https://sws.geonames.org/1", search_phase="exact"):
    place = SimpleNamespace(
        iri=iri, possible_entity_types=(entity_type,), classification="P.PPL" if entity_type == City else "A.")
    return SimpleNamespace(
        raw_text=text, entity_type=entity_type,
        linked_to=SimpleNamespace(
            nfc_query=text, nfc_alt_name=name or text, search_phase=search_phase,
            geographical_name=SimpleNamespace(entity=place)))


def _link(*entities, full_address=None):
    """The outcome of linking an address to the first entity through a search."""
    return SimpleNamespace(
        iri=entities[0].linked_to.geographical_name.entity.iri, entity_type=entities[0].entity_type.name,
        address=SimpleNamespace(
            full_address=full_address, entities=entities,
            linked_to=SimpleNamespace(entities=entities, finest_grain_entity=entities[0])))


def _unsearched(full_address, iri, *entities, entity_type="Camp"):
    """The outcome of linking an address without a search, with (text, type, pre-linked iri) entities."""
    return SimpleNamespace(
        iri=iri, entity_type=entity_type,
        address=SimpleNamespace(
            full_address=full_address, linked_to=None,
            entities=[
                SimpleNamespace(raw_text=text, entity_type=type_, pre_linked_iri=pre_linked_iri)
                for text, type_, pre_linked_iri in entities]))


class _Searcher:
    """Knows Poland as a country, and any other place as a city."""
    def entity_by_iri(self, iri):
        return SimpleNamespace(possible_entity_types=(Country if iri == POLAND_IRI else City,))


def test_is_fuzzy_match():
    assert is_fuzzy_match("Berlin", "berlin")
    assert is_fuzzy_match("Drohobicz", "Drohobycz")
    assert not is_fuzzy_match("Drohobitsch", "Drohobycz")
    # words of less than 6 letters must match exactly
    assert not is_fuzzy_match("Posen", "Posen1")
    assert not is_fuzzy_match("Thorn", "Horn")
    # one edit in each word, not in the whole name
    assert is_fuzzy_match("Izbicka Kujavska", "Izbica Kujawska")
    assert not is_fuzzy_match("Frankfurt", "Frankfurt Oder")
    # diacritics, punctuation and stop words do not count
    assert is_fuzzy_match("Koeln", "Köln")
    assert is_fuzzy_match("Lodz", "Łódź")
    assert is_fuzzy_match("Frankfurt/Main", "Frankfurt am Main")


def test_countries_within_neighborhood():
    assert countries_within_neighborhood({"DE"}, 0, NEIGHBORS) == {"DE"}
    assert countries_within_neighborhood({"DE"}, 1, NEIGHBORS) == {"DE", "PL", "FR"}
    assert countries_within_neighborhood({"DE"}, 2, NEIGHBORS) == {"DE", "PL", "FR", "UA"}
    assert countries_within_neighborhood({"AU"}, 2, NEIGHBORS) == {"AU"}


def test_has_low_edit_distance():
    assert has_low_edit_distance(_link(_entity("Drohobicz", City, "Drohobycz"), _entity("Polen", Country)))
    assert not has_low_edit_distance(_link(_entity("Drohobycz", City), _entity("Rum.", Country, "Rumänien")))
    assert has_low_edit_distance(_link(_entity("USA", Country, "United States", search_phase="pre_linked")))


def test_is_every_word_accounted_for():
    def is_accounted_for(full_address, *entities):
        return is_every_word_accounted_for(_link(*entities, full_address=full_address), None)
    krakau, polen = _entity("Krakau", City), _entity("Polen", Country)
    assert is_accounted_for("Krakau/Polen", krakau, polen)
    assert is_accounted_for("Krakau in Polen", krakau, polen)
    assert not is_accounted_for("Krakau/Polen, Hauptstr. 5", krakau, polen)
    # only cities and countries count
    assert not is_accounted_for("Hof/Bayern", _entity("Hof", City), _entity("Bayern", State))


def test_is_listed_as_unambiguous():
    assert is_listed_as_unambiguous(_link(_entity("Berlin", City, iri=BERLIN_IRI)))
    assert is_listed_as_unambiguous(_link(_entity("Berlinn", City, iri=BERLIN_IRI)))
    # another Berlin than the listed one
    assert not is_listed_as_unambiguous(_link(_entity("Berlin", City, iri="https://sws.geonames.org/4348460")))


def test_unambiguous_places():
    places = unambiguous_places()
    assert ("Berlin", BERLIN_IRI) in places
    assert len({word for word, _ in places}) == len(places)


def test_is_obvious_link():
    def is_obvious(outcome):
        # the listed places need no search, hence no searcher
        return is_obvious_link(outcome, None)
    berlin = _entity("Berlin", City, iri=BERLIN_IRI)
    assert is_obvious(_link(berlin, full_address="Berlin"))
    assert not is_obvious(_link(berlin, full_address="Berlin, Hauptstr. 5"))
    assert not is_obvious(_unsearched("Berlin", None))


def test_is_obvious_link_for_camps():
    def is_obvious(full_address, *entities, iri=AUSCHWITZ_IRI):
        return is_obvious_link(_unsearched(full_address, iri, *entities), _Searcher())
    auschwitz = ("Auschwitz", City, None)
    assert is_obvious("Auschwitz", auschwitz)
    assert is_obvious("KZ Auschwitz")
    assert is_obvious("K.Z. Auschwitz/Polen", auschwitz, ("Polen", Country, None))
    assert is_obvious("Auschwitz/Polen", auschwitz, ("Polen", AboveCity, None))
    # not a country, a word left over, and a camp missing from the list
    assert not is_obvious("Auschwitz/Berlin", auschwitz, ("Berlin", AboveCity, None))
    assert not is_obvious("Auschwitz umgekommen")
    assert not is_obvious("KZ Jasenovac", iri="http://www.wikidata.org/entity/Q155032")
    # a listed name, but linked to another place
    assert not is_obvious("Warschau/Ghetto", ("Warschau", City, None), iri="https://sws.geonames.org/11524356")


def test_is_obvious_link_for_pre_linked_places():
    def is_obvious(full_address, *entities):
        # parsing attaches http iris, unlike the list
        iri = FRANKFURT_IRI.replace("https", "http")
        entities = [(text, type_, iri if type_ == City else None) for text, type_ in entities]
        return is_obvious_link(_unsearched(full_address, iri, *entities, entity_type="City"), _Searcher())
    assert is_obvious("Frankfurt/Main", ("Frankfurt/Main", City))
    assert is_obvious("Ffm.", ("Ffm.", City))
    assert is_obvious("Frankfurt a.M.", ("Frankfurt a.M", City))
    assert not is_obvious("Frankfurt/Main, Voltastr. 51", ("Frankfurt/Main", City))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"{name} passed.")
