from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
import os
import pickle

import pandas as pd

from modules.address_normalization import (
    ADDRESS_COLUMNS, normalize_addresses, normalize_collapsed, normalize_german_ascii, normalize_lowercase_nonumbers,
    normalize_nfc, normalize_separators, normalize_separators_german_ascii)

FUNCTIONS = [normalize_nfc, normalize_german_ascii]


def _raises(error, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except error:
        return True
    return False


def test_whitespace_layers():
    assert normalize_nfc("  Köln  a. Rh.\n") == "Köln  a. Rh."
    assert normalize_collapsed(" Köln \t a. Rh. ") == "Köln a. Rh."


def test_normalize_separators():
    assert normalize_separators("Krakau/Polen") == "Krakau, Polen"
    assert normalize_separators("a , b , c") == "a, b, c"
    assert normalize_separators("(Berlin) – „Mitte“") == "Berlin, Mitte"
    assert normalize_separators("Hauptstr., Berlin") == "Hauptstr. Berlin"
    assert normalize_separators("Baden - Baden") == "Baden-Baden"
    assert normalize_separators("Cote d'Or") == "Cote d'Or"


def test_lowercase_layers():
    assert normalize_lowercase_nonumbers("Köln-Deutz, Straße 12") == "köln deutz straße"
    assert normalize_german_ascii("Köln-Deutz, Straße 12") == "koeln deutz strasse"
    assert normalize_german_ascii("Łódź § 5") == "lodz"
    assert normalize_german_ascii("北京") == "bei jing"


def test_normalize_separators_german_ascii():
    assert normalize_separators_german_ascii("Łódź/Übersee") == "Lodz, Uebersee"
    # separators which unidecode would turn into something else
    assert normalize_separators_german_ascii("Köln – «Deutz»") == "Koeln, Deutz"
    assert normalize_separators_german_ascii("Giv’at") == "Giv'at"


def test_normalize_addresses_inputs():
    expected = {
        "Köln 1": {"normalize_nfc": "Köln 1", "normalize_german_ascii": "koeln"},
        " 12": {"normalize_nfc": "12", "normalize_german_ascii": ""},
    }
    records = [{"ApplicantBirthPlace": "Köln 1", "VictimDeathPlace": None, "BZKNr": "7"},
               {"ApplicantBirthPlace": "Köln 1", "VictimDeathPlace": " 12"}]
    flat = ["Köln 1", None, " 12", "Köln 1"]
    frame = pd.DataFrame(records, columns=["BZKNr", *ADDRESS_COLUMNS])
    for data in (records, iter(records), flat, pd.Series(flat), pd.Series(flat, index=[3, 3, 1, 0]), frame):
        assert normalize_addresses(data, FUNCTIONS) == expected
    assert list(normalize_addresses("Köln 1", FUNCTIONS)) == ["Köln 1"]
    assert list(normalize_addresses(records[0], FUNCTIONS)) == ["Köln 1"]
    assert normalize_addresses([], FUNCTIONS) == {}


def test_normalize_addresses_function_names():
    assert normalize_addresses(["A"], {"lower": str.lower, "same": lambda s: s}) == {"A": {"lower": "a", "same": "A"}}
    assert _raises(ValueError, normalize_addresses, ["A"], [lambda s: s, lambda s: s + "!"])


def test_normalize_addresses_invalid_data():
    assert _raises(TypeError, normalize_addresses, [5], FUNCTIONS)
    assert _raises(KeyError, normalize_addresses, [{"BirthPlace": "A"}], FUNCTIONS)
    assert _raises(KeyError, normalize_addresses, pd.DataFrame({"VictimBirthPlace": ["A"]}), FUNCTIONS)
    for worker_count in (0, -2):
        assert _raises(ValueError, normalize_addresses, ["A"], FUNCTIONS, worker_count=worker_count)


def test_normalize_addresses_in_parallel():
    data = [f"Köln/{i}" for i in range(101)]
    expected = normalize_addresses(data, FUNCTIONS)
    for executor_class in (ProcessPoolExecutor, ThreadPoolExecutor):
        with executor_class(3) as executor:
            for worker_count in (None, 1, 3, 200):
                result = normalize_addresses(data, FUNCTIONS, executor, worker_count)
                assert result == expected and list(result) == data
            assert normalize_addresses([], FUNCTIONS, executor, 3) == {}


def test_normalize_addresses_without_executor():
    data = [f"Köln/{i}" for i in range(101)]
    expected = normalize_addresses(data, FUNCTIONS)
    for worker_count in (-1, 1, 3):
        result = normalize_addresses(data, FUNCTIONS, worker_count=worker_count)
        assert result == expected and list(result) == data
    # a single worker runs in the current process, while others need picklable functions
    pid = {"pid": lambda _: str(os.getpid())}
    assert normalize_addresses(["A"], pid, worker_count=1) == {"A": {"pid": str(os.getpid())}}
    assert _raises((AttributeError, pickle.PicklingError), normalize_addresses, ["A"], pid, worker_count=2)


class _SequentialExecutor(Executor):
    """Does not expose its max workers, and records the number of chunks."""
    def map(self, function, *iterables):
        results = [function(*args) for args in zip(*iterables)]
        self.chunk_count = len(results)
        return iter(results)


def test_normalize_addresses_worker_count():
    data = [str(i) for i in range(12)]
    executor = _SequentialExecutor()
    assert _raises(ValueError, normalize_addresses, data, FUNCTIONS, executor)
    normalize_addresses(data, FUNCTIONS, executor, 4)
    assert executor.chunk_count == 4
    for attribute in ("max_workers", "_max_workers"):
        executor = _SequentialExecutor()
        setattr(executor, attribute, 3)
        normalize_addresses(data, FUNCTIONS, executor)
        assert executor.chunk_count == 3
        # an explicit worker count takes priority
        normalize_addresses(data, FUNCTIONS, executor, 2)
        assert executor.chunk_count == 2


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"{name} passed.")
