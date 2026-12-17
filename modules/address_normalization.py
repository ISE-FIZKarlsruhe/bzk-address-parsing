r"""
Normalization layers for raw addresses, each normalizing a little further than
the one it builds on (python version of unique_address_occurrences.sql), and
normalize_addresses to apply them in bulk.

Layers:
  1 normalize_nfc
      NFC + strip leading/trailing whitespace
  2 normalize_collapsed                          (from 1)
      + collapse runs of spaces/tabs into one space
  3 normalize_separators                         (from 2)
      + separators (incl. en/em dashes and quotes) between words -> ", ",
        strip edge separators, periods + any following separators -> ". ",
        hyphens + surrounding spaces/quotes -> "-"
  4 normalize_lowercase_nonumbers                (from 1)
      lowercase, punctuation/symbols -> space, digits removed,
      spaces collapsed and stripped
  5 normalize_german_ascii                       (from 4)
      + German transliteration (ae/oe/ue/ss) + unidecode
  6 normalize_separators_german_ascii            (from 3)
      + German transliteration + unidecode

Unlike the strip_accents of the sql file, unidecode also transliterates
punctuation and symbols ("–" -> "-", "«" -> "<<", "§" -> "SS"). Layers 5 and 6
therefore handle separators and punctuation before transliterating, rather than
after it, or the rules would no longer recognize them.
"""

from concurrent.futures import Executor, ProcessPoolExecutor
from itertools import batched, repeat
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence
import unicodedata

import pandas as pd
import regex
import unidecode

NormalizationFunction = Callable[[str], str]

# Columns holding raw addresses
ADDRESS_COLUMNS = (
    "ApplicantBirthPlace", "ApplicantCurrentAddress", "VictimBirthPlace", "VictimCurrentAddress", "VictimDeathPlace")


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

# The \s of duckdb, which only covers ascii whitespace. To use inside [].
_WS = r"\t\n\f\r "
_QUOTES = "\"„“”‚«»‹›"
_APOSTROPHES = "''’‘`´"
# Separators:
#   , ; : / \ ( ) [ ] { } |   en/em dashes   double, low and angle quotes
#   apostrophes / single quotes, except directly between two letters or digits
#   (Cote d'Or, Giv'at), where they are part of the word
# The plain hyphen "-" is not a separator because it also joins words; only the
# spaces and quotes around it are removed. Separators right after a period are
# dropped ("Str., Berlin" -> "Str. Berlin").
_SEPARATORS = r",;:/\\()\[\]{}|–—" + _QUOTES

# One pass over the separators between words. Each run becomes a placeholder,
# which the pattern cannot re-match. The three alternatives are a run starting
# with whitespace, with a regular separator, or with an apostrophe that is
# followed by more separators/whitespace.
_SEPARATORS_BETWEEN_WORDS_REGEX = regex.compile(
    rf"([\p{{L}}\p{{N}}])"
    rf"(?:[{_WS}]+[{_SEPARATORS}{_APOSTROPHES}]|[{_SEPARATORS}]|[{_APOSTROPHES}][{_WS}{_SEPARATORS}{_APOSTROPHES}])"
    rf"[{_WS}{_SEPARATORS}{_APOSTROPHES}]*"
    rf"([\p{{L}}\p{{N}}])")
_SEPARATOR_PLACEHOLDER = "\x01"

_EDGE_SEPARATORS_REGEX = regex.compile(
    rf"^[{_WS}{_SEPARATORS}{_APOSTROPHES}]+|[{_WS}{_SEPARATORS}{_APOSTROPHES}]+\Z")
_PERIODS_REGEX = regex.compile(
    rf"[{_WS}{_QUOTES}{_APOSTROPHES}]*\.[.{_WS}{_SEPARATORS}{_APOSTROPHES}]*")
_HYPHEN_REGEX = regex.compile(
    rf"[{_WS}{_QUOTES}{_APOSTROPHES}]*-[{_WS}{_QUOTES}{_APOSTROPHES}]*")
_EDGE_ASCII_WHITESPACE_REGEX = regex.compile(rf"^[{_WS}]+|[{_WS}]+\Z")

_EDGE_WHITESPACE_REGEX = regex.compile(rf"^[{_WS}\p{{Z}}]+|[{_WS}\p{{Z}}]+\Z")
_SPACES_AND_TABS_REGEX = regex.compile(r"[ \t\p{Zs}]+")
_WHITESPACE_REGEX = regex.compile(rf"[{_WS}\p{{Z}}]+")
_PUNCTUATION_AND_SYMBOLS_REGEX = regex.compile(r"[\p{P}\p{S}]")
_DIGITS_REGEX = regex.compile(r"\p{N}")

_GERMAN_TRANSLITERATION = str.maketrans({
    "ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss",  # ä ö ü ß
    "Ä": "Ae", "Ö": "Oe", "Ü": "Ue",  # Ä Ö Ü
})


def to_german_ascii(nfc_string: str) -> str:
    """
    German transliteration first, then unidecode (otherwise ä -> a).
    Case is preserved.
    """
    return unidecode.unidecode(nfc_string.translate(_GERMAN_TRANSLITERATION))


def _mark_separators(string: str) -> str:
    return _SEPARATORS_BETWEEN_WORDS_REGEX.sub(rf"\1{_SEPARATOR_PLACEHOLDER}\2", string)


def _norm_separators(string: str) -> str:
    # A match consumes its right-hand word character, so adjacent matches
    # (a , b , c) need a second pass.
    result = _mark_separators(_mark_separators(string)).replace(_SEPARATOR_PLACEHOLDER, ", ")
    # strip edge separators
    result = _EDGE_SEPARATORS_REGEX.sub("", result)
    # period(s) + any following separators -> ". "
    result = _PERIODS_REGEX.sub(". ", result)
    # hyphen + surrounding spaces/quotes -> "-"
    result = _HYPHEN_REGEX.sub("-", result)
    # trim whitespace left by the period rule
    return _EDGE_ASCII_WHITESPACE_REGEX.sub("", result)


def _fold_text(lowercase_string: str) -> str:
    """
    Lowercase-style folding (expects an already lowercased string):
    punctuation/symbols -> space, remove digits, collapse and strip spaces.
    """
    result = _PUNCTUATION_AND_SYMBOLS_REGEX.sub(" ", lowercase_string)
    result = _DIGITS_REGEX.sub("", result)
    return _WHITESPACE_REGEX.sub(" ", result).strip(" ")


# ---------------------------------------------------------------------------
# Normalization layers
# ---------------------------------------------------------------------------

def normalize_nfc(raw: str) -> str:
    """1) NFC + strip whitespace"""
    return _EDGE_WHITESPACE_REGEX.sub("", unicodedata.normalize("NFC", raw))


def normalize_collapsed(raw: str) -> str:
    """2) normalize_nfc + collapse spaces/tabs"""
    return _SPACES_AND_TABS_REGEX.sub(" ", normalize_nfc(raw))


def normalize_separators(raw: str) -> str:
    """3) normalize_collapsed + separator normalization"""
    return _norm_separators(normalize_collapsed(raw))


def normalize_lowercase_nonumbers(raw: str) -> str:
    """4) normalize_nfc + lowercase, punctuation -> space, no digits"""
    return _fold_text(normalize_nfc(raw).lower())


def normalize_german_ascii(raw: str) -> str:
    """5) normalize_lowercase_nonumbers + German transliteration + unidecode"""
    # unidecode may add uppercase letters, punctuation and spaces
    # (e.g. "京" -> "Jing ", "ь" -> "'"), so fold again
    return _fold_text(to_german_ascii(normalize_lowercase_nonumbers(raw)).lower())


def normalize_separators_german_ascii(raw: str) -> str:
    """6) normalize_separators + German transliteration + unidecode (case preserved)"""
    # unidecode may add spaces (e.g. "½" -> " 1/2"), so collapse them again
    return normalize_collapsed(to_german_ascii(normalize_separators(raw)))


# ---------------------------------------------------------------------------
# Bulk normalization
# ---------------------------------------------------------------------------

def normalize_addresses(
    data: str | Mapping[str, Any] | pd.Series | pd.DataFrame | Iterable[str | Mapping[str, Any] | None],
    functions: Sequence[NormalizationFunction] | Mapping[str, NormalizationFunction],
    executor: Optional[Executor] = None,
    worker_count: Optional[int] = None,
) -> dict[str, dict[str, str]]:
    """
    Maps each distinct raw address to its normalization by each function:
    {raw: {function name: normalized}}, in order of first appearance.

    Null values are discarded. Addresses left empty by a function are kept,
    mapped to "".

    :param data: either flat raw addresses (strings or a series), or records
        (dicts or a dataframe) holding them in ADDRESS_COLUMNS. Dicts may lack
        some of these columns, but a dataframe must have them all.
    :param functions: the normalization functions, by name if given as a
        mapping; otherwise each is named after its __name__.
    :param executor: if given, the addresses are split into one chunk per
        worker, normalized in parallel. Prefer a ProcessPoolExecutor, since
        threads gain nothing under the GIL; it requires picklable functions
        (e.g. no lambdas).
    :param worker_count: number of chunks, by default the max workers of the
        executor (required if the executor does not expose it). Without an
        executor, a temporary ProcessPoolExecutor with this many workers is
        used, or with its default number of workers if -1; 1 (or None)
        normalizes sequentially, in the current process.
    """
    if executor is None and worker_count is not None and (worker_count == -1 or worker_count > 1):
        with ProcessPoolExecutor(None if worker_count == -1 else worker_count) as executor:
            return normalize_addresses(data, functions, executor)
    if worker_count is not None and worker_count < 1:
        raise ValueError(f"worker_count must be positive, or -1 without an executor, got {worker_count}")
    if executor is not None and worker_count is None:
        worker_count = _max_workers(executor)

    named_functions = _name_functions(functions)
    # dict rather than set to keep the order
    raw_values = list(dict.fromkeys(_iter_raw_values(data)))
    if executor is None or not raw_values:
        return _normalize_chunk(raw_values, named_functions)

    chunk_size = -(-len(raw_values) // worker_count)  # rounded up
    result: dict[str, dict[str, str]] = {}
    for chunk_result in executor.map(_normalize_chunk, batched(raw_values, chunk_size), repeat(named_functions)):
        result.update(chunk_result)
    return result


def _max_workers(executor: Executor) -> int:
    # The executors of concurrent.futures only have the private attribute
    for attribute in ("max_workers", "_max_workers"):
        max_workers = getattr(executor, attribute, None)
        if max_workers is not None:
            return max_workers
    raise ValueError(f"{type(executor).__name__} does not expose its max workers, specify worker_count")


def _name_functions(
    functions: Sequence[NormalizationFunction] | Mapping[str, NormalizationFunction],
) -> dict[str, NormalizationFunction]:
    if isinstance(functions, Mapping):
        return dict(functions)
    named = {function.__name__: function for function in functions}
    if len(named) != len(functions):
        raise ValueError("Several functions share the same name, pass a mapping to name them explicitly")
    return named


def _normalize_chunk(
    raw_values: Iterable[str], functions: Mapping[str, NormalizationFunction],
) -> dict[str, dict[str, str]]:
    return {raw: {name: function(raw) for name, function in functions.items()} for raw in raw_values}


def _iter_raw_values(data) -> Iterator[str]:
    """The non null raw addresses of any data supported by normalize_addresses."""
    if isinstance(data, pd.DataFrame):
        for column in ADDRESS_COLUMNS:
            yield from _iter_raw_values(data[column])
        return
    if isinstance(data, (str, Mapping)):
        data = [data]
    for item in data:
        if isinstance(item, Mapping):
            columns = [column for column in ADDRESS_COLUMNS if column in item]
            if not columns:
                raise KeyError(f"Record has none of the address columns {ADDRESS_COLUMNS}")
            values = [item[column] for column in columns]
        else:
            values = [item]
        for value in values:
            if isinstance(value, str):
                yield value
            elif not (pd.api.types.is_scalar(value) and pd.isna(value)):
                raise TypeError(f"Expected a raw address string, got {value!r}")
