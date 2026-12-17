-- =====================================================================
-- unique_address_occurrences.sql
--
-- Builds six deduplicated address tables (value + number of occurrences)
-- from bzk_raw, each normalized a little further than the previous one,
-- then exports them to CSV and prints row counts.
--
-- Source columns stacked into one: ApplicantBirthPlace,
-- ApplicantCurrentAddress, VictimBirthPlace, VictimCurrentAddress,
-- VictimDeathPlace. NULL and empty values are discarded.
--
-- Run with the DuckDB CLI against the database holding bzk_raw:
--   duckdb mydb.duckdb < unique_address_occurrences.sql
--
-- Tables (TEMP: they live only for the session; the CSVs are the output):
--   1 unique_address_occurrences_nfc
--       NFC + strip leading/trailing whitespace
--   2 unique_address_occurrences_collapsed                 (from 1)
--       + collapse runs of spaces/tabs into one space
--   3 unique_address_occurrences_separators_normalized     (from 2)
--       + separators (incl. en/em dashes and quotes) between words -> ", ",
--         strip edge separators, periods + any following separators -> ". ",
--         hyphens + surrounding spaces/quotes -> "-"
--   4 unique_address_occurrences_lowercase_nonumbers       (from 1)
--       lowercase, punctuation/symbols -> space, digits removed,
--       spaces collapsed and stripped
--   5 unique_address_occurrences_german_ascii              (from 1)
--       4 + German transliteration (ae/oe/ue/ss) + strip_accents
--   6 unique_address_occurrences_separators_normalized_german_ascii (from 2)
--       3 + German transliteration + strip_accents
-- =====================================================================

-- ---------------------------------------------------------------------
-- Macros
-- ---------------------------------------------------------------------

-- German transliteration first, then strip_accents (otherwise ä -> a).
-- Case is preserved.
CREATE OR REPLACE TEMP MACRO to_german_ascii(s) AS
  strip_accents(
    replace(replace(replace(replace(replace(replace(replace(
      s,
      'ä', 'ae'), 'ö', 'oe'), 'ü', 'ue'), 'ß', 'ss'),
      'Ä', 'Ae'), 'Ö', 'Oe'), 'Ü', 'Ue'));

-- Separator normalization. Separators:
--   , ; : / \ ( ) [ ] { } |   en/em dashes   double, low and angle quotes
--   apostrophes / single quotes, except directly between two letters or digits
--   (Cote d'Or, Giv'at), where they are part of the word
-- The plain hyphen "-" is not a separator because it also joins words; only the
-- spaces and quotes around it are removed. Separators right after a period are
-- dropped ("Str., Berlin" -> "Str. Berlin").

-- One pass over the separators between words. Each run becomes the placeholder
-- chr(1), which the pattern cannot re-match. The three alternatives are a run
-- starting with whitespace, with a regular separator, or with an apostrophe
-- that is followed by more separators/whitespace.
CREATE OR REPLACE TEMP MACRO mark_separators(s) AS
  regexp_replace(
    s,
    '([\p{L}\p{N}])(?:\s+[,;:/\\()\[\]{}|–—"„“”‚«»‹›''’‘`´]|[,;:/\\()\[\]{}|–—"„“”‚«»‹›]|[''’‘`´][\s,;:/\\()\[\]{}|–—"„“”‚«»‹›''’‘`´])[\s,;:/\\()\[\]{}|–—"„“”‚«»‹›''’‘`´]*([\p{L}\p{N}])',
    '\1' || chr(1) || '\2', 'g');

-- A match consumes its right-hand word character, so adjacent matches
-- (a , b , c) need a second pass.
CREATE OR REPLACE TEMP MACRO norm_separators(s) AS
  regexp_replace(                                    -- trim whitespace left by the period rule
    regexp_replace(                                  -- hyphen + surrounding spaces/quotes -> "-"
      regexp_replace(                                -- period(s) + any following separators -> ". "
        regexp_replace(                              -- strip edge separators
          replace(mark_separators(mark_separators(s)), chr(1), ', '),
          '^[\s,;:/\\()\[\]{}|–—"„“”‚«»‹›''’‘`´]+|[\s,;:/\\()\[\]{}|–—"„“”‚«»‹›''’‘`´]+$', '', 'g'),
        '[\s"„“”‚«»‹›''’‘`´]*\.[\s.,;:/\\()\[\]{}|–—"„“”‚«»‹›''’‘`´]*', '. ', 'g'),
      '[\s"„“”‚«»‹›''’‘`´]*-[\s"„“”‚«»‹›''’‘`´]*', '-', 'g'),
    '^\s+|\s+$', '', 'g');

-- Lowercase-style folding (expects an already lowercased string):
-- punctuation/symbols -> space, remove digits, collapse and strip spaces.
CREATE OR REPLACE TEMP MACRO fold_text(s) AS
  regexp_replace(
    regexp_replace(
      regexp_replace(
        regexp_replace(s, '[\p{P}\p{S}]', ' ', 'g'),
        '\p{N}', '', 'g'),
      '[\s\p{Z}]+', ' ', 'g'),
    '^ | $', '', 'g');

-- ---------------------------------------------------------------------
-- 1) NFC + strip whitespace
-- ---------------------------------------------------------------------
CREATE OR REPLACE TEMP TABLE unique_address_occurrences_nfc AS
WITH stacked AS (
  SELECT regexp_replace(nfc_normalize(place), '^[\s\p{Z}]+|[\s\p{Z}]+$', '', 'g') AS place
  FROM (
    UNPIVOT bzk_raw
    ON ApplicantBirthPlace, ApplicantCurrentAddress, VictimBirthPlace,
       VictimCurrentAddress, VictimDeathPlace
    INTO NAME source_column VALUE place
  )
)
SELECT place, count(*)::BIGINT AS occurrences
FROM stacked
WHERE place <> ''
GROUP BY place
ORDER BY occurrences DESC, place;

-- ---------------------------------------------------------------------
-- 2) + collapse spaces/tabs
-- ---------------------------------------------------------------------
CREATE OR REPLACE TEMP TABLE unique_address_occurrences_collapsed AS
WITH rekeyed AS (
  SELECT regexp_replace(place, '[ \t\p{Zs}]+', ' ', 'g') AS place, occurrences
  FROM unique_address_occurrences_nfc
)
SELECT place, sum(occurrences)::BIGINT AS occurrences
FROM rekeyed
WHERE place <> ''
GROUP BY place
ORDER BY occurrences DESC, place;

-- ---------------------------------------------------------------------
-- 3) + separator normalization
-- ---------------------------------------------------------------------
CREATE OR REPLACE TEMP TABLE unique_address_occurrences_separators_normalized AS
WITH rekeyed AS (
  SELECT norm_separators(place) AS place, occurrences
  FROM unique_address_occurrences_collapsed
)
SELECT place, sum(occurrences)::BIGINT AS occurrences
FROM rekeyed
WHERE place <> ''
GROUP BY place
ORDER BY occurrences DESC, place;

-- ---------------------------------------------------------------------
-- 4) lowercase, punctuation -> space, no digits
-- ---------------------------------------------------------------------
CREATE OR REPLACE TEMP TABLE unique_address_occurrences_lowercase_nonumbers AS
WITH rekeyed AS (
  SELECT fold_text(lower(place)) AS place, occurrences
  FROM unique_address_occurrences_nfc
)
SELECT place, sum(occurrences)::BIGINT AS occurrences
FROM rekeyed
WHERE place <> ''
GROUP BY place
ORDER BY occurrences DESC, place;

-- ---------------------------------------------------------------------
-- 5) 4 + German transliteration + strip_accents
-- ---------------------------------------------------------------------
CREATE OR REPLACE TEMP TABLE unique_address_occurrences_german_ascii AS
WITH rekeyed AS (
  SELECT fold_text(to_german_ascii(lower(place))) AS place, occurrences
  FROM unique_address_occurrences_nfc
)
SELECT place, sum(occurrences)::BIGINT AS occurrences
FROM rekeyed
WHERE place <> ''
GROUP BY place
ORDER BY occurrences DESC, place;

-- ---------------------------------------------------------------------
-- 6) 3 + German transliteration + strip_accents (case preserved)
-- ---------------------------------------------------------------------
CREATE OR REPLACE TEMP TABLE unique_address_occurrences_separators_normalized_german_ascii AS
WITH rekeyed AS (
  SELECT norm_separators(to_german_ascii(place)) AS place, occurrences
  FROM unique_address_occurrences_collapsed
)
SELECT place, sum(occurrences)::BIGINT AS occurrences
FROM rekeyed
WHERE place <> ''
GROUP BY place
ORDER BY occurrences DESC, place;

-- ---------------------------------------------------------------------
-- Export
-- ---------------------------------------------------------------------
COPY (SELECT * FROM unique_address_occurrences_nfc ORDER BY occurrences DESC, place)
  TO 'unique_address_occurrences/unique_address_occurrences_nfc.csv' (HEADER, DELIMITER ',');
COPY (SELECT * FROM unique_address_occurrences_collapsed ORDER BY occurrences DESC, place)
  TO 'unique_address_occurrences/unique_address_occurrences_collapsed.csv' (HEADER, DELIMITER ',');
COPY (SELECT * FROM unique_address_occurrences_separators_normalized ORDER BY occurrences DESC, place)
  TO 'unique_address_occurrences/unique_address_occurrences_separators_normalized.csv' (HEADER, DELIMITER ',');
COPY (SELECT * FROM unique_address_occurrences_lowercase_nonumbers ORDER BY occurrences DESC, place)
  TO 'unique_address_occurrences/unique_address_occurrences_lowercase_nonumbers.csv' (HEADER, DELIMITER ',');
COPY (SELECT * FROM unique_address_occurrences_german_ascii ORDER BY occurrences DESC, place)
  TO 'unique_address_occurrences/unique_address_occurrences_german_ascii.csv' (HEADER, DELIMITER ',');
COPY (SELECT * FROM unique_address_occurrences_separators_normalized_german_ascii ORDER BY occurrences DESC, place)
  TO 'unique_address_occurrences/unique_address_occurrences_separators_normalized_german_ascii.csv' (HEADER, DELIMITER ',');

-- ---------------------------------------------------------------------
-- Counts: distinct values per table, plus total occurrences as a sanity check
-- ---------------------------------------------------------------------
SELECT 'nfc' AS version, count(*) AS distinct_values, sum(occurrences) AS total_occurrences
FROM unique_address_occurrences_nfc
UNION ALL
SELECT 'collapsed', count(*), sum(occurrences) FROM unique_address_occurrences_collapsed
UNION ALL
SELECT 'separators_normalized', count(*), sum(occurrences) FROM unique_address_occurrences_separators_normalized
UNION ALL
SELECT 'lowercase_nonumbers', count(*), sum(occurrences) FROM unique_address_occurrences_lowercase_nonumbers
UNION ALL
SELECT 'german_ascii', count(*), sum(occurrences) FROM unique_address_occurrences_german_ascii
UNION ALL
SELECT 'separators_normalized_german_ascii', count(*), sum(occurrences) FROM unique_address_occurrences_separators_normalized_german_ascii;