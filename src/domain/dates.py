"""Catálogo multilingüe (ES/CA/GL/EU) de meses y extractores de rangos/menciones de fechas."""

from __future__ import annotations

from datetime import date
import re

MULTILINGUAL_MONTHS: dict[str, int] = {
    # Español
    "ene": 1, "enero": 1,
    "feb": 2, "febrero": 2,
    "mar": 3, "marzo": 3,
    "abr": 4, "abril": 4,
    "may": 5, "mayo": 5,
    "jun": 6, "junio": 6,
    "jul": 7, "julio": 7,
    "ago": 8, "agosto": 8,
    "sep": 9, "sept": 9, "septiembre": 9, "setiembre": 9,
    "oct": 10, "octubre": 10,
    "nov": 11, "noviembre": 11,
    "dic": 12, "diciembre": 12,
    # Catalán / Valenciano (incl. abreviaturas)
    "gen": 1, "gener": 1,
    "febrer": 2,
    "març": 3, "marc": 3,
    "mai": 5, "maig": 5,
    "juny": 6,
    "juliol": 7,
    "agost": 8,
    "set": 9, "setembre": 9,
    "novembre": 11,
    "des": 12, "desembre": 12,
    # Gallego (las compartidas abr/agost ya están)
    "xaneiro": 1, "xan": 1,
    "febreiro": 2,
    "maio": 5,
    "xuño": 6, "xuno": 6, "xuñ": 6,
    "xullo": 7, "xul": 7,
    "setembro": 9,
    "outubro": 10, "out": 10,
    "novembro": 11,
    "decembro": 12,
    # Euskera (raíz + formas con artículo/genitivo habituales en boletines y convenios)
    "urtarril": 1, "urtarrila": 1, "urtarrilaren": 1, "urtarrilak": 1, "urt": 1,
    "otsail": 2, "otsaila": 2, "otsailaren": 2, "otsailak": 2, "ots": 2,
    "martxo": 3, "martxoa": 3, "martxoaren": 3, "martxoak": 3,
    "apiril": 4, "apirila": 4, "apirilaren": 4, "apirilak": 4, "api": 4,
    "maiatz": 5, "maiatza": 5, "maiatzaren": 5, "maiatzak": 5,
    "ekain": 6, "ekaina": 6, "ekainaren": 6, "ekainak": 6, "eka": 6,
    "uztail": 7, "uztaila": 7, "uztailaren": 7, "uztailak": 7, "uzt": 7,
    "abuztu": 8, "abuztua": 8, "abuztuaren": 8, "abuztuak": 8, "abu": 8,
    "irail": 9, "iraila": 9, "irailaren": 9, "irailak": 9, "ira": 9,
    "urri": 10, "urria": 10, "urriaren": 10, "urriak": 10, "urr": 10,
    "azaro": 11, "azaroa": 11, "azaroaren": 11, "azaroak": 11, "aza": 11,
    "abendu": 12, "abendua": 12, "abenduaren": 12, "abenduak": 12, "abe": 12,
}

_BASQUE_MONTHS: dict[str, int] = {
    k: v
    for k, v in MULTILINGUAL_MONTHS.items()
    if k.startswith((
        "urt", "ots", "martx", "apir", "maiatz", "ekain",
        "uzt", "abuzt", "irail", "urri", "azar", "abend",
    ))
}

MULTILINGUAL_MONTH_PATTERN: str = "|".join(
    sorted((re.escape(k) for k in MULTILINGUAL_MONTHS), key=len, reverse=True)
)
_BASQUE_MONTH_PATTERN: str = "|".join(
    sorted((re.escape(k) for k in _BASQUE_MONTHS), key=len, reverse=True)
)

_ROMANCE_PREP_RE = r"(?:de(?:l)?\s+|d['’]\s*|l['’]\s*)?"
_RANGE_CONN_RE = r"(?:[-–—]|\b(?:ao?|al?|hasta(?:\s+el)?|fins(?:\s+(?:a(?:l)?|el))?|at[ae](?:\s+o)?|i)\b)"
_OPT_ARTICLE_RE = r"(?:(?:el|la|o|a)\s+|l['’]\s*)?"

_ROMANCE_MONTH_RANGE_RE = re.compile(
    rf"(?i)(?:{_OPT_ARTICLE_RE})\b(\d{{1,2}})\s*{_ROMANCE_PREP_RE}({MULTILINGUAL_MONTH_PATTERN})\b"
    rf"(?:\s*{_ROMANCE_PREP_RE}(20[2-9]\d|[2-9]\d))?"
    rf"\s*{_RANGE_CONN_RE}\s*"
    rf"(?:{_OPT_ARTICLE_RE})(\d{{1,2}})\s*{_ROMANCE_PREP_RE}({MULTILINGUAL_MONTH_PATTERN})\b"
    rf"(?:\s*{_ROMANCE_PREP_RE}(20[2-9]\d|[2-9]\d))?\b"
)

_BASQUE_MONTH_RANGE_RE = re.compile(
    rf"(?i)\b(?:(20[2-9]\d)(?:e?ko)?\s+)?({_BASQUE_MONTH_PATTERN})\s+(\d{{1,2}})(?:a?tik|etik|an|a)?\s*"
    rf"(?:[-–—]|\s+)"
    rf"(?:(20[2-9]\d)(?:e?ko)?\s+)?({_BASQUE_MONTH_PATTERN})\s+(\d{{1,2}})(?:e?ra|era|a(?:\s+arte)?|arte)?\b"
)

_NUMERIC_DATE_RANGE_RE = re.compile(
    r"(?i)\b(\d{1,2})[/.-](\d{1,2})[/.-](20[2-9]\d|[2-9]\d)\b"
    rf"\s*{_RANGE_CONN_RE}\s*"
    rf"(?:{_OPT_ARTICLE_RE})(\d{{1,2}})[/.-](\d{{1,2}})[/.-](20[2-9]\d|[2-9]\d)\b"
)

EXPLICIT_DATE_MENTION_RE = re.compile(
    rf"(?i)(?:\b\d{{1,2}}\s*(?:de\s+|d['’]\s*)?(?:{MULTILINGUAL_MONTH_PATTERN})\b"
    rf"|\b(?:{_BASQUE_MONTH_PATTERN})\s+\d{{1,2}}(?:a|an|etik|era|ra)?\b)"
)


def _norm_year(raw_y: str) -> int:
    y = int(raw_y)
    return y + 2000 if y < 100 else y


def extract_date_spans(surface: str) -> list[tuple[date, date]]:
    """Extrae rangos de fechas [inicio, fin] en texto español, catalán, gallego, euskera o numérico."""
    found: list[tuple[date, date]] = []
    if not surface:
        return found

    for m in _ROMANCE_MONTH_RANGE_RE.finditer(surface):
        d1, m1_s, y1_s, d2, m2_s, y2_s = m.groups()
        if not y2_s:
            continue
        m1 = MULTILINGUAL_MONTHS.get(m1_s.lower(), 0)
        m2 = MULTILINGUAL_MONTHS.get(m2_s.lower(), 0)
        y2 = _norm_year(y2_s)
        y1 = _norm_year(y1_s) if y1_s else (y2 - 1 if m1 > m2 else y2)
        try:
            dt1, dt2 = date(y1, m1, int(d1)), date(y2, m2, int(d2))
            if dt1 <= dt2:
                found.append((dt1, dt2))
        except ValueError:
            continue

    for m in _BASQUE_MONTH_RANGE_RE.finditer(surface):
        y1_s, m1_s, d1, y2_s, m2_s, d2 = m.groups()
        if not y2_s and not y1_s:
            continue
        m1 = _BASQUE_MONTHS.get(m1_s.lower(), 0)
        m2 = _BASQUE_MONTHS.get(m2_s.lower(), 0)
        y2 = _norm_year(y2_s or y1_s)
        y1 = _norm_year(y1_s) if y1_s else (y2 - 1 if m1 > m2 else y2)
        try:
            dt1, dt2 = date(y1, m1, int(d1)), date(y2, m2, int(d2))
            if dt1 <= dt2:
                found.append((dt1, dt2))
        except ValueError:
            continue

    for m in _NUMERIC_DATE_RANGE_RE.finditer(surface):
        d1, m1_s, y1_s, d2, m2_s, y2_s = m.groups()
        try:
            dt1 = date(_norm_year(y1_s), int(m1_s), int(d1))
            dt2 = date(_norm_year(y2_s), int(m2_s), int(d2))
            if dt1 <= dt2:
                found.append((dt1, dt2))
        except ValueError:
            continue

    return found
