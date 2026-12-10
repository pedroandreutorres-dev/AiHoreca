"""Utilidades compartidas y agnósticas para detección de cabeceras, pies y metadatos de boletines oficiales."""

from __future__ import annotations

from functools import lru_cache
import re
import unicodedata

from src.domain.territories import (
    AUTONOMOUS_COMMUNITY_EXPANSION,
    CANONICAL_TERRITORY_MAP,
    PRETTY_TERRITORY_LABELS,
    PRETTY_TERRITORY_TITLES,
)

_WEEKDAY_PAT = (
    r"(?:lunes|luns|martes|mi[ée]rcoles|m[ée]rcores|jueves|xoves|viernes|venres|s[áa]bado|domingo|dilluns|dimarts|dimecres|dijous|divendres|dissabte|diumenge)"
)
_MONTH_PAT = (
    r"(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre|"
    r"xaneiro|febreiro|maio|xu[ñn]o|xullo|setembro|outubro|novembro|decembro|"
    r"gener|febrer|mar[çc]|abril|maig|juny|juliol|agost|setembre|octubre|novembre|desembre)"
)
_SINGLE_CHAR_TOKEN_RE = re.compile(r"^(?:[A-Za-zÁÉÍÓÚÀÈÌÒÙÜÑÇáéíóúàèìòùüñç]|\.)+$")

_SHARED_BULLETIN_NOISE_RE = re.compile(
    r"(?i)^(?:"
    # Cabeceras / pies de boletines oficiales (ES, CA, GL, EU) sin hardcodear provincias
    r"bolet[íi]n\s+oficial\s+de\s+la\s+provincia(?:\s+de\s+[a-záéíóúñ\s]{2,25})?(?:\s*[-–—:,]?\s*(?:n[úuº°]|p[áa]g|fecha|\d).*)?$|"
    r"(?:bolet[íi]n|diari[o]?|butllet[íi])\s+oficial\s+del?\s+(?:principado\s+de\s+\w+|estado\b.*|provincia\s+de\s+.*|comunidad\b.*|regi[óo]n\b.*|ciudad\s+(?:aut[óo]noma\s+)?de\b.*|[a-záéíóúñ\s]{3,25}(?:\s*[-–—:,]\s*|\s+n[úuº°]|\s+fecha\b|$).*)$|"
    r"(?:[a-záéíóúñ]+ko\s+)?aldizkari\s+ofiziala\b.*|"
    r"legislaci[óo]n\s+consolidada$|"
    r"(?:edita\s*:?\s*)?d[ei]putaci[óo]n(?:\s+provincial)?\s+(?:de|da)\s+[a-záéíóúñ]+\s*$|"
    r"edita:\s*d[ei]putaci[óo]n\s+de\s+.*|"
    r"centro\s+de\s+ediciones\s+.*|"
    # Siglas explícitas de boletines oficiales (nunca palabras comunes como bonus/bolsa)
    r"b\.?\s*o\.?\s*p\.?(?:\s+d[ae]\b.*|\s+n[úu]m\.?\b.*|\s+[a-záéíóúñ]{3,15}$|$)|"
    r"(?:bocm|bopz|boppo|bops|bob)(?:-\d+.*)?$|"
    r"n[úu]m\.\s+bop\s+\d+\s+·.*|"
    r"boc\.cantabria\.es.*|"
    r"\*{0,2}#*\s*b\s*<mark>o</mark>\s*\*\*<mark>cm</mark>\*\*.*|"
    # Códigos electrónicos de verificación, depósito legal y firmas digitales
    r"c\.?v\.?e\.?:\s*(?:\d{8}-\d+-\d+|bop[-a-z0-9]+|20[12]\d-\d+).*|"
    r"cve-\d+-\d+.*|"
    r"c[óo]d\.?\s*20[12]\d-\d{3,6}.*|"
    r"(?:e?k\\?cv\s+gao-[a-z0-9-]+.*)|"
    r"c[óo]digo\s+seguro\s+de\s+verificaci[óo]n\s*:.*|"
    r"verificable\s+en\s+https?://\S+.*|"
    r"pode\s+verificar\s+a\s+integridade.*|"
    r"documento\s+firmado\s+electr[óo]nicamente\.?\s+verificable\s+en.*|"
    r"firmado\s+de\s+conformidad\s+con\s+el\s+art\.\s*\d+\s+del\s+reglamento.*|"
    r"dl\s+[a-z]{1,2}\s+\d+-\d+$|"
    r"issn\s+\d{4}-\d{3}[\dx]$|"
    r"https?://\S+\s+d\.?\s*l\.?\s*:?\s*[a-z]{1,3}[\s-]*\d+.*|"
    # URLs, correos institucionales y hosts oficiales genéricos
    r"tel[ée]fonos?:\s*\d.*|"
    r"[a-z0-9._%+-]+@[a-z0-9.-]*dipu[a-z0-9.-]*\.[a-z]{2,}$|"
    r"(?:www|sede|boc)\.[a-z0-9.-]+\.(?:gob|es|gal|cat|eus)(?:/\S*)?$|"
    # Paginación, números de boletín/anuncio, fascículos y secciones
    r"p[áa]gina\s+\d+(?:\s+(?:de\s+(?:\d+|un\s+total\s+de\s+\d+)|/\s*\d+))?$|"
    r"sec\.\s+[ivx]+\.\s+p[áa]g\.\s*\d+.*|"
    r"fasc[íi]culo\s+\d+.*|"
    r"\*{0,2}\[?n[úu]m(?:ero)?\.?\s*\d+\]?(?:\s*(?:[-•]\s*p[áa]gina\s*\d+.*|de\s+\d{1,2}-[ivx]+-\d{4}.*|.*(?:fasc[íi]culo|sec\.\s+[ivx]+|p[áa]g\.?\s*\d+).*)|$)|"
    r"n[º°]\.?\s*\d+\s*[-–—]\s*" + _WEEKDAY_PAT + r"\b.*|"
    r"n[úu]m\.?\s*\d+\s*[-–—]\s*" + _WEEKDAY_PAT + r"\b.*|"
    r"n[úu]m\.$|"
    r"n[úu]mero\s+(?:de\s+anuncio\b.*|\d{6,}$)|"
    r"anuncio\s+publicado\s+en:\s*num\s+bop\b.*|"
    r"20[12]\d/\d{3,6}$|"
    r"\d{1,3}/\d{1,3}$|"
    # Fechas y cabeceras de día sueltas
    rf"{_WEEKDAY_PAT},?\s+\d+\s+de\s+\w+\s+de\s+\d{{4}}$|"
    rf"\d{{1,2}}(?:\s+de)?\s+{_MONTH_PAT}(?:\s+de)?\s+\d{{4}}$|"
    # Mensajes heredados de parsers antiguos
    r"===\s*document\s+parser\s+messages\s*===|"
    r"warning:\s*rapidocr\s+is\s+missing.*"
    r")$"
)

# Reglas adicionales aplicadas durante extracción directa de PDF (no alteran archivos .md ya curados en chunker)
_INGEST_EXTRA_NOISE_RE = re.compile(
    r"(?i)^(?:"
    r"bolet[íi]n\s+oficial(?:\s+d[ae]l?\b.*|$)|"
    r"diari[o]?\s+oficial\s+de\b.*|"
    r"butllet[íi]\s+oficial\s+de\b.*|"
    r"eusko\s+jaurlaritza\b.*|"
    r"edita\s+excma\.?\s+diputaci[óo]n?\s+provincial.*|"
    r"administraci[óo]n:\s*excma\.\s*diputaci[óo]n\s+provincial\b.*|"
    r"(?:de\s+la\s+|provincia\s+de\s+[a-záéíóúüñ\s]{2,25})$|"
    r"b\.?\s*o\.?\s*(?:c\.?\s*m\.?(?:\s+n[úu]m)?|p\.?(?:\|\w+|v-\d+/\d+)?|e)$|"
    r"(?:bocm|bopv|bopso|bome|bocce|bob)-\d+.*|"
    r"bop[a-z]*@\S+$|"
    r"(?:bon\s+\d+,\s*de\b|bocce\s+n[º°o]\.?\s*\d[\d.]*$|bome\s+n[úu]mero\s+\d+.*)|"
    r"(?:bolet[íi]n|art[íi]culo|p[áa]gina):\s*bome-[a-z]-\d+-\d+.*|"
    r"(?:csv|cve|cod\.?\s*verificaci[óo]n|id\s+documento|fecha\s+firma|e-mail):\s*.*|"
    r"cve\s+verificable\s+en\s+https?://.*|"
    r"c[óo]d(?:igo)?\.?\s*(?:de\s+)?(?:seguro\s+de\s+)?(?:validaci[óo]n|verificaci[óo]n)(?:\s*\([^)]+\))?\s*:.*|"
    r"verificar(?:ci[óo]n)?(?:\s+c[óo]digo)?:\s*https?://.*|"
    r"(?:puede\s+realizar\s+la\s+verificaci[óo]n|documento\s+firmado\s+electr[óo]nicamente\b).*|"
    r"(?:este\s+documento\s+(?:es\s+una\s+copia\s+electr[óo]nica|se\s+ha\s+almacenado)|reflejado\s+al\s+margen\s+en\s+la\s+sede).*|"
    r"(?:sede\s+electr[óo]nica:\s*https?://|powered\s+by\s+tcpdf\b|hay\s+varias\s+firmas\s+ilegibles\.?$|firma\s+autom[áa]tica$).*|"
    r"firmado\s+por\s+.*\s+el\s+\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}:\d{2}$|"
    r"el\s+documento\s+consta\s+de\s+\d+\s+p[áa]gina/s\.\s*p[áa]gina\s+\d+\s+de\s+\d+$|"
    r"d\.?\s*l\.?\s*:?\s*[a-z]{1,3}\.?[\s/-]*\d+.*|"
    r"lg\.?:?\s*s\.?s\.?\s*\d+.*|"
    r"(?:https?://\S+|www\.\S+).*|"
    r"p[áa]g\.?\s*(?:\d+(?:\s*(?:de|/)\s*(?:un\s+total\s+de\s+)?\d+)?)?$|"
    r"n[úu.]?m?\.?[º°o]?\s*\d+\s*(?:[·\-–—•|]\s*)" + _WEEKDAY_PAT + r"\b.*|"
    r"n[º°o]\.?\s*\d+\s+(?:p\.\s*\d+$|de\s+\d{1,2}/\d{2}/\d{4}.*|[-•]\s*" + _WEEKDAY_PAT + r"\b.*)|"
    r"n[úu]m(?:ero)?\.?\s*(?:20[12]\d/\d+$|\|\s*zenbakia\b.*)|"
    r"n[º°o]\.?\s*i\.?-\d+$|"
    r"npe:\s*a-\d+-\d+.*|"
    r"anuncio\s+n[úu]mero\s+\d+$|"
    r"(?:\d{1,5}\s*/\s*20[12]\d|20[12]\d-\d{5}|r-20[12]\d{5,7}|iii\.\d{3,5}|\d{15})$|"
    r"(?:[0-9a-f]{16,24}|(?:[0-9a-f]{4}\s+){4}[0-9a-f]{4})$|"
    r"\d{1,2}[-/]\d{1,2}[-/]20[12]\d(?:\s+\d{2}:\d{2}:\d{2})?$|"
    rf"[a-záéíóúüñ]+,\s+{_WEEKDAY_PAT}\b.*|"
    r"_{10,}$|[–—-]\s*\d+\s*[–—-]$|e$"
    r")$"
)

BULLETIN_NOISE_RE = _SHARED_BULLETIN_NOISE_RE


def _compact_spaced_banner(line: str) -> str:
    """Compacta rótulos tipográficos con letras espaciadas ('B O P', 'S E D E   E L E C T R Ó N I C A')."""
    tokens = line.split()
    if len(tokens) < 3:
        return ""
    single_chars = sum(1 for t in tokens if len(t) == 1 and _SINGLE_CHAR_TOKEN_RE.match(t))
    if single_chars < max(3, int(len(tokens) * 0.7)):
        return ""
    return "".join(tokens)


@lru_cache(maxsize=1)
def _known_bare_territory_banners() -> frozenset[str]:
    banners: set[str] = set()
    sources = (
        list(PRETTY_TERRITORY_LABELS.values())
        + list(PRETTY_TERRITORY_TITLES.values())
        + list(AUTONOMOUS_COMMUNITY_EXPANSION.keys())
        + [m for members in AUTONOMOUS_COMMUNITY_EXPANSION.values() for m in members]
        + list(CANONICAL_TERRITORY_MAP.values())
    )
    for raw in sources:
        norm = unicodedata.normalize("NFKD", raw.replace("_", " ").lower())
        norm = "".join(c for c in norm if not unicodedata.combining(c)).strip()
        if norm:
            banners.add(norm)
            banners.add(f"de {norm}")
    return frozenset(banners)


def is_bulletin_noise_line(
    line: str,
    *,
    include_ingest_metadata: bool = True,
    include_standalone_territory_banners: bool = False,
) -> bool:
    """Determina de forma generalista si una línea es ruido de cabecera/pie de boletín oficial."""
    stripped = (line or "").strip()
    if not stripped:
        return False
    if _SHARED_BULLETIN_NOISE_RE.match(stripped):
        return True
    if include_ingest_metadata and _INGEST_EXTRA_NOISE_RE.match(stripped):
        return True
    if include_ingest_metadata:
        compact = _compact_spaced_banner(stripped)
        if compact:
            compact_lower = unicodedata.normalize("NFKD", compact.lower())
            compact_lower = "".join(c for c in compact_lower if not unicodedata.combining(c))
            if (
                compact_lower in {"bop", "bob", "boc", "boa", "bor", "bon", "boe", "dog", "doe", "consell"}
                or "sedeelectronica" in compact_lower
                or "boletinoficial" in compact_lower
                or "diariooficial" in compact_lower
                or "butlletioficial" in compact_lower
            ):
                return True
    if include_standalone_territory_banners and len(stripped) <= 40:
        norm = unicodedata.normalize("NFKD", stripped.lower())
        norm = "".join(c for c in norm if not unicodedata.combining(c)).strip(" .:-")
        if norm in _known_bare_territory_banners():
            return True
    return False
