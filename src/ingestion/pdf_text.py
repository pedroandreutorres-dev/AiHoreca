"""Utilidades puras de CPU para limpieza tipografica, texto bilingue y deteccion de columnas PDF."""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Optional
import unicodedata

import pymupdf

from src.domain.text_cleaning import (
    BULLETIN_NOISE_RE as _BULLETIN_HEADER_NOISE,
    is_bulletin_noise_line,
)


_THOUSANDS_SPACE_RE = re.compile(r"(?<!\d)(\d{1,2})(?:\.\s+|\s+\.)(\d{3},\d{2})\b")


_HEADING_PERIOD_SUBTITLE_RE = re.compile(
    r"(?im)^(##{1,2}\s+[^\n]+)\n+(?![#|>\-*])"
    r"(?=(?:del?\s+\d|desde\s+\d|a[ñn]o\s+20[23]\d|vigencia\b|ejercicio\s+20[23]\d|tablas?\s+20[23]\d))"
    r"([^\n]{4,120}\b20[23]\d\b[^\n]{0,30})$"
)


_SPANISH_DECIMALS_RE = re.compile(r"(?<!\d)(?:\d{1,3}(?:\.\d{3})+|\d+),\d{2}\b")


_NON_SPANISH_COOFFICIAL_TOKENS: frozenset[str] = frozenset(
    {
        "eranskina", "artikulua", "kapitulua", "atala", "xedapen", "gehigarria",
        "maila", "mailak", "mailako", "ordu", "orduko", "orduetan",
        "hitzarmen", "hitzarmena", "hitzarmenaren", "hitzarmeneko",
        "kolektiboa", "kolektiboaren", "kolektiboko",
        "langile", "langileen", "langileek", "langileak", "lanbide",
        "soldata", "oinarrizko", "ordain", "ordainduko",
        "zerbitz", "zerbitzaria", "zerbitzariak", "zerbitzu", "zerbitzuak", "zerbitzuen",
        "aparteko", "kapital", "aseguratua", "indargabetua", "zenbatekoa",
        "eta", "edo", "dira", "dute", "baino", "arte", "arteko",
        "urteko", "urtean", "urterako", "hilean", "hileko", "balioa",
        "mantenua", "hirurtekoa", "hirurtekotan", "hirurtekoaren",
        "okupazioak", "lanpostuak", "taldea", "taldeak",
        "kategoria", "kategoriak", "korrelatiboa", "ostalaritzaren", "ostalaritzako",
        "ostatuen", "jatetxe", "sukalde", "sukaldaria", "laguntzailea",
        "eltzezaina", "garbitzailea", "solairu", "egun", "eremu", "funtzionala",
        "antzinatasuna", "antzinatasunik", "gabeko", "gaueko", "lanaren",
        "guztira", "hil", "osoa", "partziala", "kontzeptua", "heriotza",
        "baliaezintasun", "istripuak", "jaiegunaren", "abenduaren", "azpisektoreko",
        "enpresen", "aldirako", "bitarteko", "egindako", "gidaria", "atezaina",
        "zilargintza", "lentzeriako", "plantxako", "joskintzako", "txikiagoa", "handiagoa",
        "lehen", "bigarren", "hirugarren", "laugarren", "bosgarren",
        "annex", "capítol", "treballadors", "conveni", "artigo", "táboa", "traballadores",
    }
)


_SPANISH_LANGUAGE_TOKENS: frozenset[str] = frozenset(
    {
        "anexo", "anexos", "artículo", "articulo", "capítulo", "capitulo",
        "disposición", "disposicion", "nivel", "niveles", "categoría", "categoria",
        "categorías", "categorias", "convenio", "colectivo", "grupo", "profesional",
        "salario", "salariales", "salarios", "ocupaciones", "puestos", "capital",
        "asegurado", "manutención", "manutencion", "trienio", "trienios", "valor",
        "mensual", "anual", "antigüedad", "antiguedad", "camarero", "camarera",
        "cocinero", "ayudante", "marmitón", "pinche", "limpieza",
        "del", "las", "los", "para", "con", "por", "sobre", "entre", "hasta", "según", "segun",
        "servicios", "extraordinarios", "extraordinarias", "trabajo", "trabajadores",
        "trabajadoras", "días", "dias", "horas", "hora", "año", "años", "mes",
        "completa", "parcial", "nocturnidad", "nocturno", "festivo", "festivos",
        "diciembre", "extinto", "hostelería", "hosteleria", "alojamientos",
        "restauración", "restauracion", "gastos", "mantenimiento", "administración",
        "administracion", "recepción", "recepcion", "muerte", "accidente",
        "enfermedad", "invalidez", "conductor", "portero", "correlativa", "tablas",
    }
)


def _normalize_unicode_spaces(text: str) -> str:
    """Normaliza espacios tipográficos Unicode, ligaduras de fuentes PDF, caracteres de control y guiones blandos."""
    cleaned = re.sub(r"[\u2000-\u200b\u00a0\ufffe\uffff]+", " ", text or "")
    cleaned = cleaned.replace("\x03", " ")
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", cleaned)
    cleaned = (
        cleaned.replace("\u019f", "ti")
        .replace("\u01a1", "tí")
        .replace("\u0372", "-")
        .replace("\uf0de", "fi")
        .replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
    )
    # Une cortes silábicos de fin de línea con guion blando antes de convertir guiones aislados en raya (–).
    cleaned = re.sub(r"\xad[ \t]*\r?\n[ \t]*", "", cleaned)
    # Conserva como raya (–) el carácter U+00AD cuando actúa como símbolo de "sin importe" al final de puntos o espacios.
    cleaned = re.sub(r"(?:(?<=^)|(?<=\s)|(?<=\.))\xad(?=\s|$)", "–", cleaned)
    return cleaned.replace("\xad", "")


def _is_coofficial_non_spanish_text(text: str) -> bool:
    """Clasifica determinísticamente si un bloque está redactado en lengua cooficial distinta del castellano."""
    cleaned = _normalize_unicode_spaces(text).lower()
    tokens = re.findall(r"[a-záéíóúüñ]{2,}", cleaned)
    if not tokens:
        return False
    non_es_score = sum(1 for tok in tokens if tok in _NON_SPANISH_COOFFICIAL_TOKENS)
    es_score = sum(1 for tok in tokens if tok in _SPANISH_LANGUAGE_TOKENS)
    return (non_es_score >= 2 and non_es_score > es_score) or (
        non_es_score >= 1 and es_score == 0 and len(tokens) <= 4
    )


def _normalize_spanish_thousands(text: str) -> str:
    """Corrige artefactos tipográficos (`1. 623,07`, `1 .623,07`, `1,257,36`) -> `1.623,07`."""
    fixed = _THOUSANDS_SPACE_RE.sub(r"\1.\2", text)
    return re.sub(r"(?<!\d)(\d{1,2}),(\d{3},\d{2})\b", r"\1.\2", fixed)


def _merge_heading_period_subtitles(text: str) -> str:
    """Fusiona un subtítulo de vigencia anual inmediatamente posterior a un encabezado ##/###."""
    return _HEADING_PERIOD_SUBTITLE_RE.sub(
        lambda m: (
            m.group(0)
            if re.search(r"\b20[23]\d\b", m.group(1))
            else f"{m.group(1).strip()} — {m.group(2).strip()}"
        ),
        text,
    )


def _clean_gemini_markdown_output(text: str) -> str:
    """Elimina cercos ```markdown residuales, artefactos HTML menores, fusiona vigencias y normaliza millares."""
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:markdown|md)?\s*\n", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n```\s*$", "", cleaned)
    cleaned = re.sub(r"(?im)^\s*<div\s+align=[\"']right[\"']>\s*\d+\s*</div>\s*$", "", cleaned)
    cleaned = re.sub(r"(?im)^\s*<br\s*/?>\s*$", "", cleaned)
    cleaned = _merge_heading_period_subtitles(cleaned)
    return _normalize_spanish_thousands(cleaned).strip()


def _count_missing_spanish_decimals(pdf_text: str, md_text: str) -> tuple[int, int, list[str]]:
    """Compara importes decimales españoles `X,XX` entre texto PDF y Markdown extraído."""
    normalized_pdf = _normalize_spanish_thousands(pdf_text or "")
    pdf_cnt = Counter(_SPANISH_DECIMALS_RE.findall(normalized_pdf))
    md_cnt = Counter(_SPANISH_DECIMALS_RE.findall(md_text or ""))
    missing = pdf_cnt - md_cnt
    return sum(missing.values()), sum(pdf_cnt.values()), list(missing.elements())[:8]


def _apply_text_markers(
    text: str,
    start_marker: Optional[str] = None,
    end_marker: Optional[str] = None,
) -> str:
    """Recorta texto por marcadores opcionales de inicio/fin al principio de su línea."""
    result = text
    if start_marker:
        match_start = re.search(re.escape(start_marker), result, re.IGNORECASE)
        if match_start:
            line_start = result.rfind("\n", 0, match_start.start())
            result = result[line_start + 1 if line_start != -1 else 0 :]
    if end_marker:
        match_end = re.search(re.escape(end_marker), result, re.IGNORECASE)
        if match_end:
            line_start = result.rfind("\n", 0, match_end.start())
            result = result[: line_start if line_start != -1 else 0]
    return result


_MARGIN_STRUCTURAL_PROTECT_RE = re.compile(
    r"(?i)^(?:#{1,4}\s*)?(?:art[íi]culo|artigo|article|art\.|cap[íi]tulo|cap[íi]tol|t[íi]tulo|anexo|annex|disposici[óo]n|tabla|t[áa]boa|taula|secci[óo]n)\b"
)


def normalize_pdf_margin_signature(line: str) -> str:
    """Normaliza una línea candidata a cabecera/pie de página colapsando números y acentos."""
    stripped = re.sub(r"\s+", " ", (line or "").strip())
    if not stripped or (stripped.startswith("|") and stripped.endswith("|")):
        return ""
    if _MARGIN_STRUCTURAL_PROTECT_RE.match(stripped):
        return ""
    nfkd = unicodedata.normalize("NFKD", stripped.lower())
    plain = "".join(c for c in nfkd if not unicodedata.combining(c))
    return re.sub(r"\d+", "#", plain).strip()


def detect_repeated_pdf_margin_signatures(
    pages_texts: list[str],
    *,
    margin_depth: int = 3,
    min_pages: int = 4,
    min_page_ratio: float = 0.30,
) -> set[str]:
    """Detecta estadísticamente cabeceras/pies repetidos en >= `min_page_ratio` páginas del PDF."""
    if len(pages_texts) < min_pages:
        return set()
    doc_freq: Counter[str] = Counter()
    for page_text in pages_texts:
        non_empty = [ln.strip() for ln in (page_text or "").splitlines() if ln.strip()]
        if not non_empty:
            continue
        candidates = non_empty[:margin_depth] + (
            non_empty[-margin_depth:] if len(non_empty) > margin_depth else []
        )
        page_sigs = {
            sig
            for cand in candidates
            if len(sig := normalize_pdf_margin_signature(cand)) >= 6
        }
        doc_freq.update(page_sigs)
    threshold = max(2, math.ceil(len(pages_texts) * min_page_ratio))
    return {sig for sig, cnt in doc_freq.items() if cnt >= threshold}


def strip_repeated_pdf_margins(
    page_text: str,
    repeated_signatures: set[str],
    *,
    margin_depth: int = 3,
) -> str:
    """Elimina de márgenes superior/inferior de página las firmas estadísticas repetidas en el PDF."""
    if not page_text or not repeated_signatures:
        return page_text
    lines = page_text.splitlines()
    non_empty_indices = [idx for idx, ln in enumerate(lines) if ln.strip()]
    if not non_empty_indices:
        return page_text
    margin_indices = set(non_empty_indices[:margin_depth]) | set(non_empty_indices[-margin_depth:])
    kept = [
        ln
        for idx, ln in enumerate(lines)
        if not (
            idx in margin_indices
            and (sig := normalize_pdf_margin_signature(ln)) in repeated_signatures
            and sig
        )
    ]
    return "\n".join(kept)


def _format_plain_page_to_markdown(page_text: str) -> str:
    """Formatea en CPU una página de texto articulado eliminando ruido genérico de boletín oficial."""
    normalized_text = _normalize_unicode_spaces(page_text)
    raw_lines = normalized_text.splitlines()
    merged_lines: list[str] = []
    idx = 0
    while idx < len(raw_lines):
        curr = raw_lines[idx].strip()
        if re.fullmatch(r"(?i)(?:art[íi]culo|artigo|article)", curr) and idx + 1 < len(raw_lines):
            nxt = raw_lines[idx + 1].strip()
            if re.fullmatch(
                r"(?i)\d+(?:\s*(?:º|\.º|BIS|TER|QUATER|bis|ter|quater))?\.?(?:\s+.*)?",
                nxt,
            ):
                combined = f"{curr} {nxt}".strip()
                consumed = 2
                if idx + 2 < len(raw_lines):
                    nxt2 = raw_lines[idx + 2].strip()
                    if (
                        nxt2
                        and len(nxt2) <= 60
                        and nxt2 == nxt2.upper()
                        and any(ch.isalpha() for ch in nxt2)
                        and not is_bulletin_noise_line(nxt2, include_standalone_territory_banners=True)
                        and not re.match(
                            r"(?i)^(?:art[íi]culo|artigo|article|cap[íi]tulo|t[íi]tulo|anexo|disposici[óo]n)\b",
                            nxt2,
                        )
                    ):
                        combined = f"{combined} {nxt2}".strip()
                        consumed = 3
                merged_lines.append(combined)
                idx += consumed
                continue
        merged_lines.append(raw_lines[idx])
        idx += 1

    cleaned_lines: list[str] = []

    for line in merged_lines:
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        if is_bulletin_noise_line(stripped, include_standalone_territory_banners=True):
            continue
        if re.fullmatch(r"\d{1,5}", stripped):
            continue

        # Formatear encabezados estructurales jurídicos (exigiendo mayúscula inicial para no promocionar frases partidas)
        if re.fullmatch(r"A\s{1,3}N\s{1,3}E\s{1,3}X\s{1,3}O", stripped):
            cleaned_lines.append("\n## ANEXO\n")
        elif re.fullmatch(r"DISPOSICIONES\s+(?:ADICIONALES|TRANSITORIAS|DEROGATORIAS|FINALES)", stripped):
            cleaned_lines.append(f"\n## {stripped}\n")
        elif re.match(
            r"^(?:CAP[ÍI]TULO|Cap[íi]tulo|T[ÍI]TULO|T[íi]tulo|ANEXO|Anexo)\s+(?!d[ée]cimo\b)[IVXLCDM0-9]+(?![IVXLCDM0-9])(?!\s*(?:,|(?i:del?\s+(?:presente\s+|vigente\s+|actual\s+|citado\s+)?(?:convenio|estatuto|real\s+decreto|ley)\b|de\s+este\s+convenio\b)))",
            stripped,
        ):
            cleaned_lines.append(f"\n## {stripped}\n")
        elif re.match(
            r"^(?:Art[íi]culo|ART[ÍI]CULO|Artigo|ARTIGO|Article|ARTICLE|Art\.|ART\.)(?:\.-|\.|:)?\s*\d+(?!\d)(?!\s*(?:º|\.º)?\s+(?:ET\b|del?\s+(?:vigente\s+|presente\s+)?(?:Estatuto|Real\s+Decreto|convenio|Ley)))",
            stripped,
        ):
            inline_art = re.match(
                r"^((?:Art[íi]culo|ART[ÍI]CULO|Artigo|ARTIGO|Article|ARTICLE|Art\.|ART\.)(?:\.-|\.|:)?\s*\d+(?:\s*(?:º|\.º))?(?:\s*(?:bis|ter|quater))?\s*(?:\.-|\.|:)?\s+[^.\n]{3,95}\.)\s+([A-ZÁÉÍÓÚÑ¿¡].{15,})$",
                stripped,
            )
            if inline_art:
                cleaned_lines.append(f"\n### {inline_art.group(1).strip()}\n")
                cleaned_lines.append(inline_art.group(2).strip())
            else:
                cleaned_lines.append(f"\n### {stripped}\n")
        elif (
            len(stripped) <= 120
            and stripped.startswith(("DISPOSICIÓN", "Disposición"))
            and re.match(
                r"^(?:DISPOSICI[ÓO]N|Disposici[óo]n)\s+(?:ADICIONAL|Adicional|TRANSITORIA|Transitoria|DEROGATORIA|Derogatoria|FINAL|Final)\s+(?:[ÚU]NICA|[ÚU]nica|PRIMEIRA|Primeira|PRIMERA|Primera|SEGUNDA|Segunda|TERCEIRA|Terceira|TERCERA|Tercera|CUARTA|Cuarta|QUINTA|Quinta|SEXTA|Sexta|S[ÉE]PTIMA|S[ée]ptima|OCTAVA|Octava|NOVENA|Novena|D[ÉE]CIMA|D[ée]cima|\d+[ªº]?)\b(?![,;])",
                stripped,
            )
            and not re.search(
                r"(?i)\bdel?\s+(?:presente\s+|vigente\s+|citado\s+)?(?:convenio|estatuto|real\s+decreto|ley)\b",
                stripped,
            )
        ):
            cleaned_lines.append(f"\n### {stripped}\n")
        elif (
            stripped == stripped.upper()
            and re.match(
                r"^(?:T[ÁA]BOAS?\s+SALARIA(?:IS|LES)\.?\b[^\n]*|TABLAS?\s+SALARIAL(?:ES)?\s+20[2-9]\d\b[^\n]*|SALARIO\s+BASE\s+(?:MENSUAL|ANUAL)\s+20[2-9]\d\b[^\n]*|HORAS?\s+EXTRAS?\s+20[2-9]\d\b[^\n]*|INCREMENTO\s+20[2-9]\d\b[^\n]*)$",
                stripped,
            )
        ):
            cleaned_lines.append(f"\n### {stripped}\n")
        elif (
            len(stripped) <= 90
            and not stripped.endswith(".")
            and re.match(
                r"^(?:Tabla(?:s)?\s+salarial(?:es)?|TABLA(?:S)?\s+SALARIAL(?:ES)?|T[áa]boa(?:s)?\s+salarial(?:is|es)?|T[ÁA]BOA(?:S)?\s+SALARIA(?:IS|LES)?)\b[^\n]*\b20[2-9]\d\b[^\n]*$",
                stripped,
            )
        ):
            cleaned_lines.append(f"\n### {stripped}\n")
        elif (
            len(stripped) <= 95
            and re.match(
                r"^(?:\d+\.-?\s+(?:Descripci[óo]n|Niveles|Categor[íi]as|Actualizaci[óo]n|Tablas?|Pluses|Retribuciones|Complementos|Salarios?)\b[^\n]*|(?:Pluses|Complementos|Retribuciones)\s+(?:para\s+(?:los\s+)?a[ñn]os?\s+)?20[2-9]\d\b[^\n]*)$",
                stripped,
                flags=re.IGNORECASE,
            )
        ):
            cleaned_lines.append(f"\n### {stripped}\n")
        else:
            cleaned_lines.append(stripped)

    return "\n".join(cleaned_lines)


def _is_scanned_page(page: pymupdf.Page, min_chars: int = 80) -> bool:
    """Detecta si una página carece de capa de texto útil y contiene imágenes escaneadas."""
    text_len = len(page.get_text("text").strip())
    return text_len < min_chars and bool(page.get_images())


def _extract_bilingual_right_es_page_text(
    page: pymupdf.Page,
    exclude_rects: Optional[list[pymupdf.Rect]] = None,
) -> str:
    """Extrae únicamente el texto en castellano (columna derecha y bloques/tablas anchos en castellano) de páginas bilingües."""
    page_width = float(page.rect.width or 0.0)
    page_height = float(page.rect.height or 0.0)
    if page_width <= 0.0:
        return _normalize_unicode_spaces(page.get_text("text"))

    mid_x = page_width / 2.0
    y_top = 34.0
    y_bot = page_height - 24.0 if page_height > 80.0 else page_height
    x_right_margin = page_width - 26.0 if page_width > 100.0 else page_width

    effective_exclude = exclude_rects
    if effective_exclude is None:
        auto_exclude: list[pymupdf.Rect] = []
        try:
            finder = page.find_tables()
            for t in (finder.tables if finder and finder.tables else []):
                tr = pymupdf.Rect(t.bbox)
                if (
                    (tr.x1 - tr.x0) >= page_width * 0.55
                    and tr.x0 < mid_x - 12.0
                    and tr.x1 > mid_x + 12.0
                ):
                    tbl_txt = _normalize_unicode_spaces(page.get_text("text", clip=tr))
                    if _is_coofficial_non_spanish_text(tbl_txt):
                        auto_exclude.append(tr)
        except Exception:
            pass
        effective_exclude = auto_exclude

    dict_data = page.get_text("dict")
    items: list[tuple[float, float, str]] = []

    for blk in dict_data.get("blocks", []):
        if blk.get("type") != 0:
            continue
        bx0, by0, bx1, by1 = [float(v) for v in blk.get("bbox", (0, 0, 0, 0))]
        if by1 <= y_top or by0 >= y_bot or bx0 >= x_right_margin:
            continue
        cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
        if effective_exclude and any(
            r.x0 - 2.0 <= cx <= r.x1 + 2.0 and r.y0 - 2.0 <= cy <= r.y1 + 2.0
            for r in effective_exclude
        ):
            continue

        raw_lines = blk.get("lines", [])
        if not raw_lines:
            continue

        # Descarta bloque completo en columna izquierda
        if bx1 <= mid_x + 12.0:
            continue

        is_wide = (bx1 - bx0) >= page_width * 0.50 and bx0 < mid_x - 12.0 and bx1 > mid_x + 12.0
        if is_wide:
            # Detectar caso de fórmulas o columnas paralelas mezcladas por PyMuPDF en el mismo bloque (ej. izquierda euskera / derecha castellano)
            left_lines: list[tuple[float, float, str]] = []
            right_lines: list[tuple[float, float, str]] = []
            for ln in raw_lines:
                lx0, ly0, lx1, ly1 = [float(v) for v in ln["bbox"]]
                ltxt = _normalize_unicode_spaces("".join(sp.get("text", "") for sp in ln.get("spans", []))).strip()
                if not ltxt or is_bulletin_noise_line(ltxt, include_standalone_territory_banners=True):
                    continue
                if lx1 <= mid_x - 5.0:
                    left_lines.append((ly0, lx0, ltxt))
                elif lx0 >= mid_x - 12.0:
                    right_lines.append((ly0, lx0, ltxt))
            if left_lines and right_lines and _is_coofficial_non_spanish_text(" ".join(t for _, _, t in left_lines)):
                kept_lines = [t for _, _, t in sorted(right_lines)]
                joined = "\n".join(kept_lines).strip()
                if joined:
                    items.append((by0, mid_x, joined))
                continue

            full_txt = "\n".join(
                _normalize_unicode_spaces("".join(sp.get("text", "") for sp in ln.get("spans", []))).strip()
                for ln in raw_lines
            ).strip()
            if not full_txt or _is_coofficial_non_spanish_text(full_txt):
                continue

        clean_blk_lines: list[str] = []
        for ln in raw_lines:
            lx0, ly0 = float(ln["bbox"][0]), float(ln["bbox"][1])
            if lx0 >= x_right_margin:
                continue
            ltxt = _normalize_unicode_spaces("".join(sp.get("text", "") for sp in ln.get("spans", []))).strip()
            if not ltxt:
                continue
            if is_bulletin_noise_line(ltxt, include_standalone_territory_banners=True):
                continue
            if re.fullmatch(r"\d{1,5}", ltxt) and (
                ly0 <= 60.0 or ly0 >= page_height - 55.0 or len(raw_lines) == 1
            ):
                continue
            clean_blk_lines.append(ltxt)

        if clean_blk_lines:
            joined_blk = "\n".join(clean_blk_lines)
            if _is_coofficial_non_spanish_text(joined_blk):
                continue
            items.append((by0, bx0, joined_blk))

    items.sort(key=lambda it: (round(it[0], 1), round(it[1], 1)))
    return "\n\n".join(txt for _, _, txt in items if txt.strip())


def _extract_double_column_page_text(page: pymupdf.Page) -> str:
    """Extrae texto respetando el orden columna izquierda -> columna derecha en boletines a 2 columnas.

    Mantiene encabezados/pies de ancho completo en su posición relativa y revierte al texto plano
    si la página no muestra bloques separados en ambas mitades.
    """
    blocks = [
        b
        for b in page.get_text("blocks")
        if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
    ]
    if not blocks:
        return ""

    page_width = float(page.rect.width or 0.0)
    if page_width <= 0.0:
        return _normalize_unicode_spaces(page.get_text("text"))

    mid_x = page_width / 2.0
    wide_blocks: list[tuple] = []
    left_blocks: list[tuple] = []
    right_blocks: list[tuple] = []

    for block in blocks:
        x0, y0, x1, y1 = float(block[0]), float(block[1]), float(block[2]), float(block[3])
        block_width = x1 - x0
        if block_width >= page_width * 0.55 and x0 < mid_x - 15.0 and x1 > mid_x + 15.0:
            wide_blocks.append(block)
        elif (x0 + x1) / 2.0 < mid_x:
            left_blocks.append(block)
        else:
            right_blocks.append(block)

    if not left_blocks or not right_blocks:
        return _normalize_unicode_spaces(page.get_text("text"))

    left_blocks.sort(key=lambda b: (round(float(b[1]), 1), round(float(b[0]), 1)))
    right_blocks.sort(key=lambda b: (round(float(b[1]), 1), round(float(b[0]), 1)))

    col_top_y = min(float(left_blocks[0][1]), float(right_blocks[0][1]))
    col_bottom_y = max(float(left_blocks[-1][3]), float(right_blocks[-1][3]))

    top_wide: list[tuple] = []
    mid_wide: list[tuple] = []
    bottom_wide: list[tuple] = []
    for wb in sorted(wide_blocks, key=lambda b: (round(float(b[1]), 1), round(float(b[0]), 1))):
        if float(wb[3]) <= col_top_y + 5.0:
            top_wide.append(wb)
        elif float(wb[1]) >= col_bottom_y - 5.0:
            bottom_wide.append(wb)
        else:
            mid_wide.append(wb)

    ordered = [*top_wide, *left_blocks, *mid_wide, *right_blocks, *bottom_wide]
    return "\n".join(str(b[4]).strip() for b in ordered)
