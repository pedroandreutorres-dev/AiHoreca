"""Extractores CPU de tablas vectoriales, coordenadas y reconstruccion de tablas en PDF."""

from __future__ import annotations

import logging
import re
from typing import Optional

import pymupdf

from src.domain.text_cleaning import is_bulletin_noise_line
from src.ingestion.pdf_text import (
    _SPANISH_DECIMALS_RE,
    _SPANISH_LANGUAGE_TOKENS,
    _count_missing_spanish_decimals,
    _format_plain_page_to_markdown,
    _is_coofficial_non_spanish_text,
    _normalize_spanish_thousands,
    _normalize_unicode_spaces,
)

logger = logging.getLogger(__name__)

def _is_viable_vector_table(table: object) -> bool:
    """Determina si una tabla vectorial detectada por PyMuPDF contiene filas de datos reales."""
    if table.col_count < 2:
        return False
    if table.row_count >= 3:
        return True
    if table.row_count == 2:
        try:
            extracted_cells = [str(c or "") for row in (table.extract() or []) for c in row]
        except Exception:
            return False
        cell_blob = "\n".join(extracted_cells)
        return sum(c.count("\n") for c in extracted_cells) >= 3 and (
            "€" in cell_blob or len(_SPANISH_DECIMALS_RE.findall(cell_blob)) >= 3
        )
    return False


def _page_has_complex_table(page: pymupdf.Page) -> bool:
    """Determina en CPU si una página contiene tablas reales o cuadrículas salariales mediante PyMuPDF."""
    try:
        finder = page.find_tables()
        if finder and any(_is_viable_vector_table(t) for t in finder.tables):
            return True
    except Exception:
        pass
    text = _normalize_unicode_spaces(page.get_text("text"))
    text_sort = _normalize_unicode_spaces(page.get_text("text", sort=True))
    clock_hours_re = re.compile(r"\b\d{1,2},\d{2}\s*h(?:oras?|rs?)?(?=\b|\.)", re.IGNORECASE)
    text_no_hours = clock_hours_re.sub("", text)
    lines = [ln.strip() for ln in text_sort.splitlines() if ln.strip()]
    multi_dec_lines = sum(
        1 for ln in lines if len(_SPANISH_DECIMALS_RE.findall(clock_hours_re.sub("", ln))) >= 2
    )
    if multi_dec_lines >= 3:
        return True
    # Respaldo para tablas salariales sin bordes vectoriales: distinguir listas tabulares cortas de prosa jurídica
    euro_count = text.count("€")
    decimal_amounts = len(_SPANISH_DECIMALS_RE.findall(text_no_hours))
    short_amount_lines = sum(
        1
        for ln in lines
        if len(ln) <= 85
        and re.search(
            r"(?:\d{1,3}(?:\.\d{3})+|\d+),\d{2}\s*(?:€|euros?)?\.?\s*$",
            ln,
            re.IGNORECASE,
        )
    )
    if euro_count < 6 and decimal_amounts < 8 and not (short_amount_lines >= 5 and len(text) < 2500):
        return False
    return short_amount_lines >= 5 or len(text) < 4500


def _has_clean_vector_table_grid(page: pymupdf.Page) -> bool:
    """Verifica en CPU si las tablas de la página tienen rejilla vectorial completa sin celdas colapsadas o fusionadas."""
    try:
        finder = page.find_tables()
        if not finder or not finder.tables:
            return False
        for table in finder.tables:
            if table.col_count < 3 or table.row_count < 3:
                return False
            rows = table.extract()
            if not rows or any(c is None or not str(c).strip() for c in rows[0]):
                return False
            col0_hdr = str(rows[0][0] or "").strip().lower()
            tail_cells = [str(c or "").strip() for c in rows[0][1:]]
            if (
                tail_cells
                and not re.search(
                    r"\b(?:nivel|categor[íi]a|grupo|puesto|concepto|establecimiento|tipo|escala|a[ñn]o|tramo|duraci[óo]n)\b",
                    col0_hdr,
                )
                and all(
                    re.fullmatch(
                        r"(?:\d{1,2}|(?:\d{1,3}(?:\.\d{3})*|\d+),\d{2}(?:\s*(?:\.-)?€)?)",
                        cell,
                    )
                    for cell in tail_cells
                )
            ):
                return False
            for row_obj in table.rows or []:
                non_none_y1 = [float(pymupdf.Rect(c).y1) for c in row_obj.cells if c is not None]
                if len(non_none_y1) >= 2 and (max(non_none_y1) - min(non_none_y1)) > 4.0:
                    return False
            for row in rows:
                for cell in row:
                    if cell and (
                        "\n," in cell
                        or ",\n" in cell
                        or len(_SPANISH_DECIMALS_RE.findall(cell)) >= 2
                        or re.search(r"(?:\d\s+[.,](?:\s+[.,])?|\d€?\s*,)", cell)
                    ):
                        return False
        return True
    except Exception:
        return False


def _extract_clean_vector_table_page_cpu(doc: pymupdf.Document, page_idx: int) -> str:
    """Extrae en CPU mediante pymupdf4llm una página cuya tabla tiene rejilla vectorial limpia."""
    raw_md = _normalize_unicode_spaces(pymupdf4llm.to_markdown(doc, pages=[page_idx]))
    cleaned_lines: list[str] = []
    for line in raw_md.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"_{10,}", stripped):
            continue
        if is_bulletin_noise_line(re.sub(r"[*_#<>\s]+", " ", stripped).strip(), include_standalone_territory_banners=True):
            continue
        if re.fullmatch(r"[*_#\s]*\d{1,5}[*_#\s]*", stripped):
            continue
        cleaned_lines.append(line)
    out = "\n".join(cleaned_lines).strip()
    return _normalize_spanish_thousands(_normalize_unicode_spaces(out))


def _collect_vector_table_raw_rows(
    page: pymupdf.Page,
    table: object,
    *,
    bilingual_right_es: bool = False,
) -> tuple[list[list[str]], list[bool], list[tuple[float, float]]]:
    """Extrae filas y límites X de columnas desde las celdas vectoriales de PyMuPDF."""
    table_rect = pymupdf.Rect(table.bbox)
    table_width = max(1.0, float(table_rect.width or 1.0))
    page_width = float(page.rect.width or 0.0)
    mid_x = page_width / 2.0

    # Si es tabla ancha bilingüe lado-a-lado (columnas izq en lengua cooficial y col der en castellano),
    # conserva solo las columnas derechas en castellano cuando estén claramente separadas por mid_x.
    valid_orig_cols: Optional[list[int]] = None
    if (
        bilingual_right_es
        and page_width > 0.0
        and table_width >= page_width * 0.55
        and table_rect.x0 < mid_x - 12.0
        and table_rect.x1 > mid_x + 12.0
        and table.rows
    ):
        ncols_probe = max((len(r.cells) for r in table.rows), default=0)
        if ncols_probe >= 3:
            col_cxs: dict[int, list[float]] = {c: [] for c in range(ncols_probe)}
            col_texts: dict[int, list[str]] = {c: [] for c in range(ncols_probe)}
            for r in table.rows:
                for ci, cb in enumerate(r.cells):
                    if cb is None:
                        continue
                    cr = pymupdf.Rect(cb)
                    ctxt = _normalize_unicode_spaces(page.get_text("text", clip=cr)).strip()
                    if ctxt:
                        col_cxs[ci].append((cr.x0 + cr.x1) / 2.0)
                        col_texts[ci].append(ctxt)
            left_cols = [
                ci for ci in range(ncols_probe)
                if col_cxs[ci] and (sum(col_cxs[ci]) / len(col_cxs[ci])) < mid_x - 10.0
            ]
            right_cols = [
                ci for ci in range(ncols_probe)
                if col_cxs[ci] and (sum(col_cxs[ci]) / len(col_cxs[ci])) >= mid_x - 15.0
            ]
            if left_cols and right_cols:
                left_blob = " ".join(t for ci in left_cols for t in col_texts[ci])
                right_blob = " ".join(t for ci in right_cols for t in col_texts[ci])
                if _is_coofficial_non_spanish_text(left_blob) and not _is_coofficial_non_spanish_text(right_blob):
                    valid_orig_cols = right_cols

    raw_rows: list[list[str]] = []
    raw_row_segs: list[list[list[tuple[float, str]]]] = []
    cell_x_bounds: list[tuple[float, float]] = []
    row_colspans: list[bool] = []
    active_vspans: dict[int, tuple[float, str]] = {}
    last_row_tails_vspan_end: Optional[float] = None
    for row in table.rows:
        orig_cells = (
            [row.cells[ci] for ci in valid_orig_cols]
            if valid_orig_cols is not None
            else list(row.cells)
        )
        non_none_rects = [pymupdf.Rect(c) for c in orig_cells if c is not None]
        row_ref_y0 = min((float(r.y0) for r in non_none_rects), default=0.0)
        row_ref_y1 = min((float(r.y1) for r in non_none_rects), default=0.0)
        row_ref_cy = (row_ref_y0 + row_ref_y1) / 2.0
        for vci in list(active_vspans):
            if row_ref_cy >= active_vspans[vci][0] - 1.5:
                del active_vspans[vci]

        is_colspan_row = (
            len(orig_cells) >= 2
            and orig_cells[0] is not None
            and all(c is None for c in orig_cells[1:])
            and float(pymupdf.Rect(orig_cells[0]).width) >= (table_width * 0.70 if valid_orig_cols is None else table_width * 0.30)
        )
        col_lines: list[list[tuple[int, str, list[tuple[float, str]]]]] = []
        row_new_vspans: dict[int, float] = {}
        any_multi = False
        for c_pos, cb in enumerate(orig_cells):
            if cb is None:
                col_lines.append([])
                continue
            cell_rect = pymupdf.Rect(cb)
            if (
                not is_colspan_row
                and len(non_none_rects) >= 2
                and float(cell_rect.y1) > row_ref_y1 + 4.0
            ):
                row_new_vspans[c_pos] = float(cell_rect.y1)
            while len(cell_x_bounds) <= c_pos:
                cell_x_bounds.append((float(cell_rect.x0), float(cell_rect.x1)))
            old_x0, old_x1 = cell_x_bounds[c_pos]
            cell_x_bounds[c_pos] = (min(old_x0, float(cell_rect.x0)), max(old_x1, float(cell_rect.x1)))

            query_rect = (
                pymupdf.Rect(
                    max(0.0, cell_rect.x0 - 10.0),
                    cell_rect.y0,
                    cell_rect.x1,
                    cell_rect.y1,
                )
                if (not bilingual_right_es and c_pos == 0)
                else cell_rect
            )
            d = page.get_text("dict", clip=query_rect)
            y_buckets: dict[int, list[tuple[float, float, str]]] = {}
            for blk in d.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for ln in blk.get("lines", []):
                    lx0, ly0, lx1, ly1 = ln["bbox"]
                    cx = (lx0 + lx1) / 2.0
                    cy = (ly0 + ly1) / 2.0
                    if not (
                        query_rect.x0 <= cx <= cell_rect.x1
                        and lx1 >= cell_rect.x0 - 2.0
                        and cell_rect.y0 <= cy <= cell_rect.y1
                    ):
                        continue
                    raw_txt = _normalize_unicode_spaces(
                        "".join(sp.get("text", "") for sp in ln.get("spans", []))
                    )
                    txt = raw_txt.strip()
                    if not txt:
                        continue
                    eff_lx0 = float(lx0)
                    lead_ws = len(raw_txt) - len(raw_txt.lstrip())
                    if lead_ws >= 4 and len(raw_txt) > lead_ws:
                        eff_lx0 = float(lx0) + (lead_ws / len(raw_txt)) * max(0.0, float(lx1) - float(lx0))
                    if bilingual_right_es:
                        stripped_dots = re.sub(r"\.{3,}", " ", txt).strip()
                        if not stripped_dots:
                            continue
                        txt = stripped_dots
                    y_key = round(float(ly0) / 3.0) * 3
                    y_buckets.setdefault(y_key, []).append((eff_lx0, float(lx1), txt))
            ordered: list[tuple[int, str, list[tuple[float, str]]]] = []
            for yk in sorted(y_buckets):
                segs_raw = sorted(y_buckets[yk], key=lambda item: item[0])
                segs_clean: list[tuple[float, str]] = []
                for sx0, _, stxt in segs_raw:
                    # Divide un mismo span que mezcle "etiqueta    valor" separados por líder de puntos o >=4 espacios
                    if bilingual_right_es and re.search(r"\S(?:\.{2,}|\s{4,})\S", stxt):
                        parts = [p.strip() for p in re.split(r"\s{3,}", re.sub(r"\.{2,}", "    ", stxt)) if p.strip()]
                        for pi, pt in enumerate(parts):
                            segs_clean.append((sx0 + (pi * 80.0), pt))
                    else:
                        segs_clean.append((sx0, stxt))
                joined_line = " ".join(t for _, _, t in segs_raw).strip()
                if bilingual_right_es:
                    joined_line = re.sub(r"\s{2,}", " ", joined_line)
                ordered.append((yk, joined_line, segs_clean))
            if len(ordered) >= 2:
                any_multi = True
            col_lines.append(ordered)

        all_ys = sorted({yk for cl in col_lines for yk, _, _ in cl})
        y_clusters: list[list[int]] = []
        for y in all_ys:
            if not y_clusters or y - y_clusters[-1][-1] > 5:
                y_clusters.append([y])
            else:
                y_clusters[-1].append(y)

        multi_col_clusters = sum(
            1
            for clus in y_clusters
            if sum(1 for cl in col_lines if any(yk in clus for yk, _, _ in cl)) >= 2
        )

        if any_multi and multi_col_clusters >= 2:
            last_row_tails_vspan_end = None
            for clus in y_clusters:
                cset = set(clus)
                sub = [" ".join(t for yk, t, _ in cl if yk in cset).strip() for cl in col_lines]
                if not is_colspan_row:
                    for c_pos in range(len(sub)):
                        if (
                            not sub[c_pos]
                            and c_pos < len(orig_cells)
                            and orig_cells[c_pos] is None
                            and c_pos in active_vspans
                            and row_ref_cy < active_vspans[c_pos][0] - 1.5
                        ):
                            sub[c_pos] = active_vspans[c_pos][1]
                sub_segs = [
                    [sg for yk, _, sgs in cl if yk in cset for sg in sgs]
                    for cl in col_lines
                ]
                if any(sub):
                    raw_rows.append(sub)
                    raw_row_segs.append(sub_segs)
                    row_colspans.append(False)
            if (
                raw_rows
                and row_new_vspans
                and (len(raw_rows) > 1 or any(_SPANISH_DECIMALS_RE.search(v) for v in raw_rows[-1]))
            ):
                for vci, y1_end in row_new_vspans.items():
                    if vci < len(raw_rows[-1]) and raw_rows[-1][vci]:
                        active_vspans[vci] = (y1_end, raw_rows[-1][vci])
        else:
            joined = [" ".join(t for _, t, _ in cl).strip() for cl in col_lines]
            joined_segs = [[sg for _, _, sgs in cl for sg in sgs] for cl in col_lines]
            if (
                raw_rows
                and last_row_tails_vspan_end is not None
                and not is_colspan_row
                and not row_colspans[-1]
                and orig_cells
                and orig_cells[0] is not None
                and all(c is None for c in orig_cells[1:])
                and joined[0]
                and row_ref_cy < last_row_tails_vspan_end - 1.5
            ):
                raw_rows[-1][0] = joined[0]
                if joined_segs and raw_row_segs[-1]:
                    raw_row_segs[-1][0] = joined_segs[0]
                last_row_tails_vspan_end = None
                continue

            if not is_colspan_row:
                for c_pos in range(len(joined)):
                    if (
                        not joined[c_pos]
                        and c_pos < len(orig_cells)
                        and orig_cells[c_pos] is None
                        and c_pos in active_vspans
                        and row_ref_cy < active_vspans[c_pos][0] - 1.5
                    ):
                        joined[c_pos] = active_vspans[c_pos][1]

            if any(joined):
                raw_rows.append(joined)
                raw_row_segs.append(joined_segs)
                row_colspans.append(is_colspan_row)
                tail_vspan_ends = [
                    row_new_vspans[ci]
                    for ci in range(1, len(joined))
                    if joined[ci] and ci in row_new_vspans
                ]
                non_empty_tails = sum(1 for ci in range(1, len(joined)) if joined[ci])
                if (
                    not is_colspan_row
                    and not joined[0]
                    and non_empty_tails > 0
                    and len(tail_vspan_ends) == non_empty_tails
                ):
                    last_row_tails_vspan_end = min(tail_vspan_ends)
                else:
                    last_row_tails_vspan_end = None
                if row_new_vspans and (
                    len(raw_rows) > 1 or any(_SPANISH_DECIMALS_RE.search(v) for v in joined)
                ):
                    for vci, y1_end in row_new_vspans.items():
                        if vci < len(joined) and joined[vci]:
                            active_vspans[vci] = (y1_end, joined[vci])
            else:
                last_row_tails_vspan_end = None

    if not raw_rows:
        return [], [], []

    # Divide columnas colapsadas por líder de puntos cuando >=2 sub-columnas están alineadas horizontalmente (ej. Nivel ... Total mes (€))
    if bilingual_right_es and len(raw_rows) >= 3:
        ncols_tmp = max(len(r) for r in raw_rows)
        new_cols_per_row: list[list[str]] = [[] for _ in raw_rows]
        for ci in range(ncols_tmp):
            col_segs_rows = [
                raw_row_segs[ri][ci] if ri < len(raw_row_segs) and ci < len(raw_row_segs[ri]) else []
                for ri in range(len(raw_rows))
            ]
            two_seg_rows = [sgs for sgs in col_segs_rows if len(sgs) == 2 and (sgs[1][0] - sgs[0][0]) >= 35.0]
            can_split = (
                len(two_seg_rows) >= max(2, len(raw_rows) // 2)
                and ci < len(cell_x_bounds)
                and (cell_x_bounds[ci][1] - cell_x_bounds[ci][0]) >= 90.0
            )
            if can_split:
                left_max_x = max(sgs[0][0] for sgs in two_seg_rows)
                right_min_x = min(sgs[1][0] for sgs in two_seg_rows)
                split_x = (left_max_x + right_min_x) / 2.0
                for ri, row in enumerate(raw_rows):
                    sgs = col_segs_rows[ri]
                    val = row[ci] if ci < len(row) else ""
                    if row_colspans[ri] and ci == 0 and all(not c for c in row[1:]):
                        new_cols_per_row[ri].extend([val, ""])
                    elif len(sgs) >= 2 and (sgs[-1][0] - sgs[0][0]) >= 35.0:
                        l_part = " ".join(t for x, t in sgs if x < split_x).strip()
                        r_part = " ".join(t for x, t in sgs if x >= split_x).strip()
                        new_cols_per_row[ri].extend([l_part, r_part])
                    elif len(sgs) == 1:
                        if sgs[0][0] >= split_x:
                            new_cols_per_row[ri].extend(["", sgs[0][1]])
                        else:
                            new_cols_per_row[ri].extend([sgs[0][1], ""])
                    else:
                        new_cols_per_row[ri].extend([val, ""])
            else:
                for ri, row in enumerate(raw_rows):
                    new_cols_per_row[ri].append(row[ci] if ci < len(row) else "")
        raw_rows = new_cols_per_row

    # En tablas bilingües anchos completos que apilan euskera arriba y castellano abajo (ej. Anexo I P31),
    # descarta el bloque inicial en lengua cooficial o toda la tabla si es íntegramente no castellana.
    if bilingual_right_es:
        non_empty_rows_txt = [" ".join(r) for r in raw_rows if any(r)]
        if non_empty_rows_txt and _is_coofficial_non_spanish_text(non_empty_rows_txt[0]):
            spanish_start_idx: Optional[int] = None
            for ri, r in enumerate(raw_rows):
                r_txt = " ".join(r).strip()
                if not r_txt or _is_coofficial_non_spanish_text(r_txt):
                    continue
                es_hits = sum(
                    1
                    for tok in re.findall(r"[a-záéíóúüñ]{2,}", r_txt.lower())
                    if tok in _SPANISH_LANGUAGE_TOKENS
                )
                if es_hits >= 2:
                    spanish_start_idx = ri
                    break
            if spanish_start_idx is None:
                return [], [], []
            raw_rows = raw_rows[spanish_start_idx:]
            row_colspans = row_colspans[spanish_start_idx:]
        else:
            whole_tbl_txt = " ".join(non_empty_rows_txt)
            if _is_coofficial_non_spanish_text(whole_tbl_txt):
                return [], [], []

    ncols = max(len(r) for r in raw_rows)
    padded = [r + [""] * (ncols - len(r)) for r in raw_rows]
    keep_cols = [c for c in range(ncols) if any(r[c] for r in padded)]
    if not keep_cols:
        return [], [], []
    trimmed = [[r[c] for c in keep_cols] for r in padded]
    kept_x_bounds = [
        cell_x_bounds[c] if c < len(cell_x_bounds) else (0.0, 0.0)
        for c in keep_cols
    ]

    # Fusiona columnas adyacentes mutuamente excluyentes provocadas por doble borde/padding interior (~<=12 pt)
    ncols_t = len(trimmed[0]) if trimmed else 0
    if ncols_t >= 2:
        merged_cols_idx: list[int] = []
        merged_x_bounds: list[tuple[float, float]] = []
        col_map: list[list[int]] = []
        c_idx = 0
        while c_idx < ncols_t:
            if (
                c_idx + 1 < ncols_t
                and abs(kept_x_bounds[c_idx + 1][0] - kept_x_bounds[c_idx][0]) <= 12.0
                and all(not (r[c_idx] and r[c_idx + 1]) for r in trimmed)
                and any(r[c_idx] for r in trimmed)
                and any(r[c_idx + 1] for r in trimmed)
            ):
                col_map.append([c_idx, c_idx + 1])
                merged_x_bounds.append(
                    (
                        min(kept_x_bounds[c_idx][0], kept_x_bounds[c_idx + 1][0]),
                        max(kept_x_bounds[c_idx][1], kept_x_bounds[c_idx + 1][1]),
                    )
                )
                c_idx += 2
            else:
                col_map.append([c_idx])
                merged_x_bounds.append(kept_x_bounds[c_idx])
                c_idx += 1
        if len(col_map) < ncols_t:
            trimmed = [
                [next((r[ci] for ci in grp if r[ci]), "") for grp in col_map]
                for r in trimmed
            ]
            kept_x_bounds = merged_x_bounds

    return trimmed, row_colspans, kept_x_bounds


def _escape_md_cell(val: str) -> str:
    return val.replace("|", "/").strip()


def _is_headless_table_start(rows: list[list[str]]) -> bool:
    """Detecta si la primera fila de una matriz extraída ya es sección o fila de datos sin cabecera."""
    if not rows or len(rows[0]) < 2:
        return False
    first = rows[0]
    if first[0].strip() and all(not c.strip() for c in first[1:]):
        return any(
            any(c.strip() for c in r[1:])
            and (
                any(_SPANISH_DECIMALS_RE.search(c) for c in r[1:])
                or all(re.fullmatch(r"\d{1,2}|[IVX]{1,4}", c.strip()) for c in r[1:] if c.strip())
            )
            for r in rows[1:]
        )
    tail = [c.strip() for c in first[1:] if c.strip()]
    if not tail:
        return False
    if any(_SPANISH_DECIMALS_RE.search(c) for c in tail):
        return True
    col0_low = first[0].strip().lower()
    if re.search(
        r"\b(?:nivel|categor[íi]a|grupo|puesto|concepto|establec|tipo|escala|a[ñn]o|tramo|duraci[óo]n|edad|jornada)\b",
        col0_low,
    ):
        return False
    return all(re.fullmatch(r"\d{1,2}", c) for c in tail)


def _synthesize_headless_headers(rows: list[list[str]]) -> list[str]:
    """Genera nombres de columna limpios para tablas partidas o sin cabecera explícita."""
    ncols = len(rows[0])
    if ncols == 2:
        col1_vals = [r[1].strip() for r in rows[:12] if len(r) > 1 and r[1].strip()]
        if any(_SPANISH_DECIMALS_RE.search(v) for v in col1_vals):
            return ["Concepto / Nivel", "Importe (€)"]
        if col1_vals and all(re.fullmatch(r"\d{1,2}|[IVX]{1,4}", v) for v in col1_vals):
            return ["Categoría / Puesto", "Nivel"]
        return ["Concepto / Categoría", "Valor"]
    return ["Categoría / Puesto", *[f"Categoría {idx}" for idx in range(1, ncols)]]


def _collapse_table_headers_and_body(
    trimmed: list[list[str]],
    row_colspans: list[bool],
    *,
    bilingual_right_es: bool = False,
) -> tuple[list[str], list[str], list[list[str]], int]:
    """Colapsa cabeceras jerárquicas multi-fila y normaliza filas con valores monetarios fusionados."""
    banner_headings: list[str] = []
    orig_row_idx = 0
    while (
        len(trimmed) >= 2
        and (orig_row_idx == 0 or row_colspans[0])
        and len(trimmed[0]) >= 2
        and trimmed[0][0]
        and all(not c for c in trimmed[0][1:])
        and not re.match(r"(?i)^(?:[áa]rea\s+funcional|grupo\s+profesional)\b", trimmed[0][0].strip())
        and not (
            not row_colspans[0]
            and any(_SPANISH_DECIMALS_RE.search(c) for c in trimmed[1][1:])
        )
    ):
        banner_title = re.sub(r"(?:\s*-{4,})+\s*$", "", _escape_md_cell(trimmed[0][0])).rstrip(": ").strip()
        banner_headings.append(f"### {banner_title or _escape_md_cell(trimmed[0][0])}")
        trimmed = trimmed[1:]
        row_colspans = row_colspans[1:]
        orig_row_idx += 1

    def _merge_header_rows(top_row: list[str], sub_row: list[str], default_col0: str = "") -> list[str]:
        merged = [top_row[0] or sub_row[0] or default_col0]
        last_top = ""
        for col_idx, sub_h in enumerate(sub_row[1:], start=1):
            if col_idx < len(top_row) and top_row[col_idx]:
                last_top = top_row[col_idx]
            if last_top and len(last_top) > 2:
                merged.append(f"{last_top} ({sub_h})" if sub_h else last_top)
            elif last_top:
                merged.append(f"{last_top} {sub_h}".strip())
            else:
                merged.append(sub_h)
        return merged

    consumed_header_rows = orig_row_idx
    if (
        len(trimmed) >= 4
        and trimmed[0][0]
        and not trimmed[1][0]
        and not trimmed[2][0]
        and sum(1 for c in trimmed[0][1:] if c) >= 2
        and sum(1 for c in trimmed[1][1:] if c) >= 2
        and any(trimmed[2][1:])
        and not _SPANISH_DECIMALS_RE.search(" ".join(trimmed[1] + trimmed[2]))
    ):
        hdr = [trimmed[0][0]]
        last_top = ""
        for ci in range(1, len(trimmed[0])):
            if trimmed[0][ci]:
                last_top = trimmed[0][ci]
            leaf = trimmed[2][ci] or trimmed[1][ci]
            if last_top and leaf:
                hdr.append(f"{last_top} - {leaf}")
            else:
                hdr.append(last_top or leaf)
        body = trimmed[3:]
        consumed_header_rows += 3
    elif (
        len(trimmed) >= 3
        and trimmed[0][0]
        and not trimmed[1][0]
        and any(trimmed[1][1:])
        and not all(trimmed[1][1:])
        and all(
            len(c.strip()) <= 10 and not _SPANISH_DECIMALS_RE.search(c)
            for c in trimmed[1][1:]
            if c
        )
    ):
        hdr = [
            f"{trimmed[0][i]} ({trimmed[1][i].strip()})".strip()
            if i < len(trimmed[1]) and trimmed[1][i]
            else trimmed[0][i]
            for i in range(len(trimmed[0]))
        ]
        body = trimmed[2:]
        consumed_header_rows += 2
    elif len(trimmed) >= 2 and not trimmed[1][0] and all(trimmed[1][1:]):
        hdr = _merge_header_rows(trimmed[0], trimmed[1])
        body = trimmed[2:]
        consumed_header_rows += 2
    elif (
        len(trimmed) >= 2
        and not trimmed[0][0]
        and trimmed[1][0]
        and all(trimmed[0][1:])
        and all(trimmed[1][1:])
        and not _SPANISH_DECIMALS_RE.search(" ".join(trimmed[1]))
        and not (
            re.fullmatch(r"\d{1,2}", trimmed[1][-1].strip())
            and any(re.search(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]", c) for c in trimmed[1][:-1])
        )
    ):
        hdr = _merge_header_rows(trimmed[0], trimmed[1])
        body = trimmed[2:]
        consumed_header_rows += 2
    elif (
        len(trimmed) >= 3
        and not trimmed[0][0]
        and any(trimmed[0][1:])
        and trimmed[1][0]
        and all(not c for c in trimmed[1][1:])
        and not trimmed[2][0]
        and all(trimmed[2][1:])
    ):
        hdr = _merge_header_rows(trimmed[0], trimmed[2], default_col0="Categoría / Nivel")
        body = [trimmed[1], *trimmed[3:]]
        consumed_header_rows += 3
    elif (
        len(trimmed) >= 2
        and any(not c for c in trimmed[0])
        and any(c for c in trimmed[0][1:])
        and all(trimmed[0][i] or trimmed[1][i] for i in range(len(trimmed[0])))
        and not _SPANISH_DECIMALS_RE.search(" ".join(trimmed[1]))
        and not re.fullmatch(r"[IVX]+|\d+", trimmed[1][0].strip())
        and not (
            re.fullmatch(r"\d{1,2}", trimmed[1][-1].strip())
            and (
                len(trimmed[0]) == 2
                or any(re.search(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]", c) for c in trimmed[1][:-1])
            )
        )
        and sum(1 for c in trimmed[1] if c) >= max(2, len(trimmed[0]) // 2)
    ):
        hdr = [f"{trimmed[0][i]} {trimmed[1][i]}".strip() for i in range(len(trimmed[0]))]
        body = trimmed[2:]
        consumed_header_rows += 2
    elif (
        len(trimmed) >= 2
        and not trimmed[0][0]
        and all(trimmed[0][1:])
        and trimmed[1][0]
        and all(not c for c in trimmed[1][1:])
        and not _SPANISH_DECIMALS_RE.search(" ".join(trimmed[1]))
        and re.search(
            r"(?i)\b(?:grupo|nivel|categor[íi]a|puesto|concepto|clase|c[óo]digo|escala)\b",
            trimmed[1][0],
        )
    ):
        hdr = [trimmed[1][0], *trimmed[0][1:]]
        body = trimmed[2:]
        consumed_header_rows += 2
    elif (
        len(trimmed) >= 3
        and trimmed[0][0]
        and all(trimmed[0][1:])
        and not trimmed[1][0]
        and any(trimmed[1][1:])
        and not all(trimmed[1][1:])
        and not _SPANISH_DECIMALS_RE.search(" ".join(trimmed[1]))
        and all(
            len(c.strip()) <= 18 and not re.search(r"\d", c)
            for c in trimmed[1][1:]
            if c
        )
    ):
        hdr = [
            f"{trimmed[0][i]} {trimmed[1][i].strip()}".strip()
            if i < len(trimmed[1]) and trimmed[1][i]
            else trimmed[0][i]
            for i in range(len(trimmed[0]))
        ]
        body = trimmed[2:]
        consumed_header_rows += 2
    elif _is_headless_table_start(trimmed) or (
        banner_headings
        and not (
            len(trimmed) >= 2
            and all(c.strip() for c in trimmed[0][1:])
            and not any(_SPANISH_DECIMALS_RE.search(c) or re.search(r"\d", c) for c in trimmed[0])
            and any(re.search(r"[A-Za-zÁÉÍÓÚáéíóúÑñ]{3,}", c) for c in trimmed[0][1:])
        )
    ):
        hdr = _synthesize_headless_headers(trimmed)
        body = trimmed
    else:
        hdr = list(trimmed[0])
        body = trimmed[1:]
        consumed_header_rows += 1

    if (
        hdr
        and all(hdr)
        and len(body) >= 2
        and not body[0][0]
        and any(body[0][1:])
        and not all(body[0][1:])
        and any(body[1][1:])
        and not _SPANISH_DECIMALS_RE.search(" ".join(body[0]))
        and all(
            len(c.strip()) <= 18 and not re.search(r"\d", c)
            for c in body[0][1:]
            if c
        )
    ):
        hdr = [
            f"{hdr[i]} {body[0][i].strip()}".strip()
            if i < len(body[0]) and body[0][i]
            else hdr[i]
            for i in range(len(hdr))
        ]
        body = body[1:]
        consumed_header_rows += 1

    if hdr and _escape_md_cell(hdr[0]) in ("", "—", "–", "-") and any(_escape_md_cell(r[0]) for r in body if r):
        hdr[0] = "Concepto / Nivel"

    # Rellenar cabeceras vacías en columnas [1:] para evitar SPLIT_COLSPAN_HEADER manteniendo nombres distintos
    if bilingual_right_es:
        seen_headers: set[str] = {_escape_md_cell(hdr[0]).lower()} if hdr else set()
        for ci in range(1, len(hdr)):
            if not _escape_md_cell(hdr[ci]):
                col_has_dec = any(_SPANISH_DECIMALS_RE.search(r[ci]) for r in body if ci < len(r))
                candidate = "Importe / Valor" if (col_has_dec and ci == 1) else f"Columna {ci + 1}"
                if candidate.lower() in seen_headers:
                    candidate = f"Observaciones ({ci + 1})"
                hdr[ci] = candidate
            seen_headers.add(_escape_md_cell(hdr[ci]).lower())

        # Reagrupa filas de descripción partidas verticalmente cuando la fila i carece de valor y la fila i+1 aporta el importe
        merged_body: list[list[str]] = []
        bi = 0
        while bi < len(body):
            row = list(body[bi])
            if (
                len(row) >= 2
                and row[0]
                and all(not c for c in row[1:])
                and bi + 1 < len(body)
                and any(body[bi + 1][1:])
                and (
                    not body[bi + 1][0]
                    or row[0].endswith("-")
                    or body[bi + 1][0][:1].islower()
                )
            ):
                nxt = body[bi + 1]
                if nxt[0]:
                    if row[0].endswith("-"):
                        row[0] = f"{row[0][:-1]}{nxt[0]}".strip()
                    else:
                        row[0] = f"{row[0]} {nxt[0]}".strip()
                for ci in range(1, len(row)):
                    row[ci] = nxt[ci] if ci < len(nxt) else ""
                merged_body.append(row)
                bi += 2
                continue
            merged_body.append(row)
            bi += 1
        body = merged_body

    # Separa valores monetarios finales fusionados en columna 0 cuando la fila carece de líneas verticales internas
    fixed_body: list[list[str]] = []
    mon_tok = r"(?:\d{1,3}(?:\.\d{3})*|\d+),\d{2}(?:\s*€)?"
    for r in body:
        row_vals = list(r)
        if len(row_vals) >= 3 and row_vals[0] and all(not c for c in row_vals[1:]):
            n_trail = len(row_vals) - 1
            m_trail = re.match(
                rf"^(.*?)\s+({mon_tok}(?:\s+{mon_tok}){{{n_trail - 1}}})$",
                row_vals[0].strip(),
            )
            if m_trail:
                extracted = re.findall(mon_tok, m_trail.group(2))
                if len(extracted) == n_trail:
                    row_vals = [m_trail.group(1).strip(), *[v.strip() for v in extracted]]
        fixed_body.append(row_vals)

    return banner_headings, hdr, fixed_body, consumed_header_rows


def _format_markdown_table(
    banner_headings: list[str],
    hdr: list[str],
    body: list[list[str]],
) -> str:
    """Formatea encabezados de sección opcionales y una tabla Markdown GFM alineada."""
    banner_heading = ("\n\n".join(banner_headings) + "\n\n") if banner_headings else ""
    md_lines = [
        "| " + " | ".join(_escape_md_cell(c) for c in hdr) + " |",
        "| " + " | ".join(["---"] * len(hdr)) + " |",
    ]
    for r in body:
        padded_r = list(r) + [""] * max(0, len(hdr) - len(r))
        md_lines.append("| " + " | ".join(_escape_md_cell(c) for c in padded_r[: len(hdr)]) + " |")
    return banner_heading + "\n".join(md_lines)


def _extract_vector_table_md_by_clip(
    page: pymupdf.Page,
    table: object,
    *,
    bilingual_right_es: bool = False,
) -> str:
    """Reconstruye en CPU una tabla vectorial extrayendo texto por rectángulo de celda (`clip`) para evitar fusión de decimales."""
    trimmed, row_colspans, _ = _collect_vector_table_raw_rows(
        page,
        table,
        bilingual_right_es=bilingual_right_es,
    )
    if not trimmed:
        return ""
    banner_headings, hdr, body, _ = _collapse_table_headers_and_body(
        trimmed,
        row_colspans,
        bilingual_right_es=bilingual_right_es,
    )
    return _format_markdown_table(banner_headings, hdr, body)


def _format_dotted_leader_block_to_md(block_text: str) -> Optional[str]:
    """Convierte un bloque textual con líneas de puntos (`..... importe`) en tabla Markdown GFM limpia."""
    raw_lines = [_normalize_unicode_spaces(ln).strip() for ln in block_text.splitlines() if ln.strip()]
    if len(raw_lines) < 2:
        return None
    dotted_count = sum(1 for ln in raw_lines if re.search(r"\.{3,}", ln))
    if dotted_count < 2:
        return None

    # Reensambla líneas partidas justo antes de puntos (p. ej. "Muerte o invalidez ... enfermedad ..\n...... 8.017")
    joined_lines: list[str] = []
    idx = 0
    while idx < len(raw_lines):
        curr = raw_lines[idx]
        if (
            idx + 1 < len(raw_lines)
            and not re.search(r"(?:\d{1,3}(?:\.\d{3})*,\d{2}|\b\d{1,3}(?:\.\d{3})+\b|[–\-—])\s*$", curr)
            and re.match(r"^\.{2,}", raw_lines[idx + 1])
        ):
            nxt = raw_lines[idx + 1]
            curr_clean = re.sub(r"\.{2,}$", "", curr).rstrip("- ").strip() if curr.endswith("-") else f"{curr.rstrip('. ')} "
            joined_lines.append(f"{curr_clean}{nxt}".strip())
            idx += 2
            continue
        joined_lines.append(curr)
        idx += 1

    header_tokens: list[str] = []
    parsed_rows: list[list[str]] = []
    trailing_lines: list[str] = []

    row_re = re.compile(
        r"^(.+?)\s*\.{3,}\s*"
        r"(\d{1,3}(?:\.\d{3})*(?:,\d{2})?|[–\-—]|0\b)(?:\s+(\d{1,3}(?:\.\d{3})*(?:,\d{2})?))?\s*$"
    )

    for ln in joined_lines:
        m = row_re.match(ln)
        if m:
            lbl = m.group(1).strip(" .")
            v1 = m.group(2).strip()
            v2 = (m.group(3) or "").strip()
            if v2:
                parsed_rows.append([lbl, v1, v2])
            else:
                parsed_rows.append([lbl, v1])
        elif not parsed_rows:
            header_tokens.append(ln)
        else:
            trailing_lines.append(ln)

    if len(parsed_rows) < 2:
        return None

    ncols = max(len(r) for r in parsed_rows)
    for r in parsed_rows:
        while len(r) < ncols:
            r.append("")

    # Intenta extraer cabecera de la última línea previa si tiene el mismo número de columnas separadas por >=2 espacios
    hdr: Optional[list[str]] = None
    extra_intro: list[str] = list(header_tokens)
    if header_tokens:
        last_hdr = header_tokens[-1]
        parts = [p.strip() for p in re.split(r"\s{2,}", last_hdr) if p.strip()]
        if len(parts) == ncols:
            hdr = parts
            extra_intro = header_tokens[:-1]
        elif ncols == 2 and len(parts) == 1 and re.search(r"(?i)(?:nivel|categor|modalidad|concepto|valor|mes|trienio|hora|€)", parts[0]):
            if re.search(r"(?i)nivel", parts[0]):
                hdr = [parts[0], "Importe (€)"]
            else:
                hdr = ["Concepto / Modalidad", parts[0]]
            extra_intro = header_tokens[:-1]
        elif ncols == 2 and len(header_tokens) >= 2:
            # Cabecera en 2 líneas cortas (ej. "2026 valor" / "mes (€/mes)")
            tail_joined = " ".join(header_tokens[-2:]).strip()
            if len(tail_joined) <= 45 and not tail_joined.endswith("."):
                hdr = ["Concepto / Modalidad", tail_joined]
                extra_intro = header_tokens[:-2]

    if hdr is None:
        hdr = ["Concepto / Nivel", "Valor", "Total"][:ncols]

    md_parts: list[str] = []
    if extra_intro:
        md_parts.append(_format_plain_page_to_markdown("\n".join(extra_intro)))
    tbl_lines = [
        "| " + " | ".join(h.replace("|", "/").strip() for h in hdr) + " |",
        "| " + " | ".join(["---"] * ncols) + " |",
    ]
    for r in parsed_rows:
        tbl_lines.append("| " + " | ".join(c.replace("|", "/").strip() for c in r) + " |")
    md_parts.append("\n".join(tbl_lines))
    if trailing_lines:
        md_parts.append(_format_plain_page_to_markdown("\n".join(trailing_lines)))
    return "\n\n".join(p for p in md_parts if p.strip())


def _extract_bilingual_right_es_page_cpu(page: pymupdf.Page) -> str:
    """Extrae en CPU texto y tablas exclusivamente en castellano de boletines bilingües (ej. BOG/BOTHA)."""
    page_width = float(page.rect.width or 0.0)
    page_height = float(page.rect.height or 0.0)
    mid_x = page_width / 2.0
    y_top = 34.0
    y_bot = page_height - 24.0 if page_height > 80.0 else page_height
    x_right_margin = page_width - 26.0 if page_width > 100.0 else page_width

    try:
        finder = page.find_tables()
        raw_tables = list(finder.tables) if finder and finder.tables else []
    except Exception:
        raw_tables = []

    # Descarta marcos contenedores externos (<=3 filas) que envuelven otra tabla interna más detallada
    all_rects = [pymupdf.Rect(t.bbox) for t in raw_tables]
    filtered_tables: list[tuple[object, pymupdf.Rect]] = []
    for idx_t, (t, tr) in enumerate(zip(raw_tables, all_rects)):
        if t.row_count <= 3 and any(
            idx_o != idx_t
            and raw_tables[idx_o].row_count > t.row_count
            and tr.x0 - 6.0 <= o_r.x0
            and tr.y0 - 6.0 <= o_r.y0
            and o_r.x1 <= tr.x1 + 6.0
            and o_r.y1 <= tr.y1 + 6.0
            for idx_o, o_r in enumerate(all_rects)
        ):
            continue
        filtered_tables.append((t, tr))

    # Todas las tablas detectadas (también las descartadas en euskera) bloquean el texto plano suelto en su interior
    all_detected_rects = [tr for _, tr in filtered_tables]
    items: list[tuple[float, float, str]] = []

    for table, rect in filtered_tables:
        if table.row_count < 2 or table.col_count < 2:
            continue
        if page_width > 0.0 and rect.x1 <= mid_x + 12.0:
            # Tabla íntegramente en la columna izquierda (lengua cooficial)
            continue
        is_wide = (rect.x1 - rect.x0) >= page_width * 0.55 and rect.x0 < mid_x - 12.0 and rect.x1 > mid_x + 12.0
        table_md = _extract_vector_table_md_by_clip(page, table, bilingual_right_es=True)
        if not table_md or "| ---" not in table_md:
            continue
        if is_wide and _is_coofficial_non_spanish_text(table_md):
            continue
        items.append((rect.y0, rect.x0, table_md))

    # Procesar los bloques textuales fuera de las tablas vectoriales
    dict_data = page.get_text("dict")
    for blk in dict_data.get("blocks", []):
        if blk.get("type") != 0:
            continue
        bx0, by0, bx1, by1 = [float(v) for v in blk.get("bbox", (0, 0, 0, 0))]
        if by1 <= y_top or by0 >= y_bot or bx0 >= x_right_margin or bx1 <= mid_x + 12.0:
            continue
        cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
        if any(
            tr.x0 - 2.0 <= cx <= tr.x1 + 2.0 and tr.y0 - 2.0 <= cy <= tr.y1 + 2.0
            for tr in all_detected_rects
        ):
            continue

        raw_lines = blk.get("lines", [])
        if not raw_lines:
            continue

        is_wide = (bx1 - bx0) >= page_width * 0.50 and bx0 < mid_x - 12.0 and bx1 > mid_x + 12.0
        if is_wide:
            left_lines: list[tuple[float, str]] = []
            right_lines: list[tuple[float, str]] = []
            for ln in raw_lines:
                lx0, ly0, lx1, _ = [float(v) for v in ln["bbox"]]
                ltxt = _normalize_unicode_spaces("".join(sp.get("text", "") for sp in ln.get("spans", []))).strip()
                if not ltxt or is_bulletin_noise_line(ltxt, include_standalone_territory_banners=True):
                    continue
                if lx1 <= mid_x - 5.0:
                    left_lines.append((ly0, ltxt))
                elif lx0 >= mid_x - 12.0:
                    right_lines.append((ly0, ltxt))
            if left_lines and right_lines and _is_coofficial_non_spanish_text(" ".join(t for _, t in left_lines)):
                block_text = "\n".join(t for _, t in sorted(right_lines))
            else:
                block_text = "\n".join(
                    _normalize_unicode_spaces("".join(sp.get("text", "") for sp in ln.get("spans", []))).strip()
                    for ln in raw_lines
                )
                if _is_coofficial_non_spanish_text(block_text):
                    continue
        else:
            block_lines_clean: list[str] = []
            for ln in raw_lines:
                lx0, ly0 = float(ln["bbox"][0]), float(ln["bbox"][1])
                if lx0 >= x_right_margin:
                    continue
                ltxt = _normalize_unicode_spaces("".join(sp.get("text", "") for sp in ln.get("spans", []))).strip()
                if not ltxt or is_bulletin_noise_line(ltxt, include_standalone_territory_banners=True):
                    continue
                if re.fullmatch(r"\d{1,5}", ltxt) and (
                    ly0 <= 60.0 or ly0 >= page_height - 55.0 or len(raw_lines) == 1
                ):
                    continue
                block_lines_clean.append(ltxt)
            block_text = "\n".join(block_lines_clean)

        if not block_text.strip() or _is_coofficial_non_spanish_text(block_text):
            continue

        dotted_md = _format_dotted_leader_block_to_md(block_text)
        if dotted_md:
            items.append((by0, bx0, dotted_md))
        else:
            formatted = _format_plain_page_to_markdown(block_text).strip()
            if formatted:
                items.append((by0, bx0, formatted))

    items.sort(key=lambda it: (round(it[0], 1), round(it[1], 1)))
    out = "\n\n".join(content for _, _, content in items if content).strip()
    return _normalize_spanish_thousands(out)


def _extract_continuation_matrix_from_next_page(
    page: pymupdf.Page,
    next_page: pymupdf.Page,
    min_y0: float,
) -> Optional[tuple[float, str]]:
    """Reconstruye en CPU una matriz de tabla sin rejilla completa usando el esquema X de la página siguiente."""
    try:
        next_finder = next_page.find_tables()
    except Exception:
        return None
    next_tables = (
        [t for t in next_finder.tables if t.col_count >= 5 and t.row_count >= 5]
        if next_finder and next_finder.tables
        else []
    )
    if not next_tables:
        return None

    page_height = float(page.rect.height or 842.0)
    page_dict = page.get_text("dict")
    all_lines: list[tuple[float, float, float, float, str]] = []
    for blk in page_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            lx0, ly0, lx1, ly1 = ln["bbox"]
            txt = _normalize_unicode_spaces(
                "".join(sp.get("text", "") for sp in ln.get("spans", []))
            ).strip()
            if txt:
                all_lines.append((float(ly0), float(ly1), float(lx0), float(lx1), txt))
    all_lines.sort(key=lambda item: (round(item[0], 1), round(item[2], 1)))

    for next_tbl in next_tables:
        trimmed, row_colspans, col_x_bounds = _collect_vector_table_raw_rows(next_page, next_tbl)
        if not trimmed or len(col_x_bounds) < 5:
            continue
        banner_headings, hdr, _, hdr_consumed = _collapse_table_headers_and_body(
            trimmed, row_colspans
        )
        if not hdr or len(hdr) != len(col_x_bounds) or "columna 1" in [h.lower() for h in hdr]:
            continue

        markers: list[str] = []
        if banner_headings:
            markers.append(re.sub(r"^#+\s*", "", banner_headings[0]).strip())
        if hdr[0] and hdr[0] != "Concepto / Nivel":
            markers.append(hdr[0].strip())
        markers = [m.lower() for m in markers if len(m) >= 6]
        if not markers:
            continue

        cont_y0: Optional[float] = None
        for ly0, _, _, _, txt in all_lines:
            if ly0 < min_y0 - 2.0:
                continue
            low = txt.lower()
            if any(m[:28] in low or low in m for m in markers):
                cont_y0 = ly0
                break
        if cont_y0 is None:
            continue

        leaf_x_bounds = list(col_x_bounds)
        best_widths = [x1 - x0 for x0, x1 in leaf_x_bounds]
        for row_obj in next_tbl.rows:
            if sum(1 for c in row_obj.cells if c is not None) < len(leaf_x_bounds) // 2:
                continue
            for ci, cb in enumerate(row_obj.cells):
                if cb is None or ci >= len(leaf_x_bounds):
                    continue
                cx0, _, cx1, _ = cb
                w = float(cx1) - float(cx0)
                if 0.0 < w < best_widths[ci]:
                    best_widths[ci] = w
                    leaf_x_bounds[ci] = (float(cx0), float(cx1))
        col_x_bounds = leaf_x_bounds

        raw_hdr_blob = " ".join(c.lower() for r in trimmed[:hdr_consumed] for c in r if c)
        raw_hdr_cells = {
            re.sub(r"\s+", " ", c).strip().lower()
            for r in trimmed[:hdr_consumed]
            for c in r
            if c and c.strip()
        }
        raw_hdr_words = set(re.findall(r"[a-záéíóúüñ0-9ªº]+", raw_hdr_blob))
        max_col_x1 = col_x_bounds[-1][1]
        zone_lines = [
            item
            for item in all_lines
            if item[0] >= cont_y0 - 2.0
            and item[0] <= page_height - 40.0
            and item[2] <= max_col_x1 + 15.0
            and not is_bulletin_noise_line(item[4], include_standalone_territory_banners=True)
        ]
        if not zone_lines:
            continue

        in_header_zone = True
        mapped_lines: list[tuple[float, bool, int, str]] = []
        for ly0, _, lx0, lx1, txt in zone_lines:
            norm_txt = re.sub(r"\s+", " ", txt).strip()
            low_txt = norm_txt.lower()
            is_section_banner = bool(
                re.match(r"^(?:[ÁA]REA\s+FUNCIONAL|GRUPO\s+PROFESIONAL)\b", norm_txt, re.IGNORECASE)
            )
            if in_header_zone and not is_section_banner:
                line_words = re.findall(r"[a-záéíóúüñ0-9ªº]+", low_txt)
                is_hdr_subphrase = bool(line_words) and any(
                    w in raw_hdr_words for w in line_words
                ) and all(
                    w in raw_hdr_words or w in {"y", "o", "a", "de", "del", "la", "las", "los", "el", "en", "secc"}
                    for w in line_words
                )
                is_hdr_ordinal_frag = lx0 >= col_x_bounds[0][1] - 4.0 and bool(
                    re.fullmatch(
                        r"(?:secc\.?\s*)?(?:y\s+)?\d+[ªº]?(?:\s*(?:,|y|a|[-–/])\s*\d*[ªº]?)*",
                        low_txt,
                    )
                )
                is_hdr_tok = (
                    low_txt in raw_hdr_cells
                    or (len(low_txt) >= 3 and low_txt in raw_hdr_blob)
                    or is_hdr_subphrase
                    or is_hdr_ordinal_frag
                )
                if is_hdr_tok:
                    continue
                if lx0 < col_x_bounds[0][1] and len(norm_txt) >= 4:
                    in_header_zone = False
            if is_section_banner:
                mapped_lines.append((ly0, True, 0, norm_txt))
                continue
            cx = (lx0 + lx1) / 2.0
            best_ci = min(
                range(len(col_x_bounds)),
                key=lambda ci: (
                    0.0 if col_x_bounds[ci][0] - 4.0 <= cx <= col_x_bounds[ci][1] + 4.0 else 1.0,
                    abs(((col_x_bounds[ci][0] + col_x_bounds[ci][1]) / 2.0) - cx),
                ),
            )
            mapped_lines.append((ly0, False, best_ci, norm_txt))

        y_rows: list[tuple[bool, list[str], dict[int, str]]] = []
        current_y: Optional[float] = None
        curr_is_banner = False
        curr_col0: list[str] = []
        curr_vals: dict[int, str] = {}
        for ly0, is_banner, ci, txt in mapped_lines:
            if is_banner or current_y is None or curr_is_banner or abs(ly0 - current_y) > 3.5:
                if curr_col0 or curr_vals:
                    y_rows.append((curr_is_banner, curr_col0, curr_vals))
                current_y = ly0
                curr_is_banner = is_banner
                curr_col0 = [txt] if ci == 0 else []
                curr_vals = {ci: txt} if (not is_banner and ci > 0) else {}
            else:
                if ci == 0:
                    curr_col0.append(txt)
                else:
                    curr_vals[ci] = f"{curr_vals[ci]} {txt}".strip() if ci in curr_vals else txt
        if curr_col0 or curr_vals:
            y_rows.append((curr_is_banner, curr_col0, curr_vals))

        logical_rows: list[tuple[bool, list[str], dict[int, str]]] = []
        for is_banner, col0_parts, vals in y_rows:
            c0_str = " ".join(col0_parts).strip()
            if is_banner:
                logical_rows.append((True, [c0_str], {}))
                continue
            if not c0_str and vals:
                for prev_idx in range(len(logical_rows) - 1, -1, -1):
                    p_ban, _, p_vals = logical_rows[prev_idx]
                    if p_ban:
                        break
                    if not p_vals:
                        p_vals.update(vals)
                        break
                continue
            if logical_rows and not logical_rows[-1][0]:
                prev_parts = logical_rows[-1][1]
                prev_blob = " ".join(prev_parts)
                unclosed_paren = prev_blob.count("(") > prev_blob.count(")")
                closes_or_cont = (
                    (")" in c0_str and "(" not in c0_str)
                    or prev_blob.endswith((",", "-"))
                    or (bool(c0_str) and c0_str[0].islower())
                )
                if unclosed_paren or (closes_or_cont and not vals):
                    if prev_blob.endswith("-"):
                        prev_parts[-1] = f"{prev_parts[-1][:-1]}{c0_str}".strip()
                    else:
                        prev_parts.append(c0_str)
                    for k_ci, v_str in vals.items():
                        logical_rows[-1][2][k_ci] = v_str
                    continue
            logical_rows.append((False, [c0_str] if c0_str else [], dict(vals)))

        body: list[list[str]] = []
        for _, col0_parts, vals in logical_rows:
            row_cells = [""] * len(hdr)
            row_cells[0] = " ".join(col0_parts).strip()
            for ci, val in vals.items():
                if 0 < ci < len(row_cells):
                    row_cells[ci] = val
            if any(row_cells):
                body.append(row_cells)

        if len(body) >= 3 and any(any(r[1:]) for r in body):
            return cont_y0, _format_markdown_table(banner_headings, hdr, body)

    return None


def _extract_vector_tables_page_cpu(
    page: pymupdf.Page,
    layout: str = "single_column",
    next_page: Optional[pymupdf.Page] = None,
) -> Optional[str]:
    """Extrae en CPU páginas mixtas (texto + tablas vectoriales) usando `clip` por celda y guardrail de paridad."""
    try:
        finder = page.find_tables()
    except Exception:
        return None
    tables = (
        [t for t in finder.tables if _is_viable_vector_table(t)]
        if finder and finder.tables
        else []
    )
    if not tables:
        return None

    page_width = float(page.rect.width or 0.0)
    page_height = float(page.rect.height or 842.0)
    mid_x = page_width / 2.0
    table_rects = [pymupdf.Rect(t.bbox) for t in tables]

    raw_items: list[tuple[pymupdf.Rect, bool, str]] = []
    for table, rect in zip(tables, table_rects):
        table_md = _extract_vector_table_md_by_clip(page, table)
        if table_md:
            is_wide = (
                layout == "double_column"
                and page_width > 0.0
                and (rect.x1 - rect.x0) >= page_width * 0.55
                and rect.x0 < mid_x - 15.0
                and rect.x1 > mid_x + 15.0
            )
            raw_items.append((rect, is_wide, table_md))

    cont_y0: Optional[float] = None
    if next_page is not None and layout == "single_column" and table_rects:
        max_tbl_y1 = max(tr.y1 for tr in table_rects)
        cont = _extract_continuation_matrix_from_next_page(page, next_page, max_tbl_y1)
        if cont is not None:
            cont_y0, cont_md = cont
            raw_items.append(
                (pymupdf.Rect(0.0, cont_y0, page_width, page_height), False, cont_md)
            )

    dict_data = page.get_text("dict")
    for blk in dict_data.get("blocks", []):
        if blk.get("type") != 0:
            continue
        outside_lines: list[tuple[float, float, float, float, str]] = []
        for ln in blk.get("lines", []):
            lx0, ly0, lx1, ly1 = [float(v) for v in ln.get("bbox", (0, 0, 0, 0))]
            ltxt = "".join(sp.get("text", "") for sp in ln.get("spans", []))
            if not ltxt.strip():
                continue
            lcx, lcy = (lx0 + lx1) / 2.0, (ly0 + ly1) / 2.0
            if cont_y0 is not None and (lcy >= cont_y0 - 2.0 or ly1 >= cont_y0 - 2.0 or lx0 >= page_width * 0.90):
                continue
            if any(
                tr.x0 - 2.0 <= lcx <= tr.x1 + 2.0 and tr.y0 - 2.0 <= lcy <= tr.y1 + 2.0
                for tr in table_rects
            ):
                continue
            outside_lines.append((lx0, ly0, lx1, ly1, ltxt))
        if not outside_lines:
            continue
        br = pymupdf.Rect(
            min(it[0] for it in outside_lines),
            min(it[1] for it in outside_lines),
            max(it[2] for it in outside_lines),
            max(it[3] for it in outside_lines),
        )
        blk_text = "\n".join(it[4] for it in outside_lines).strip()
        if not blk_text:
            continue
        raw_blk_txt = _normalize_unicode_spaces(blk_text).strip()
        if (
            re.fullmatch(r"20[23]\d", raw_blk_txt)
            and br.y0 >= 60.0
            and br.y1 <= page_height - 55.0
            and any(tr.y0 >= br.y0 - 5.0 for tr in table_rects)
        ):
            plain_md = f"### TABLA SALARIAL {raw_blk_txt}"
        else:
            plain_md = _format_plain_page_to_markdown(blk_text)
        if not plain_md.strip():
            continue
        is_wide = (
            layout == "double_column"
            and page_width > 0.0
            and (br.x1 - br.x0) >= page_width * 0.55
            and br.x0 < mid_x - 15.0
            and br.x1 > mid_x + 15.0
        )
        raw_items.append((br, is_wide, plain_md.strip()))

    if not raw_items:
        return None

    if layout == "double_column" and page_width > 0.0:
        col_rects = [rect for rect, is_wide, _ in raw_items if not is_wide]
        col_top_y = min((r.y0 for r in col_rects), default=float("inf"))
        col_bottom_y = max((r.y1 for r in col_rects), default=float("-inf"))

        def _sort_key(item: tuple[pymupdf.Rect, bool, str]) -> tuple[int, float, float]:
            rect, is_wide, _ = item
            if is_wide:
                if rect.y1 <= col_top_y + 5.0:
                    group = 0
                elif rect.y0 >= col_bottom_y - 5.0:
                    group = 4
                else:
                    group = 2
            else:
                group = 1 if (rect.x0 + rect.x1) / 2.0 < mid_x else 3
            return (group, round(float(rect.y0), 1), round(float(rect.x0), 1))

        ordered_items = sorted(raw_items, key=_sort_key)
    else:
        ordered_items = sorted(
            raw_items,
            key=lambda item: (round(float(item[0].y0), 1), round(float(item[0].x0), 1)),
        )

    # Promueve títulos cortos en mayúsculas (p. ej. subsectores de Anexo I) inmediatamente anteriores a una tabla
    promoted_contents: list[str] = []
    for idx_it, (rect_it, _, content) in enumerate(ordered_items):
        if (
            idx_it + 1 < len(ordered_items)
            and "| ---" in ordered_items[idx_it + 1][2]
            and "| ---" not in content
            and not content.lstrip().startswith("#")
        ):
            collapsed = re.sub(r"\s+", " ", content).strip()
            alpha_chars = [ch for ch in collapsed if ch.isalpha()]
            if (
                5 <= len(collapsed) <= 240
                and alpha_chars
                and sum(1 for ch in alpha_chars if ch.isupper()) >= 0.85 * len(alpha_chars)
                and not collapsed.endswith(".")
                and not re.match(
                    r"(?i)^(?:art[íi]culo|cap[íi]tulo|t[íi]tulo|anexo|disposici[óo]n|nota|observaci)",
                    collapsed,
                )
            ):
                if promoted_contents and idx_it > 0:
                    prev_rect, _, prev_raw = ordered_items[idx_it - 1]
                    prev_col = re.sub(r"\s+", " ", prev_raw).strip()
                    prev_alpha = [ch for ch in prev_col if ch.isalpha()]
                    if (
                        (float(rect_it.y0) - float(prev_rect.y1)) <= 5.0
                        and "| ---" not in prev_raw
                        and not prev_raw.lstrip().startswith("#")
                        and not prev_col.endswith(".")
                        and 5 <= len(prev_col) <= 260
                        and prev_alpha
                        and sum(1 for ch in prev_alpha if ch.isupper()) >= 0.85 * len(prev_alpha)
                    ):
                        promoted_contents[-1] = f"### {prev_col} {collapsed}"
                        continue
                promoted_contents.append(f"### {collapsed}")
                continue
        if content:
            promoted_contents.append(content)

    merged_promoted: list[str] = []
    for entry in promoted_contents:
        if (
            merged_promoted
            and re.match(r"^##\s+(?:ANEXO|TABLA|T[ÁA]BOA)\b", merged_promoted[-1].strip(), re.IGNORECASE)
            and not re.search(r"\b20[23]\d\b", merged_promoted[-1])
            and re.match(r"^###\s+.*?\b20[23]\d\b", entry.strip())
            and "| ---" not in entry
        ):
            h2_title = re.sub(r"^##\s+", "", merged_promoted[-1].strip()).strip()
            h3_title = re.sub(r"^###\s+", "", entry.strip()).strip()
            merged_promoted[-1] = f"## {h2_title} — {h3_title}"
        else:
            merged_promoted.append(entry)

    out = "\n\n".join(merged_promoted).strip()
    if "| ---" not in out:
        return None
    out = _normalize_spanish_thousands(_normalize_unicode_spaces(out))
    missing_total, _, _ = _count_missing_spanish_decimals(page.get_text("text"), out)
    if missing_total > 0:
        return None
    return out


def _markdown_table_is_healthy(md_text: str) -> bool:
    """Verifica determinísticamente que ninguna tabla Markdown extraída tenga columnas colapsadas o cabeceras rotas."""
    lines = (md_text or "").splitlines()
    idx = 0
    found_table = False
    has_context_above = False
    while idx < len(lines):
        if idx + 1 < len(lines):
            hdr_ln = lines[idx].strip()
            sep_ln = lines[idx + 1].strip()
            if hdr_ln.startswith("|") and sep_ln.startswith("|") and "---" in sep_ln:
                found_table = True
                headers = [c.strip() for c in hdr_ln.strip("|").split("|")]
                if not (headers[0] if headers else "").strip() and not has_context_above:
                    return False
                if "columna 1" in [h.lower() for h in headers] and len(headers) >= 2:
                    return False
                if any(not h for h in headers[1:]):
                    return False
                if _SPANISH_DECIMALS_RE.search(hdr_ln):
                    return False
                cursor = idx + 2
                while cursor < len(lines):
                    row_ln = lines[cursor].strip()
                    if not row_ln.startswith("|") or "---" in row_ln:
                        break
                    cells = [c.strip() for c in row_ln.strip("|").split("|")]
                    if len(cells) != len(headers):
                        return False
                    col0 = cells[0] if cells else ""
                    if len(_SPANISH_DECIMALS_RE.findall(col0)) >= 2:
                        return False
                    if (
                        len(cells) >= 2
                        and _SPANISH_DECIMALS_RE.search(col0)
                        and re.search(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{3,}", col0)
                        and any(_SPANISH_DECIMALS_RE.search(c) for c in cells[1:])
                    ):
                        return False
                    if re.search(
                        r"(?i)\b(?:SALARIO\s+BASE\s+(?:MENSUAL|MANSUAL|ANUAL)|HORAS?\s+EXTRAS?)\s+20[23]\d\b",
                        row_ln,
                    ):
                        return False
                    cursor += 1
                has_context_above = False
                idx = cursor
                continue
        if lines[idx].strip():
            has_context_above = True
        idx += 1
    return found_table


def _parse_coordinate_scale_headers(line: str) -> Optional[list[str]]:
    """Detecta cabeceras multi-columna típicas de escalas hosteleras (estrellas, tenedores, tazas, categorías)."""
    clean = _normalize_unicode_spaces(line).strip()
    if not clean:
        return None
    if re.fullmatch(r"(?i)SALARIO\s+BASE(?:\s+ANUAL|\s+MENSUAL)?", clean):
        return ["Categoría profesional", "Hora extra (€ / Salario base)"]

    scale_pat = re.compile(
        r"(?i)\b\d+\s*\*|\b\d+\s*TAZAS?\b|\b(?:LUXO|PRIMEIRA|SEGUNDA|TERCEIRA|CUARTA|ESPECIAL|PRIMERA|TERCERA)\b"
    )
    matches = scale_pat.findall(clean)
    if len(matches) < 2:
        return None
    remainder = re.sub(r"[\s,|/.-]+", "", scale_pat.sub("", clean))
    if remainder:
        return None

    normalized_cols: list[str] = []
    for tok in matches:
        t = re.sub(r"\s+", " ", tok).strip()
        t = re.sub(r"^(\d+)\s+\*$", r"\1*", t)
        t = re.sub(r"^(\d+)(TAZAS?)$", r"\1 \2", t, flags=re.IGNORECASE)
        if t not in normalized_cols:
            normalized_cols.append(t)
    return ["Categoría profesional", *normalized_cols] if len(normalized_cols) >= 2 else None


def _extract_coordinate_table_stream_cpu(
    doc: pymupdf.Document,
    page_indices: list[int],
) -> Optional[str]:
    """Reconstruye en CPU tablas salariales continuas multi-página usando coordenadas `(y0, x0)` de PyMuPDF."""
    if not page_indices:
        return None

    ordered_lines: list[str] = []
    pdf_raw_chunks: list[str] = []
    for p_idx in page_indices:
        page = doc[p_idx]
        pdf_raw_chunks.append(page.get_text("text"))
        pw = float(page.rect.width or 595.0)
        ph = float(page.rect.height or 842.0)
        d = page.get_text("dict")
        rows_by_y: dict[float, list[tuple[float, str]]] = {}
        for blk in d.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                x0, y0, _x1, y1 = ln["bbox"]
                if pw > 0.0 and x0 > pw * 0.90 and ph > pw:
                    continue
                txt = _normalize_unicode_spaces(
                    "".join(sp.get("text", "") for sp in ln.get("spans", []))
                ).strip()
                if not txt:
                    continue
                if is_bulletin_noise_line(txt, include_standalone_territory_banners=True) or (
                    (y0 < 85.0 or y1 > ph - 45.0) and re.search(r"(?i)p[áa]gina|bop|número", txt)
                ):
                    continue
                matched_y = next((ky for ky in rows_by_y if abs(ky - y0) <= 2.5), None)
                if matched_y is None:
                    matched_y = float(y0)
                    rows_by_y[matched_y] = []
                rows_by_y[matched_y].append((float(x0), txt))

        for y_key in sorted(rows_by_y):
            joined = " ".join(
                seg for _, seg in sorted(rows_by_y[y_key], key=lambda item: item[0])
            )
            joined = re.sub(r"\s{2,}", " ", joined).strip()
            if not joined or is_bulletin_noise_line(joined, include_standalone_territory_banners=True):
                continue
            # Reensambla líneas partidas de Área Funcional (ej. '... Pista' + 'para Catering')
            if (
                ordered_lines
                and re.match(r"(?i)^[ÁA]REA\s+FUNCIONAL\b", ordered_lines[-1])
                and not _SPANISH_DECIMALS_RE.search(joined)
                and joined.strip() != "CATERING"
                and not re.match(
                    r"(?i)^(?:GRUPO\b|SECCI[ÓO]N\b|SALARIO\b|HORAS\b|BARRAS\b|T[ÁA]BOAS\b)",
                    joined,
                )
                and _parse_coordinate_scale_headers(joined) is None
                and len(joined) <= 45
            ):
                ordered_lines[-1] = f"{ordered_lines[-1]} {joined}".strip()
                continue
            ordered_lines.append(joined)

    if not ordered_lines:
        return None

    out_blocks: list[str] = []
    active_banner: Optional[str] = None
    active_section: Optional[str] = None
    active_cols: Optional[list[str]] = None
    table_rows: list[list[str]] = []
    pending_subheads: list[str] = []

    def _esc(val: str) -> str:
        return val.replace("|", "/").strip()

    def _flush_open_table() -> None:
        nonlocal table_rows, pending_subheads
        if not table_rows or not active_cols:
            table_rows = []
            pending_subheads = []
            return
        title_parts = [p for p in (active_banner, active_section) if p]
        heading = " - ".join(title_parts) if title_parts else "Tabla Salarial"
        ncols = len(active_cols)
        md_tbl = [
            f"### {_esc(heading)}",
            "",
            "| " + " | ".join(_esc(c) for c in active_cols) + " |",
            "| " + " | ".join(["---"] * ncols) + " |",
        ]
        for row in table_rows:
            padded = (row + [""] * ncols)[:ncols]
            md_tbl.append("| " + " | ".join(_esc(c) for c in padded) + " |")
        out_blocks.append("\n".join(md_tbl))
        table_rows = []
        pending_subheads = []

    for line in ordered_lines:
        dec_matches = _SPANISH_DECIMALS_RE.findall(line)
        if dec_matches:
            first_m = _SPANISH_DECIMALS_RE.search(line)
            label = line[: first_m.start()].strip(" -–:|") if first_m else ""
            if not label:
                return None
            if active_cols is None:
                if len(dec_matches) == 1:
                    active_cols = ["Categoría profesional", "Importe (€)"]
                else:
                    active_cols = ["Categoría profesional"] + [
                        f"Categoría {i + 1}" for i in range(len(dec_matches))
                    ]
            if len(dec_matches) != len(active_cols) - 1:
                return None
            for sub in pending_subheads:
                table_rows.append([f"**{sub}**"] + [""] * (len(active_cols) - 1))
            pending_subheads.clear()
            table_rows.append([label, *dec_matches])
            continue

        if re.fullmatch(r"(?i)t[áa]boas?\s+salaria(?:is|les)\.?", line):
            _flush_open_table()
            out_blocks.append("## TÁBOAS SALARIAIS")
        elif re.match(
            r"(?i)^(?:SALARIO\s+BASE\s+(?:MENSUAL|MANSUAL|ANUAL)|HORAS?\s+EXTRAS?)\s+20[23]\d\b",
            line,
        ):
            _flush_open_table()
            active_banner = re.sub(r"(?i)\bMANSUAL\b", "MENSUAL", line).strip()
            active_cols = None
        elif re.match(r"(?i)^SECCI[ÓO]N\s+\d+[ªa]?\b", line) or line.strip() in (
            "CATERING",
            "BARRAS AMERICANAS",
        ):
            if active_banner is None:
                out_blocks.append(f"- {line.strip()}")
            else:
                _flush_open_table()
                active_section = line.strip()
                active_cols = None
        elif (parsed_cols := _parse_coordinate_scale_headers(line)) is not None:
            if table_rows:
                _flush_open_table()
            active_cols = parsed_cols
        else:
            if table_rows and active_cols:
                table_rows.append([f"**{line}**"] + [""] * (len(active_cols) - 1))
            elif active_banner is not None:
                pending_subheads.append(line)
            else:
                out_blocks.append(line)

    _flush_open_table()
    result = "\n\n".join(blk for blk in out_blocks if blk.strip()).strip()
    if "| ---" not in result or not _markdown_table_is_healthy(result):
        return None
    missing_total, _, _ = _count_missing_spanish_decimals("\n".join(pdf_raw_chunks), result)
    if missing_total > 0:
        return None
    return _normalize_spanish_thousands(result)


def _stitch_headless_continuation_tables(markdown_parts: list[str]) -> list[str]:
    """Empalma tablas partidas sin cabecera al principio de una página con la tabla final de la página previa."""
    stitched: list[str] = []
    synthetic_col_re = re.compile(r"^(?:Nivel|Importe \(€\)|Valor|(?:Categor[íi]a|Columna)\s+\d+)$")
    for raw_part in markdown_parts:
        part = raw_part.strip()
        if not part:
            continue
        if not stitched:
            stitched.append(part)
            continue

        prev_lines = stitched[-1].rstrip().splitlines()
        p_idx = len(prev_lines) - 1
        while p_idx >= 0 and prev_lines[p_idx].strip().startswith("|"):
            p_idx -= 1
        prev_tbl_start = p_idx + 1

        curr_lines = part.splitlines()
        has_prev_table = (
            prev_tbl_start <= len(prev_lines) - 2
            and prev_lines[prev_tbl_start].strip().startswith("|")
            and "---" in prev_lines[prev_tbl_start + 1]
        )
        has_curr_table = (
            len(curr_lines) >= 2
            and curr_lines[0].strip().startswith("|")
            and "---" in curr_lines[1]
        )
        if not (has_prev_table and has_curr_table):
            stitched.append(part)
            continue

        prev_hdr = [c.strip() for c in prev_lines[prev_tbl_start].strip("|").split("|")]
        curr_hdr = [c.strip() for c in curr_lines[0].strip("|").split("|")]
        is_synthetic = (
            curr_hdr[0] in {"Categoría / Puesto", "Concepto / Nivel", "Concepto / Categoría"}
            and all(synthetic_col_re.fullmatch(h) for h in curr_hdr[1:])
        )
        is_data_hdr = any(_SPANISH_DECIMALS_RE.search(c) for c in curr_hdr[1:]) or (
            len(curr_hdr) >= 2
            and any(c for c in curr_hdr[1:])
            and all(re.fullmatch(r"\d{1,2}", c) for c in curr_hdr[1:] if c)
            and not re.search(
                r"(?i)\b(?:nivel|categor[íi]a|grupo|puesto|concepto|establec|tipo|escala)\b",
                curr_hdr[0],
            )
        )
        if len(prev_hdr) != len(curr_hdr) or not (is_synthetic or is_data_hdr):
            stitched.append(part)
            continue

        tbl_end = 2
        while tbl_end < len(curr_lines) and curr_lines[tbl_end].strip().startswith("|"):
            tbl_end += 1
        append_rows = curr_lines[2:tbl_end] if is_synthetic else [curr_lines[0], *curr_lines[2:tbl_end]]
        stitched[-1] = "\n".join([*prev_lines, *append_rows]).rstrip()
        remaining = "\n".join(curr_lines[tbl_end:]).strip()
        if remaining:
            stitched.append(remaining)
    return stitched
