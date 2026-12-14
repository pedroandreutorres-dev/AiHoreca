"""Detectores de rejilla vectorial y extractores por recorte de celda (`clip`) en PyMuPDF."""

from __future__ import annotations

import re
from typing import Optional

import pymupdf
import pymupdf4llm

from src.domain.text_cleaning import is_bulletin_noise_line
from src.ingestion.pdf_table_normalizer import (
    _collapse_table_headers_and_body,
    _format_markdown_table,
)
from src.ingestion.pdf_text import (
    _SPANISH_DECIMALS_RE,
    _SPANISH_LANGUAGE_TOKENS,
    _count_missing_spanish_decimals,
    _format_plain_page_to_markdown,
    _is_coofficial_non_spanish_text,
    _normalize_spanish_thousands,
    _normalize_unicode_spaces,
)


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
    euro_count = text.count("€")
    decimal_amounts = len(_SPANISH_DECIMALS_RE.findall(text_no_hours))
    short_amount_lines = sum(
        1
        for ln in lines
        if len(ln) <= 85
        and re.search(r"(?:\d{1,3}(?:\.\d{3})+|\d+),\d{2}\s*(?:€|euros?)?\.?\s*$", ln, re.IGNORECASE)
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
                    re.fullmatch(r"(?:\d{1,2}|(?:\d{1,3}(?:\.\d{3})*|\d+),\d{2}(?:\s*(?:\.-)?€)?)", cell)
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


def _detect_bilingual_right_cols(
    page: pymupdf.Page,
    table: object,
    table_rect: pymupdf.Rect,
    table_width: float,
    page_width: float,
    mid_x: float,
) -> Optional[list[int]]:
    """En tablas anchas bilingües, identifica los índices de columna correspondientes a la mitad derecha en castellano."""
    if not (
        page_width > 0.0
        and table_width >= page_width * 0.55
        and table_rect.x0 < mid_x - 12.0
        and table_rect.x1 > mid_x + 12.0
        and table.rows
    ):
        return None
    ncols_probe = max((len(r.cells) for r in table.rows), default=0)
    if ncols_probe < 3:
        return None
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
    left_cols = [ci for ci in range(ncols_probe) if col_cxs[ci] and (sum(col_cxs[ci]) / len(col_cxs[ci])) < mid_x - 10.0]
    right_cols = [ci for ci in range(ncols_probe) if col_cxs[ci] and (sum(col_cxs[ci]) / len(col_cxs[ci])) >= mid_x - 15.0]
    if not (left_cols and right_cols):
        return None
    left_blob = " ".join(t for ci in left_cols for t in col_texts[ci])
    right_blob = " ".join(t for ci in right_cols for t in col_texts[ci])
    if _is_coofficial_non_spanish_text(left_blob) and not _is_coofficial_non_spanish_text(right_blob):
        return right_cols
    return None


def _extract_cell_y_buckets(
    page: pymupdf.Page,
    cell_rect: pymupdf.Rect,
    query_rect: pymupdf.Rect,
    *,
    bilingual_right_es: bool,
) -> list[tuple[int, str, list[tuple[float, str]]]]:
    """Extrae líneas ordenadas por eje Y dentro del recorte de una celda de PyMuPDF."""
    d = page.get_text("dict", clip=query_rect)
    y_buckets: dict[int, list[tuple[float, float, str]]] = {}
    for blk in d.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            lx0, ly0, lx1, ly1 = ln["bbox"]
            cx, cy = (lx0 + lx1) / 2.0, (ly0 + ly1) / 2.0
            if not (query_rect.x0 <= cx <= cell_rect.x1 and lx1 >= cell_rect.x0 - 2.0 and cell_rect.y0 <= cy <= cell_rect.y1):
                continue
            raw_txt = _normalize_unicode_spaces("".join(sp.get("text", "") for sp in ln.get("spans", [])))
            txt = raw_txt.strip()
            if not txt:
                continue
            eff_lx0 = float(lx0)
            lead_ws = len(raw_txt) - len(raw_txt.lstrip())
            if lead_ws >= 4 and len(raw_txt) > lead_ws:
                eff_lx0 = float(lx0) + (lead_ws / len(raw_txt)) * max(0.0, float(lx1) - float(lx0))
            if bilingual_right_es:
                txt = re.sub(r"\.{3,}", " ", txt).strip()
                if not txt:
                    continue
            y_buckets.setdefault(round(float(ly0) / 3.0) * 3, []).append((eff_lx0, float(lx1), txt))
    ordered: list[tuple[int, str, list[tuple[float, str]]]] = []
    for yk in sorted(y_buckets):
        segs_raw = sorted(y_buckets[yk], key=lambda item: item[0])
        segs_clean: list[tuple[float, str]] = []
        for sx0, _, stxt in segs_raw:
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
    return ordered


def _split_collapsed_dotted_columns(
    raw_rows: list[list[str]],
    raw_row_segs: list[list[list[tuple[float, str]]]],
    row_colspans: list[bool],
    cell_x_bounds: list[tuple[float, float]],
) -> list[list[str]]:
    """Divide columnas anchas con líder de puntos en subcolumnas diferenciadas por coordenada X."""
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
        if not can_split:
            for ri, row in enumerate(raw_rows):
                new_cols_per_row[ri].append(row[ci] if ci < len(row) else "")
            continue
        split_x = (max(sgs[0][0] for sgs in two_seg_rows) + min(sgs[1][0] for sgs in two_seg_rows)) / 2.0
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
                new_cols_per_row[ri].extend(["", sgs[0][1]] if sgs[0][0] >= split_x else [sgs[0][1], ""])
            else:
                new_cols_per_row[ri].extend([val, ""])
    return new_cols_per_row


def _trim_coofficial_prefix_and_double_borders(
    raw_rows: list[list[str]],
    row_colspans: list[bool],
    cell_x_bounds: list[tuple[float, float]],
    *,
    bilingual_right_es: bool,
) -> tuple[list[list[str]], list[bool], list[tuple[float, float]]]:
    """Descarta bloques iniciales en lengua cooficial, columnas vacías y dobles bordes internos."""
    if bilingual_right_es:
        non_empty_rows_txt = [" ".join(r) for r in raw_rows if any(r)]
        if non_empty_rows_txt and _is_coofficial_non_spanish_text(non_empty_rows_txt[0]):
            spanish_start_idx: Optional[int] = None
            for ri, r in enumerate(raw_rows):
                r_txt = " ".join(r).strip()
                if not r_txt or _is_coofficial_non_spanish_text(r_txt):
                    continue
                if sum(1 for tok in re.findall(r"[a-záéíóúüñ]{2,}", r_txt.lower()) if tok in _SPANISH_LANGUAGE_TOKENS) >= 2:
                    spanish_start_idx = ri
                    break
            if spanish_start_idx is None:
                return [], [], []
            raw_rows = raw_rows[spanish_start_idx:]
            row_colspans = row_colspans[spanish_start_idx:]
        elif _is_coofficial_non_spanish_text(" ".join(non_empty_rows_txt)):
            return [], [], []

    ncols = max(len(r) for r in raw_rows)
    padded = [r + [""] * (ncols - len(r)) for r in raw_rows]
    keep_cols = [c for c in range(ncols) if any(r[c] for r in padded)]
    if not keep_cols:
        return [], [], []
    trimmed = [[r[c] for c in keep_cols] for r in padded]
    kept_x_bounds = [cell_x_bounds[c] if c < len(cell_x_bounds) else (0.0, 0.0) for c in keep_cols]

    ncols_t = len(trimmed[0]) if trimmed else 0
    if ncols_t >= 2:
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
                    (min(kept_x_bounds[c_idx][0], kept_x_bounds[c_idx + 1][0]), max(kept_x_bounds[c_idx][1], kept_x_bounds[c_idx + 1][1]))
                )
                c_idx += 2
            else:
                col_map.append([c_idx])
                merged_x_bounds.append(kept_x_bounds[c_idx])
                c_idx += 1
        if len(col_map) < ncols_t:
            trimmed = [[next((r[ci] for ci in grp if r[ci]), "") for grp in col_map] for r in trimmed]
            kept_x_bounds = merged_x_bounds
    return trimmed, row_colspans, kept_x_bounds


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
    valid_orig_cols = (
        _detect_bilingual_right_cols(page, table, table_rect, table_width, page_width, mid_x)
        if bilingual_right_es
        else None
    )

    raw_rows: list[list[str]] = []
    raw_row_segs: list[list[list[tuple[float, str]]]] = []
    cell_x_bounds: list[tuple[float, float]] = []
    row_colspans: list[bool] = []
    active_vspans: dict[int, tuple[float, str]] = {}
    last_row_tails_vspan_end: Optional[float] = None

    for row in table.rows:
        orig_cells = [row.cells[ci] for ci in valid_orig_cols] if valid_orig_cols is not None else list(row.cells)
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
            if not is_colspan_row and len(non_none_rects) >= 2 and float(cell_rect.y1) > row_ref_y1 + 4.0:
                row_new_vspans[c_pos] = float(cell_rect.y1)
            while len(cell_x_bounds) <= c_pos:
                cell_x_bounds.append((float(cell_rect.x0), float(cell_rect.x1)))
            old_x0, old_x1 = cell_x_bounds[c_pos]
            cell_x_bounds[c_pos] = (min(old_x0, float(cell_rect.x0)), max(old_x1, float(cell_rect.x1)))
            query_rect = (
                pymupdf.Rect(max(0.0, cell_rect.x0 - 10.0), cell_rect.y0, cell_rect.x1, cell_rect.y1)
                if (not bilingual_right_es and c_pos == 0)
                else cell_rect
            )
            ordered = _extract_cell_y_buckets(page, cell_rect, query_rect, bilingual_right_es=bilingual_right_es)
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
        multi_col_clusters = sum(1 for clus in y_clusters if sum(1 for cl in col_lines if any(yk in clus for yk, _, _ in cl)) >= 2)

        if any_multi and multi_col_clusters >= 2:
            last_row_tails_vspan_end = None
            for clus in y_clusters:
                cset = set(clus)
                sub = [" ".join(t for yk, t, _ in cl if yk in cset).strip() for cl in col_lines]
                if not is_colspan_row:
                    for c_pos in range(len(sub)):
                        if not sub[c_pos] and c_pos < len(orig_cells) and orig_cells[c_pos] is None and c_pos in active_vspans and row_ref_cy < active_vspans[c_pos][0] - 1.5:
                            sub[c_pos] = active_vspans[c_pos][1]
                sub_segs = [[sg for yk, _, sgs in cl if yk in cset for sg in sgs] for cl in col_lines]
                if any(sub):
                    raw_rows.append(sub)
                    raw_row_segs.append(sub_segs)
                    row_colspans.append(False)
            if raw_rows and row_new_vspans and (len(raw_rows) > 1 or any(_SPANISH_DECIMALS_RE.search(v) for v in raw_rows[-1])):
                for vci, y1_end in row_new_vspans.items():
                    if vci < len(raw_rows[-1]) and raw_rows[-1][vci]:
                        active_vspans[vci] = (y1_end, raw_rows[-1][vci])
            continue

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
                if not joined[c_pos] and c_pos < len(orig_cells) and orig_cells[c_pos] is None and c_pos in active_vspans and row_ref_cy < active_vspans[c_pos][0] - 1.5:
                    joined[c_pos] = active_vspans[c_pos][1]
        if not any(joined):
            last_row_tails_vspan_end = None
            continue
        raw_rows.append(joined)
        raw_row_segs.append(joined_segs)
        row_colspans.append(is_colspan_row)
        tail_vspan_ends = [row_new_vspans[ci] for ci in range(1, len(joined)) if joined[ci] and ci in row_new_vspans]
        non_empty_tails = sum(1 for ci in range(1, len(joined)) if joined[ci])
        last_row_tails_vspan_end = min(tail_vspan_ends) if (not is_colspan_row and not joined[0] and non_empty_tails > 0 and len(tail_vspan_ends) == non_empty_tails) else None
        if row_new_vspans and (len(raw_rows) > 1 or any(_SPANISH_DECIMALS_RE.search(v) for v in joined)):
            for vci, y1_end in row_new_vspans.items():
                if vci < len(joined) and joined[vci]:
                    active_vspans[vci] = (y1_end, joined[vci])

    if not raw_rows:
        return [], [], []
    if bilingual_right_es and len(raw_rows) >= 3:
        raw_rows = _split_collapsed_dotted_columns(raw_rows, raw_row_segs, row_colspans, cell_x_bounds)
    return _trim_coofficial_prefix_and_double_borders(raw_rows, row_colspans, cell_x_bounds, bilingual_right_es=bilingual_right_es)


def _extract_vector_table_md_by_clip(
    page: pymupdf.Page,
    table: object,
    *,
    bilingual_right_es: bool = False,
) -> str:
    """Reconstruye en CPU una tabla vectorial extrayendo texto por rectángulo de celda (`clip`) para evitar fusión de decimales."""
    trimmed, row_colspans, _ = _collect_vector_table_raw_rows(page, table, bilingual_right_es=bilingual_right_es)
    if not trimmed:
        return ""
    banner_headings, hdr, body, _ = _collapse_table_headers_and_body(trimmed, row_colspans, bilingual_right_es=bilingual_right_es)
    return _format_markdown_table(banner_headings, hdr, body)


def _collect_page_text_lines_bbox(page: pymupdf.Page) -> list[tuple[float, float, float, float, str]]:
    """Extrae todas las líneas de texto de la página ordenadas por `(y0, x0)`."""
    all_lines: list[tuple[float, float, float, float, str]] = []
    for blk in page.get_text("dict").get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            lx0, ly0, lx1, ly1 = ln["bbox"]
            txt = _normalize_unicode_spaces("".join(sp.get("text", "") for sp in ln.get("spans", []))).strip()
            if txt:
                all_lines.append((float(ly0), float(ly1), float(lx0), float(lx1), txt))
    all_lines.sort(key=lambda item: (round(item[0], 1), round(item[2], 1)))
    return all_lines


def _assemble_continuation_body(
    zone_lines: list[tuple[float, float, float, float, str]],
    col_x_bounds: list[tuple[float, float]],
    raw_hdr_blob: str,
    raw_hdr_cells: set[str],
    raw_hdr_words: set[str],
    n_cols: int,
) -> list[list[str]]:
    """Asigna cada línea suelta de la zona inferior a la columna X más cercana y agrupa filas partidas."""
    in_header_zone = True
    mapped_lines: list[tuple[float, bool, int, str]] = []
    for ly0, _, lx0, lx1, txt in zone_lines:
        norm_txt = re.sub(r"\s+", " ", txt).strip()
        low_txt = norm_txt.lower()
        is_section_banner = bool(re.match(r"^(?:[ÁA]REA\s+FUNCIONAL|GRUPO\s+PROFESIONAL)\b", norm_txt, re.IGNORECASE))
        if in_header_zone and not is_section_banner:
            line_words = re.findall(r"[a-záéíóúüñ0-9ªº]+", low_txt)
            is_hdr_subphrase = bool(line_words) and any(w in raw_hdr_words for w in line_words) and all(
                w in raw_hdr_words or w in {"y", "o", "a", "de", "del", "la", "las", "los", "el", "en", "secc"}
                for w in line_words
            )
            is_hdr_ordinal_frag = lx0 >= col_x_bounds[0][1] - 4.0 and bool(
                re.fullmatch(r"(?:secc\.?\s*)?(?:y\s+)?\d+[ªº]?(?:\s*(?:,|y|a|[-–/])\s*\d*[ªº]?)*", low_txt)
            )
            if (
                low_txt in raw_hdr_cells
                or (len(low_txt) >= 3 and low_txt in raw_hdr_blob)
                or is_hdr_subphrase
                or is_hdr_ordinal_frag
            ):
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
            current_y, curr_is_banner = ly0, is_banner
            curr_col0 = [txt] if ci == 0 else []
            curr_vals = {ci: txt} if (not is_banner and ci > 0) else {}
        elif ci == 0:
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
            if prev_blob.count("(") > prev_blob.count(")") or (
                ((")" in c0_str and "(" not in c0_str) or prev_blob.endswith((",", "-")) or (bool(c0_str) and c0_str[0].islower()))
                and not vals
            ):
                if prev_blob.endswith("-"):
                    prev_parts[-1] = f"{prev_parts[-1][:-1]}{c0_str}".strip()
                else:
                    prev_parts.append(c0_str)
                logical_rows[-1][2].update(vals)
                continue
        logical_rows.append((False, [c0_str] if c0_str else [], dict(vals)))

    body: list[list[str]] = []
    for _, col0_parts, vals in logical_rows:
        row_cells = [""] * n_cols
        row_cells[0] = " ".join(col0_parts).strip()
        for ci, val in vals.items():
            if 0 < ci < len(row_cells):
                row_cells[ci] = val
        if any(row_cells):
            body.append(row_cells)
    return body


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
    next_tables = [t for t in next_finder.tables if t.col_count >= 5 and t.row_count >= 5] if next_finder and next_finder.tables else []
    if not next_tables:
        return None

    page_height = float(page.rect.height or 842.0)
    all_lines = _collect_page_text_lines_bbox(page)
    for next_tbl in next_tables:
        trimmed, row_colspans, col_x_bounds = _collect_vector_table_raw_rows(next_page, next_tbl)
        if not trimmed or len(col_x_bounds) < 5:
            continue
        banner_headings, hdr, _, hdr_consumed = _collapse_table_headers_and_body(trimmed, row_colspans)
        if not hdr or len(hdr) != len(col_x_bounds) or "columna 1" in [h.lower() for h in hdr]:
            continue

        markers = [m.lower() for m in (
            ([re.sub(r"^#+\s*", "", banner_headings[0]).strip()] if banner_headings else [])
            + ([hdr[0].strip()] if hdr[0] and hdr[0] != "Concepto / Nivel" else [])
        ) if len(m) >= 6]
        cont_y0 = next(
            (ly0 for ly0, _, _, _, txt in all_lines if ly0 >= min_y0 - 2.0 and any(m[:28] in txt.lower() or txt.lower() in m for m in markers)),
            None,
        )
        if cont_y0 is None or not markers:
            continue

        leaf_x_bounds = list(col_x_bounds)
        best_widths = [x1 - x0 for x0, x1 in leaf_x_bounds]
        for row_obj in next_tbl.rows:
            if sum(1 for c in row_obj.cells if c is not None) < len(leaf_x_bounds) // 2:
                continue
            for ci, cb in enumerate(row_obj.cells):
                if cb is not None and ci < len(leaf_x_bounds):
                    w = float(cb[2]) - float(cb[0])
                    if 0.0 < w < best_widths[ci]:
                        best_widths[ci] = w
                        leaf_x_bounds[ci] = (float(cb[0]), float(cb[2]))
        col_x_bounds = leaf_x_bounds

        raw_hdr_blob = " ".join(c.lower() for r in trimmed[:hdr_consumed] for c in r if c)
        raw_hdr_cells = {re.sub(r"\s+", " ", c).strip().lower() for r in trimmed[:hdr_consumed] for c in r if c and c.strip()}
        raw_hdr_words = set(re.findall(r"[a-záéíóúüñ0-9ªº]+", raw_hdr_blob))
        zone_lines = [
            it for it in all_lines
            if cont_y0 - 2.0 <= it[0] <= page_height - 40.0
            and it[2] <= col_x_bounds[-1][1] + 15.0
            and not is_bulletin_noise_line(it[4], include_standalone_territory_banners=True)
        ]
        if not zone_lines:
            continue
        body = _assemble_continuation_body(zone_lines, col_x_bounds, raw_hdr_blob, raw_hdr_cells, raw_hdr_words, len(hdr))
        if len(body) >= 3 and any(any(r[1:]) for r in body):
            return cont_y0, _format_markdown_table(banner_headings, hdr, body)
    return None


def _collect_text_items_outside_tables(
    page: pymupdf.Page,
    table_rects: list[pymupdf.Rect],
    *,
    cont_y0: Optional[float],
    layout: str,
    page_width: float,
    page_height: float,
    mid_x: float,
) -> list[tuple[pymupdf.Rect, bool, str]]:
    """Extrae los bloques de texto situados fuera de las tablas vectoriales detectadas."""
    items: list[tuple[pymupdf.Rect, bool, str]] = []
    for blk in page.get_text("dict").get("blocks", []):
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
            if any(tr.x0 - 2.0 <= lcx <= tr.x1 + 2.0 and tr.y0 - 2.0 <= lcy <= tr.y1 + 2.0 for tr in table_rects):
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
        plain_md = (
            f"### TABLA SALARIAL {raw_blk_txt}"
            if re.fullmatch(r"20[23]\d", raw_blk_txt) and 60.0 <= br.y0 and br.y1 <= page_height - 55.0 and any(tr.y0 >= br.y0 - 5.0 for tr in table_rects)
            else _format_plain_page_to_markdown(blk_text)
        )
        if not plain_md.strip():
            continue
        is_wide = layout == "double_column" and page_width > 0.0 and (br.x1 - br.x0) >= page_width * 0.55 and br.x0 < mid_x - 15.0 and br.x1 > mid_x + 15.0
        items.append((br, is_wide, plain_md.strip()))
    return items


def _order_and_promote_table_page_items(
    raw_items: list[tuple[pymupdf.Rect, bool, str]],
    *,
    layout: str,
    page_width: float,
    mid_x: float,
) -> list[str]:
    """Ordena los bloques en lectura natural (1 ó 2 columnas) y promociona títulos previos a tabla."""
    if layout == "double_column" and page_width > 0.0:
        col_rects = [rect for rect, is_wide, _ in raw_items if not is_wide]
        col_top_y = min((r.y0 for r in col_rects), default=float("inf"))
        col_bottom_y = max((r.y1 for r in col_rects), default=float("-inf"))

        def _sort_key(item: tuple[pymupdf.Rect, bool, str]) -> tuple[int, float, float]:
            rect, is_wide, _ = item
            if is_wide:
                group = 0 if rect.y1 <= col_top_y + 5.0 else (4 if rect.y0 >= col_bottom_y - 5.0 else 2)
            else:
                group = 1 if (rect.x0 + rect.x1) / 2.0 < mid_x else 3
            return (group, round(float(rect.y0), 1), round(float(rect.x0), 1))

        ordered_items = sorted(raw_items, key=_sort_key)
    else:
        ordered_items = sorted(raw_items, key=lambda item: (round(float(item[0].y0), 1), round(float(item[0].x0), 1)))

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
                and not re.match(r"(?i)^(?:art[íi]culo|cap[íi]tulo|t[íi]tulo|anexo|disposici[óo]n|nota|observaci)", collapsed)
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
    return merged_promoted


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
    tables = [t for t in finder.tables if _is_viable_vector_table(t)] if finder and finder.tables else []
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
            is_wide = layout == "double_column" and page_width > 0.0 and (rect.x1 - rect.x0) >= page_width * 0.55 and rect.x0 < mid_x - 15.0 and rect.x1 > mid_x + 15.0
            raw_items.append((rect, is_wide, table_md))

    cont_y0: Optional[float] = None
    if next_page is not None and layout == "single_column" and table_rects:
        cont = _extract_continuation_matrix_from_next_page(page, next_page, max(tr.y1 for tr in table_rects))
        if cont is not None:
            cont_y0, cont_md = cont
            raw_items.append((pymupdf.Rect(0.0, cont_y0, page_width, page_height), False, cont_md))

    raw_items.extend(
        _collect_text_items_outside_tables(
            page, table_rects, cont_y0=cont_y0, layout=layout, page_width=page_width, page_height=page_height, mid_x=mid_x
        )
    )
    if not raw_items:
        return None
    merged_promoted = _order_and_promote_table_page_items(raw_items, layout=layout, page_width=page_width, mid_x=mid_x)
    out = "\n\n".join(merged_promoted).strip()
    if "| ---" not in out:
        return None
    out = _normalize_spanish_thousands(_normalize_unicode_spaces(out))
    missing_total, _, _ = _count_missing_spanish_decimals(page.get_text("text"), out)
    return None if missing_total > 0 else out
