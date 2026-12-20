"""Extractores CPU de tablas por coordenadas, líneas de puntos y columnas bilingües."""

from __future__ import annotations

import re
from typing import Optional

import pymupdf

from src.domain.text_cleaning import is_bulletin_noise_line
from src.ingestion.pdf_table_grid import _extract_vector_table_md_by_clip
from src.ingestion.pdf_table_normalizer import _markdown_table_is_healthy
from src.ingestion.pdf_text import (
    _SPANISH_DECIMALS_RE,
    _count_missing_spanish_decimals,
    _format_plain_page_to_markdown,
    _is_coofficial_non_spanish_text,
    _normalize_spanish_thousands,
    _normalize_unicode_spaces,
)


def _format_dotted_leader_block_to_md(block_text: str) -> Optional[str]:
    """Convierte un bloque textual con líneas de puntos (`..... importe`) en tabla Markdown GFM limpia."""
    raw_lines = [_normalize_unicode_spaces(ln).strip() for ln in block_text.splitlines() if ln.strip()]
    if len(raw_lines) < 2 or sum(1 for ln in raw_lines if re.search(r"\.{3,}", ln)) < 2:
        return None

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
            lbl, v1, v2 = m.group(1).strip(" ."), m.group(2).strip(), (m.group(3) or "").strip()
            parsed_rows.append([lbl, v1, v2] if v2 else [lbl, v1])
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

    hdr: Optional[list[str]] = None
    extra_intro: list[str] = list(header_tokens)
    if header_tokens:
        parts = [p.strip() for p in re.split(r"\s{2,}", header_tokens[-1]) if p.strip()]
        if len(parts) == ncols:
            hdr, extra_intro = parts, header_tokens[:-1]
        elif ncols == 2 and len(parts) == 1 and re.search(r"(?i)(?:nivel|categor|modalidad|concepto|valor|mes|trienio|hora|€)", parts[0]):
            hdr = [parts[0], "Importe (€)"] if re.search(r"(?i)nivel", parts[0]) else ["Concepto / Modalidad", parts[0]]
            extra_intro = header_tokens[:-1]
        elif ncols == 2 and len(header_tokens) >= 2:
            tail_joined = " ".join(header_tokens[-2:]).strip()
            if len(tail_joined) <= 45 and not tail_joined.endswith("."):
                hdr, extra_intro = ["Concepto / Modalidad", tail_joined], header_tokens[:-2]
    if hdr is None:
        hdr = ["Concepto / Nivel", "Valor", "Total"][:ncols]

    md_parts: list[str] = []
    if extra_intro:
        md_parts.append(_format_plain_page_to_markdown("\n".join(extra_intro)))
    tbl_lines = [
        "| " + " | ".join(h.replace("|", "/").strip() for h in hdr) + " |",
        "| " + " | ".join(["---"] * ncols) + " |",
        *["| " + " | ".join(c.replace("|", "/").strip() for c in r) + " |" for r in parsed_rows],
    ]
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

    all_rects = [pymupdf.Rect(t.bbox) for t in raw_tables]
    filtered_tables: list[tuple[object, pymupdf.Rect]] = []
    for idx_t, (t, tr) in enumerate(zip(raw_tables, all_rects)):
        if t.row_count <= 3 and any(
            idx_o != idx_t
            and raw_tables[idx_o].row_count > t.row_count
            and tr.x0 - 6.0 <= o_r.x0 <= o_r.x1 <= tr.x1 + 6.0
            and tr.y0 - 6.0 <= o_r.y0 <= o_r.y1 <= tr.y1 + 6.0
            for idx_o, o_r in enumerate(all_rects)
        ):
            continue
        filtered_tables.append((t, tr))

    all_detected_rects = [tr for _, tr in filtered_tables]
    items: list[tuple[float, float, str]] = []
    for table, rect in filtered_tables:
        if table.row_count < 2 or table.col_count < 2 or (page_width > 0.0 and rect.x1 <= mid_x + 12.0):
            continue
        is_wide = (rect.x1 - rect.x0) >= page_width * 0.55 and rect.x0 < mid_x - 12.0 and rect.x1 > mid_x + 12.0
        table_md = _extract_vector_table_md_by_clip(page, table, bilingual_right_es=True)
        if not table_md or "| ---" not in table_md or (is_wide and _is_coofficial_non_spanish_text(table_md)):
            continue
        items.append((rect.y0, rect.x0, table_md))

    for blk in page.get_text("dict").get("blocks", []):
        if blk.get("type") != 0:
            continue
        bx0, by0, bx1, by1 = [float(v) for v in blk.get("bbox", (0, 0, 0, 0))]
        if by1 <= y_top or by0 >= y_bot or bx0 >= x_right_margin or bx1 <= mid_x + 12.0:
            continue
        cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
        if any(tr.x0 - 2.0 <= cx <= tr.x1 + 2.0 and tr.y0 - 2.0 <= cy <= tr.y1 + 2.0 for tr in all_detected_rects):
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
                block_text = "\n".join(_normalize_unicode_spaces("".join(sp.get("text", "") for sp in ln.get("spans", []))).strip() for ln in raw_lines)
                if _is_coofficial_non_spanish_text(block_text):
                    continue
        else:
            block_lines_clean = [
                ltxt
                for ln in raw_lines
                if float(ln["bbox"][0]) < x_right_margin
                and (ltxt := _normalize_unicode_spaces("".join(sp.get("text", "") for sp in ln.get("spans", []))).strip())
                and not is_bulletin_noise_line(ltxt, include_standalone_territory_banners=True)
                and not (re.fullmatch(r"\d{1,5}", ltxt) and (float(ln["bbox"][1]) <= 60.0 or float(ln["bbox"][1]) >= page_height - 55.0 or len(raw_lines) == 1))
            ]
            block_text = "\n".join(block_lines_clean)

        if not block_text.strip() or _is_coofficial_non_spanish_text(block_text):
            continue
        rendered = _format_dotted_leader_block_to_md(block_text) or _format_plain_page_to_markdown(block_text).strip()
        if rendered:
            items.append((by0, bx0, rendered))

    items.sort(key=lambda it: (round(it[0], 1), round(it[1], 1)))
    return _normalize_spanish_thousands("\n\n".join(content for _, _, content in items if content).strip())


def _parse_coordinate_scale_headers(line: str) -> Optional[list[str]]:
    """Detecta cabeceras multi-columna de escalas hosteleras mediante invariantes geométricos y tipográficos."""
    clean = _normalize_unicode_spaces(line).strip()
    if not clean or len(clean) > 160 or clean.endswith("."):
        return None
    if _SPANISH_DECIMALS_RE.search(clean):
        return None
    if re.match(r"(?i)^(?:art(?:[íi]c(?:ulo|le)|igo|ikulu\w*)|disposici[oó]n?|cap[íi]tul[oo]|cap[íi]tol)\b", clean):
        return None
    if re.fullmatch(r"(?i)SALARIO\s+BASE(?:\s+ANUAL|\s+MENSUAL)?", clean):
        return ["Categoría profesional", "Hora extra (€ / Salario base)"]

    scale_marker_re = re.compile(r"(?:\b\d+\s*\*|\b\d+[ªºa]\b|\b(?:I|II|III|IV|V|VI|VII|VIII)\b)")
    explicit_split = [p.strip() for p in re.split(r"\s*\|\s*|\s{2,}", clean) if p.strip()]
    has_explicit_gaps = len(explicit_split) >= 2
    if has_explicit_gaps:
        raw_cols = explicit_split
    else:
        # Cabeceras compactas separadas por espacio simple: tokens de estrella/ordinal/romano o grupos cortos
        compact_norm = re.sub(r"(\d+)\s+\*", r"\1*", clean)
        raw_cols = [tok.strip(" ,;/.-") for tok in compact_norm.split() if tok.strip(" ,;/.-")]

    if not (2 <= len(raw_cols) <= 12):
        return None
    if any(len(c) > 28 or len(c.split()) > 3 or re.search(r"[,:;!?]", c) for c in raw_cols):
        return None

    has_scale_marker = any(bool(scale_marker_re.search(c)) for c in raw_cols)
    all_short_upper = has_explicit_gaps and all(
        c.isupper() and any(ch.isalpha() for ch in c) for c in raw_cols
    )
    if not (has_scale_marker or all_short_upper):
        return None
    if not has_explicit_gaps and not all(bool(scale_marker_re.fullmatch(c)) for c in raw_cols):
        return None

    normalized_cols: list[str] = []
    for tok in raw_cols:
        t = re.sub(r"^(\d+)\s+\*$", r"\1*", re.sub(r"\s+", " ", tok).strip())
        if t and t not in normalized_cols:
            normalized_cols.append(t)
    return ["Categoría profesional", *normalized_cols] if len(normalized_cols) >= 2 else None


def _collect_stream_ordered_lines(
    doc: pymupdf.Document,
    page_indices: list[int],
) -> tuple[list[str], list[str]]:
    """Recopila líneas ordenadas por `(y0, x0)` de varias páginas para tablas por coordenadas."""
    ordered_lines: list[str] = []
    pdf_raw_chunks: list[str] = []
    for p_idx in page_indices:
        page = doc[p_idx]
        pdf_raw_chunks.append(page.get_text("text"))
        pw = float(page.rect.width or 595.0)
        ph = float(page.rect.height or 842.0)
        rows_by_y: dict[float, list[tuple[float, str]]] = {}
        for blk in page.get_text("dict").get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                x0, y0, _x1, y1 = ln["bbox"]
                if pw > 0.0 and x0 > pw * 0.90 and ph > pw:
                    continue
                txt = _normalize_unicode_spaces("".join(sp.get("text", "") for sp in ln.get("spans", []))).strip()
                if not txt or is_bulletin_noise_line(txt, include_standalone_territory_banners=True) or (
                    (y0 < 85.0 or y1 > ph - 45.0) and re.search(r"(?i)p[áa]gina|bop|número", txt)
                ):
                    continue
                matched_y = next((ky for ky in rows_by_y if abs(ky - y0) <= 2.5), None)
                if matched_y is None:
                    matched_y = float(y0)
                    rows_by_y[matched_y] = []
                rows_by_y[matched_y].append((float(x0), txt))

        for y_key in sorted(rows_by_y):
            joined = re.sub(r"\s{2,}", " ", " ".join(seg for _, seg in sorted(rows_by_y[y_key], key=lambda item: item[0]))).strip()
            if not joined or is_bulletin_noise_line(joined, include_standalone_territory_banners=True):
                continue
            j_strip = joined.strip()
            is_standalone_upper_head = (
                3 <= len(j_strip) <= 45
                and j_strip.isupper()
                and any(ch.isalpha() for ch in j_strip)
                and not re.search(r"[\d.,;:]", j_strip)
            )
            if (
                ordered_lines
                and re.match(r"(?i)^[ÁA]REA\s+FUNCIONAL\b", ordered_lines[-1])
                and not _SPANISH_DECIMALS_RE.search(joined)
                and not is_standalone_upper_head
                and not re.match(r"(?i)^(?:GRUPO\b|SECCI[ÓO]N\b|SALARIO\b|HORAS\b|TABLAS?\b|TAULAS?\b|T[ÁA]BOAS?\b)", joined)
                and _parse_coordinate_scale_headers(joined) is None
                and len(joined) <= 45
            ):
                ordered_lines[-1] = f"{ordered_lines[-1]} {joined}".strip()
                continue
            ordered_lines.append(joined)
    return ordered_lines, pdf_raw_chunks


def _extract_coordinate_table_stream_cpu(
    doc: pymupdf.Document,
    page_indices: list[int],
) -> Optional[str]:
    """Reconstruye en CPU tablas salariales continuas multi-página usando coordenadas `(y0, x0)` de PyMuPDF."""
    if not page_indices:
        return None
    ordered_lines, pdf_raw_chunks = _collect_stream_ordered_lines(doc, page_indices)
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
            table_rows, pending_subheads = [], []
            return
        title_parts = [p for p in (active_banner, active_section) if p]
        heading = " - ".join(title_parts) if title_parts else "Tabla Salarial"
        ncols = len(active_cols)
        md_tbl = [f"### {_esc(heading)}", "", "| " + " | ".join(_esc(c) for c in active_cols) + " |", "| " + " | ".join(["---"] * ncols) + " |"]
        for row in table_rows:
            padded = (row + [""] * ncols)[:ncols]
            md_tbl.append("| " + " | ".join(_esc(c) for c in padded) + " |")
        out_blocks.append("\n".join(md_tbl))
        table_rows, pending_subheads = [], []

    for line in ordered_lines:
        dec_matches = _SPANISH_DECIMALS_RE.findall(line)
        if dec_matches:
            first_m = _SPANISH_DECIMALS_RE.search(line)
            label = line[: first_m.start()].strip(" -–:|") if first_m else ""
            if not label:
                return None
            if active_cols is None:
                active_cols = ["Categoría profesional", "Importe (€)"] if len(dec_matches) == 1 else ["Categoría profesional"] + [f"Categoría {i + 1}" for i in range(len(dec_matches))]
            if len(dec_matches) != len(active_cols) - 1:
                return None
            for sub in pending_subheads:
                table_rows.append([f"**{sub}**"] + [""] * (len(active_cols) - 1))
            pending_subheads.clear()
            table_rows.append([label, *dec_matches])
            continue

        ln_strip = line.strip()
        is_upper_subsection = (
            3 <= len(ln_strip) <= 45
            and ln_strip.isupper()
            and any(ch.isalpha() for ch in ln_strip)
            and not re.search(r"[\d.,;:]", ln_strip)
            and not re.match(r"(?i)^(?:GRUPO\b|SALARIO\b|HORAS\b|ART(?:[ÍI]C|IGO)?\b|[ÁA]REA\b)", ln_strip)
        )
        if re.match(r"(?i)^(?:TABLAS?|TAULAS?|T[ÁA]BOAS?|TAULAK?)\s+SALARIAL(?:ES|S|IS)?\.?$", ln_strip):
            _flush_open_table()
            out_blocks.append(f"## {ln_strip.rstrip('.')}")
        elif re.match(r"(?i)^(?:SALARIO\s+BASE\s+(?:MENSUAL|ANUAL)|HORAS?\s+EXTRAS?)\s+20[23]\d\b", line):
            _flush_open_table()
            active_banner = ln_strip
            active_cols = None
        elif re.match(r"(?i)^SECCI[ÓO]N\s+\d+[ªa]?\b", line) or is_upper_subsection:
            if active_banner is None:
                out_blocks.append(f"- {ln_strip}")
            else:
                _flush_open_table()
                active_section, active_cols = ln_strip, None
        elif (parsed_cols := _parse_coordinate_scale_headers(line)) is not None:
            if table_rows:
                _flush_open_table()
            active_cols = parsed_cols
        elif table_rows and active_cols:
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
    return None if missing_total > 0 else _normalize_spanish_thousands(result)
