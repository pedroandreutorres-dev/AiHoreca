"""Normalización de cabeceras jerárquicas, filas partidas y validación estructural de tablas Markdown."""

from __future__ import annotations

import re

from src.ingestion.pdf_text import _SPANISH_DECIMALS_RE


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


def _merge_header_rows(top_row: list[str], sub_row: list[str], default_col0: str = "") -> list[str]:
    """Combina una cabecera superior agrupada con su subcabecera inmediata."""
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


def _strip_leading_banner_rows(
    trimmed: list[list[str]],
    row_colspans: list[bool],
) -> tuple[list[str], list[list[str]], list[bool], int]:
    """Extrae filas iniciales de título a ancho completo convirtiéndolas en encabezados `###`."""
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
    return banner_headings, trimmed, row_colspans, orig_row_idx


def _resolve_collapsed_header_and_body(
    trimmed: list[list[str]],
    banner_headings: list[str],
    consumed_header_rows: int,
) -> tuple[list[str], list[list[str]], int]:
    """Detecta cabeceras de 1, 2 o 3 filas jerárquicas y separa el cuerpo de datos."""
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
            hdr.append(f"{last_top} - {leaf}" if last_top and leaf else (last_top or leaf))
        return hdr, trimmed[3:], consumed_header_rows + 3
    if (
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
        return hdr, trimmed[2:], consumed_header_rows + 2
    if len(trimmed) >= 2 and not trimmed[1][0] and all(trimmed[1][1:]):
        return _merge_header_rows(trimmed[0], trimmed[1]), trimmed[2:], consumed_header_rows + 2
    if (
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
        return _merge_header_rows(trimmed[0], trimmed[1]), trimmed[2:], consumed_header_rows + 2
    if (
        len(trimmed) >= 3
        and not trimmed[0][0]
        and any(trimmed[0][1:])
        and trimmed[1][0]
        and all(not c for c in trimmed[1][1:])
        and not trimmed[2][0]
        and all(trimmed[2][1:])
    ):
        hdr = _merge_header_rows(trimmed[0], trimmed[2], default_col0="Categoría / Nivel")
        return hdr, [trimmed[1], *trimmed[3:]], consumed_header_rows + 3
    if (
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
        return hdr, trimmed[2:], consumed_header_rows + 2
    if (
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
        return [trimmed[1][0], *trimmed[0][1:]], trimmed[2:], consumed_header_rows + 2
    if (
        len(trimmed) >= 3
        and trimmed[0][0]
        and all(trimmed[0][1:])
        and not trimmed[1][0]
        and any(trimmed[1][1:])
        and not all(trimmed[1][1:])
        and not _SPANISH_DECIMALS_RE.search(" ".join(trimmed[1]))
        and all(len(c.strip()) <= 18 and not re.search(r"\d", c) for c in trimmed[1][1:] if c)
    ):
        hdr = [
            f"{trimmed[0][i]} {trimmed[1][i].strip()}".strip()
            if i < len(trimmed[1]) and trimmed[1][i]
            else trimmed[0][i]
            for i in range(len(trimmed[0]))
        ]
        return hdr, trimmed[2:], consumed_header_rows + 2
    if _is_headless_table_start(trimmed) or (
        banner_headings
        and not (
            len(trimmed) >= 2
            and all(c.strip() for c in trimmed[0][1:])
            and not any(_SPANISH_DECIMALS_RE.search(c) or re.search(r"\d", c) for c in trimmed[0])
            and any(re.search(r"[A-Za-zÁÉÍÓÚáéíóúÑñ]{3,}", c) for c in trimmed[0][1:])
        )
    ):
        return _synthesize_headless_headers(trimmed), trimmed, consumed_header_rows
    return list(trimmed[0]), trimmed[1:], consumed_header_rows + 1


def _normalize_collapsed_table_body(
    hdr: list[str],
    body: list[list[str]],
    *,
    bilingual_right_es: bool,
) -> tuple[list[str], list[list[str]]]:
    """Rellena cabeceras vacías, reensambla descripciones partidas y separa importes fusionados."""
    if hdr and _escape_md_cell(hdr[0]) in ("", "—", "–", "-") and any(_escape_md_cell(r[0]) for r in body if r):
        hdr[0] = "Concepto / Nivel"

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
                and (not body[bi + 1][0] or row[0].endswith("-") or body[bi + 1][0][:1].islower())
            ):
                nxt = body[bi + 1]
                if nxt[0]:
                    row[0] = f"{row[0][:-1]}{nxt[0]}".strip() if row[0].endswith("-") else f"{row[0]} {nxt[0]}".strip()
                for ci in range(1, len(row)):
                    row[ci] = nxt[ci] if ci < len(nxt) else ""
                merged_body.append(row)
                bi += 2
                continue
            merged_body.append(row)
            bi += 1
        body = merged_body

    fixed_body: list[list[str]] = []
    mon_tok = r"(?:\d{1,3}(?:\.\d{3})*|\d+),\d{2}(?:\s*€)?"
    for r in body:
        row_vals = list(r)
        if len(row_vals) >= 3 and row_vals[0] and all(not c for c in row_vals[1:]):
            n_trail = len(row_vals) - 1
            m_trail = re.match(rf"^(.*?)\s+({mon_tok}(?:\s+{mon_tok}){{{n_trail - 1}}})$", row_vals[0].strip())
            if m_trail:
                extracted = re.findall(mon_tok, m_trail.group(2))
                if len(extracted) == n_trail:
                    row_vals = [m_trail.group(1).strip(), *[v.strip() for v in extracted]]
        fixed_body.append(row_vals)
    return hdr, fixed_body


def _collapse_table_headers_and_body(
    trimmed: list[list[str]],
    row_colspans: list[bool],
    *,
    bilingual_right_es: bool = False,
) -> tuple[list[str], list[str], list[list[str]], int]:
    """Colapsa cabeceras jerárquicas multi-fila y normaliza filas con valores monetarios fusionados."""
    banner_headings, trimmed, row_colspans, orig_row_idx = _strip_leading_banner_rows(trimmed, row_colspans)
    hdr, body, consumed_header_rows = _resolve_collapsed_header_and_body(trimmed, banner_headings, orig_row_idx)
    if (
        hdr
        and all(hdr)
        and len(body) >= 2
        and not body[0][0]
        and any(body[0][1:])
        and not all(body[0][1:])
        and any(body[1][1:])
        and not _SPANISH_DECIMALS_RE.search(" ".join(body[0]))
        and all(len(c.strip()) <= 18 and not re.search(r"\d", c) for c in body[0][1:] if c)
    ):
        hdr = [
            f"{hdr[i]} {body[0][i].strip()}".strip()
            if i < len(body[0]) and body[0][i]
            else hdr[i]
            for i in range(len(hdr))
        ]
        body = body[1:]
        consumed_header_rows += 1
    hdr, fixed_body = _normalize_collapsed_table_body(hdr, body, bilingual_right_es=bilingual_right_es)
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
                if any(not h for h in headers[1:]) or _SPANISH_DECIMALS_RE.search(hdr_ln):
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
