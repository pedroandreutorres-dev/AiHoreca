"""Motor de ingesta híbrida automatizada (PyMuPDF en CPU + Google GenAI Multimodal).

Escalable a las 50 provincias sin reglas ni expresiones regulares hardcodeadas por territorio:
1. Detección automática de límites [start_page, end_page] y clasificación con PyMuPDF + Gemini + Pydantic.
2. Extracción híbrida: texto articulado directo en CPU con PyMuPDF y páginas con tablas vía PDF nativo en Gemini.
3. Auto-Errata Patcher: extracción estructurada de parches {donde_dice, debe_decir} con Pydantic y aplicación automática.
"""

from __future__ import annotations

import argparse

import base64

from collections import Counter

import json

import logging

import os

import re

import subprocess

import sys

import tempfile

import time

from pathlib import Path

from typing import Optional

import pymupdf

import pymupdf4llm

from google import genai

from google.genai import types

from pydantic import BaseModel

from src.config import (
    GEMINI_FALLBACK_MODELS,
    GEMINI_FAST_MODEL,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    get_genai_client,
)

from src.ingestion.schemas import (
    DocumentBoundary,
    DocumentManifestEntry,
    ErrataPatchList,
)

from src.llm.client import (
    _INGEST_COOLDOWN_UNTIL as _MODEL_COOLDOWN_UNTIL,
    generate_content_with_fallback,
)

from src.ingestion.pdf_tables import (
    _collapse_table_headers_and_body,
    _collect_vector_table_raw_rows,
    _escape_md_cell,
    _extract_bilingual_right_es_page_cpu,
    _extract_clean_vector_table_page_cpu,
    _extract_continuation_matrix_from_next_page,
    _extract_coordinate_table_stream_cpu,
    _extract_vector_table_md_by_clip,
    _extract_vector_tables_page_cpu,
    _format_dotted_leader_block_to_md,
    _format_markdown_table,
    _has_clean_vector_table_grid,
    _is_headless_table_start,
    _is_viable_vector_table,
    _markdown_table_is_healthy,
    _page_has_complex_table,
    _parse_coordinate_scale_headers,
    _stitch_headless_continuation_tables,
    _synthesize_headless_headers,
)
from src.domain.text_cleaning import is_bulletin_noise_line
from src.ingestion.pdf_text import (
    _HEADING_PERIOD_SUBTITLE_RE,
    _NON_SPANISH_COOFFICIAL_TOKENS,
    _SPANISH_DECIMALS_RE,
    _SPANISH_LANGUAGE_TOKENS,
    _THOUSANDS_SPACE_RE,
    _apply_text_markers,
    _clean_gemini_markdown_output,
    _count_missing_spanish_decimals,
    _extract_bilingual_right_es_page_text,
    _extract_double_column_page_text,
    _format_plain_page_to_markdown,
    _is_coofficial_non_spanish_text,
    _is_scanned_page,
    _merge_heading_period_subtitles,
    _normalize_spanish_thousands,
    _normalize_unicode_spaces,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)

logger = logging.getLogger(__name__)

def _generate_with_fallback(
    client: genai.Client,
    contents: object,
    config: types.GenerateContentConfig,
    models: tuple[str, ...] = GEMINI_FALLBACK_MODELS,
) -> types.GenerateContentResponse:
    """Delegado al cliente LLM unificado (`src.llm.client.generate_content_with_fallback`)."""
    return generate_content_with_fallback(
        client=client,
        contents=contents,
        config=config,
        models=models,
    )

def build_pdf_page_index(pdf_path: Path) -> tuple[int, str]:
    """Construye en CPU (<0.1s) un resumen ligero de cabeceras y pies de cada página del PDF."""
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    summary_lines: list[str] = []

    for idx in range(total_pages):
        page_num = idx + 1
        page = doc[idx]
        raw_text = _normalize_unicode_spaces(page.get_text("text"))
        lines = [
            line.strip()
            for line in raw_text.splitlines()
            if line.strip()
            and not is_bulletin_noise_line(line.strip(), include_standalone_territory_banners=True)
            and not re.fullmatch(r"\d{1,5}", line.strip())
        ]
        head = " | ".join(lines[:5])[:260]
        tail = " | ".join(lines[-2:])[:140] if len(lines) > 5 else ""
        summary_lines.append(
            f"PÁG {page_num}/{total_pages}: [INICIO] {head}"
            + (f" ... [FINAL] {tail}" if tail else "")
        )

    doc.close()
    return total_pages, "\n".join(summary_lines)

def detect_document_boundaries(
    pdf_path: Path,
    client: Optional[genai.Client] = None,
) -> DocumentBoundary:
    """Detecta automáticamente el tipo de documento, territorio y páginas [start_page, end_page]."""
    genai_client = client or get_genai_client()
    total_pages, page_index_text = build_pdf_page_index(pdf_path)

    prompt = (
        f"Analiza el siguiente índice por páginas del archivo PDF '{pdf_path.name}' "
        f"(total: {total_pages} páginas).\n\n"
        "REGLAS CRÍTICAS DE DELIMITACIÓN:\n"
        "1. Si el PDF es un Boletín Oficial que contiene anuncios de otras administraciones "
        "(Ayuntamientos, Juntas Vecinales, Carreteras, Confederaciones Hidrográficas, sumarios del boletín) "
        "además del Convenio Colectivo de Hostelería, debes fijar 'start_page' en la página exacta donde "
        "empieza el título y Artículo 1 del Convenio Colectivo de Hostelería (saltándote también la página "
        "de resolución administrativa previa y el índice/sumario de capítulos si existen antes del articulado).\n"
        "2. Fija 'end_page' en la última página que pertenezca al Convenio Colectivo de Hostelería "
        "(incluyendo todos sus Anexos y Tablas Salariales), deteniéndote ANTES de cualquier anuncio "
        "posterior de otros organismos públicos.\n"
        "3. En cualquier documento (incluido el Estatuto de los Trabajadores o convenios aislados), salta "
        "las páginas iniciales de resolución administrativa de registro, preámbulos de Real Decreto e "
        "índices/sumarios de contenidos con puntos ('...'), fijando 'start_page' en la página donde "
        "comienza el Título I, Capítulo I o Artículo 1 (salvo en correcciones de erratas o acuerdos "
        "modificativos que empiecen directamente en la página 1).\n\n"
        f"ÍNDICE DE PÁGINAS:\n{page_index_text}"
    )

    response = _generate_with_fallback(
        client=genai_client,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=DocumentBoundary,
        ),
    )

    boundary = DocumentBoundary.model_validate_json(response.text)
    boundary.start_page = max(1, min(boundary.start_page, total_pages))
    boundary.end_page = max(boundary.start_page, min(boundary.end_page, total_pages))
    return boundary

_TABLE_EXTRACTION_PROMPT = (
    "Extrae íntegramente el contenido de estas páginas pertenecientes a un Convenio Colectivo "
    "de Hostelería en formato GitHub-Flavored Markdown.\n"
    "REGLAS ESTRICTAS:\n"
    "1. Ignora cabeceras y pies de página del boletín oficial (números de página, URLs, códigos CVE).\n"
    "2. Formatea TODAS las tablas salariales o de datos utilizando exclusivamente sintaxis de tabla "
    "Markdown estándar (`| Columna 1 | Columna 2 | ... |`). Prohibido usar etiquetas HTML `<table>`.\n"
    "3. Si una celda abarca varias filas (rowspan), repite el valor correspondiente en cada fila para "
    "que todas las filas tengan exactamente el mismo número de columnas y ningún importe salarial "
    "quede desplazado.\n"
    "4. Devuelve únicamente el Markdown limpio, sin bloques de código envolventes (```markdown).\n"
    "5. Formatea el título general del bloque o documento (incluyendo su periodo/año de vigencia, p. ej. "
    "`## TABLA DE RETRIBUCIONES - Del 1 de enero a 31 de diciembre de 2026` o `## SECCIÓN...`) siempre como "
    "encabezado Markdown nivel 2 (`##`), y coloca encima de cada sub-tabla su propio encabezado nivel 3 (`###`, "
    "p. ej. `### Salarios base mensuales`, `### Hoteles/Apartamentos 5 y 4 estrellas`, `### Desde 01/01/2026 hasta "
    "31/12/2026 (provisionales)`, `### Conceptos económicos...`), evitando agrupar varias sub-tablas sin título "
    "Markdown propio; incluye subtítulos diferenciados `### SALARIOS MES` y `### SALARIOS HORA` cuando una página "
    "contenga ambas modalidades, y formatea los importes españoles sin espacio tras el punto de millar "
    "(`1.623,07`, nunca `1. 623,07`).\n"
    "6. NUNCA omitas ni descartes la primera columna izquierda de puestos de trabajo, ocupaciones, "
    "categorías profesionales, niveles o conceptos económicos, aunque en el PDF su celda de cabecera aparezca "
    "en blanco o combinada: crea siempre una primera columna explícita (p. ej. `Categoría / Puesto` u "
    "`Ocupación / Puesto`) y transcribe íntegramente el nombre literal de cada fila y de cada cabecera de "
    "columna sin recortar letras ni truncar encabezados. Cuando una tabla tenga varias filas de cabecera "
    "jerárquica o celdas agrupadas horizontalmente (colspan), colápsalas en una única fila de cabeceras "
    "explícitas y autocontenidas (p. ej. `TIPO A 5*`, `TIPO A 4*`, ..., `TIPO C Especial`, `TIPO D Secc. 6ª y 8ª`) "
    "sin dejar columnas con encabezado vacío."
)

_SCANNED_OCR_PROMPT = (
    "Transcribe íntegramente el texto y las tablas de estas páginas escaneadas pertenecientes a un "
    "Convenio Colectivo de Hostelería en formato GitHub-Flavored Markdown.\n"
    "REGLAS ESTRICTAS:\n"
    "1. Ignora cabeceras, pies de página, sellos o marcas laterales del boletín oficial.\n"
    "2. Reconstruye la estructura con títulos (`##`, `###`) para capítulos, secciones y artículos.\n"
    "3. Formatea TODAS las tablas con sintaxis Markdown estándar (`| Columna 1 | Columna 2 | ... |`), "
    "sin HTML `<table>`, repitiendo categorías o celdas combinadas para conservar alineación.\n"
    "4. Devuelve únicamente el Markdown limpio, sin bloques envolventes (```markdown), y formatea los "
    "importes españoles sin espacio tras el punto de millar (`1.623,07`, nunca `1. 623,07`)."
)

class _ScannedPageExtractSchema(BaseModel):
    """Esquema estructurado mínimo para recuperar páginas escaneadas ante filtros RECITATION."""

    markdown_content: str

def _has_recitation_finish_reason(response: object) -> bool:
    """Detecta si algún candidato de Gemini se detuvo por filtro de recitación literal (RECITATION)."""
    for cand in getattr(response, "candidates", None) or []:
        finish_reason = getattr(cand, "finish_reason", None)
        if "RECITATION" in str(finish_reason or "").upper():
            return True
    return False

def _ocr_clip_with_local_cpu(page: pymupdf.Page, clip: pymupdf.Rect) -> str:
    """Red de seguridad 100% local en CPU para recortes escaneados cuando Gemini bloquea por RECITATION."""
    png_bytes = page.get_pixmap(dpi=300, clip=clip, colorspace=pymupdf.csGRAY).tobytes("png")
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        ocr_engine = RapidOCR()
        result, _ = ocr_engine(png_bytes)
        if result:
            raw_lines = [str(item[1]).strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
            if raw_lines:
                return _format_plain_page_to_markdown("\n".join(raw_lines))
    except Exception:
        pass

    if sys.platform != "win32":
        return ""

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tf.write(png_bytes)
            tmp_path = tf.name
        escaped_path = tmp_path.replace("'", "''")
        ps_script = (
            "Add-Type -AssemblyName System.Runtime.WindowsRuntime\n"
            "$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]\n"
            "$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType=WindowsRuntime]\n"
            "$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]\n"
            "$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | "
            "Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 "
            "-and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]\n"
            "function Await($op, $t) { $task = $asTaskGeneric.MakeGenericMethod($t).Invoke($null, @($op)); $task.Wait(); return $task.Result }\n"
            "$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()\n"
            "if ($null -eq $engine) { exit 0 }\n"
            f"$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{escaped_path}')) ([Windows.Storage.StorageFile])\n"
            "$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])\n"
            "$dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])\n"
            "$bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])\n"
            "$res = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])\n"
            "foreach ($ln in $res.Lines) { Write-Output $ln.Text }\n"
        )
        encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-EncodedCommand", encoded],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        raw_text = (proc.stdout or "").strip()
        return _format_plain_page_to_markdown(raw_text) if raw_text else ""
    except Exception as exc:
        logger.warning("  -> Falló OCR local en CPU (%s).", exc)
        return ""
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

def _extract_clip_with_recitation_bisection(
    page: pymupdf.Page,
    clip: pymupdf.Rect,
    client: genai.Client,
    *,
    depth: int = 0,
    max_depth: int = 2,
) -> str:
    """Extrae un recorte PNG de página mediante bisección horizontal recursiva ante RECITATION y red local CPU."""
    png_part = types.Part.from_bytes(
        data=page.get_pixmap(dpi=200, clip=clip).tobytes("png"),
        mime_type="image/png",
    )
    clip_prompt = (
        "Extrae en Markdown estructurado todo el texto normativo, números de artículo, disposiciones y tablas "
        "visibles en este recorte oficial de boletín. Conserva literalmente cifras, ordinales y encabezados "
        "sin añadir comentarios ni omitir líneas."
    )
    resp = _generate_with_fallback(
        client=client,
        contents=[png_part, clip_prompt],
        config=types.GenerateContentConfig(temperature=0.0),
    )
    _warn_if_max_tokens(resp, [page.number])
    md_out = _clean_gemini_markdown_output(resp.text or "")
    if md_out and not _has_recitation_finish_reason(resp):
        return md_out

    if depth < max_depth:
        mid = (clip.y0 + clip.y1) / 2.0
        logger.warning(
            "  -> RECITATION/vacío en pág. %d (depth=%d); bisectando horizontalmente en dos mitades...",
            page.number + 1,
            depth,
        )
        top_md = _extract_clip_with_recitation_bisection(
            page, pymupdf.Rect(clip.x0, clip.y0, clip.x1, mid), client, depth=depth + 1, max_depth=max_depth
        )
        bot_md = _extract_clip_with_recitation_bisection(
            page, pymupdf.Rect(clip.x0, mid, clip.x1, clip.y1), client, depth=depth + 1, max_depth=max_depth
        )
        return "\n\n".join(p.strip() for p in (top_md, bot_md) if p and p.strip())

    json_resp = _generate_with_fallback(
        client=client,
        contents=[
            png_part,
            "Transcribe en JSON (campo markdown_content) todo el contenido normativo y tablas de este recorte oficial conservando cifras y columnas.",
        ],
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=_ScannedPageExtractSchema,
        ),
    )
    try:
        parsed = _ScannedPageExtractSchema.model_validate_json(json_resp.text or "{}")
        json_md = _clean_gemini_markdown_output(parsed.markdown_content)
        if json_md:
            return json_md
    except Exception:
        pass

    logger.warning(
        "  -> Activando OCR local en CPU en pág. %d (cuadrante depth=%d)...",
        page.number + 1,
        depth,
    )
    return _ocr_clip_with_local_cpu(page, clip)

def _warn_if_max_tokens(response: types.GenerateContentResponse, page_indices: list[int]) -> None:
    """Registra una advertencia si algún candidato de Gemini terminó por límite de tokens."""
    for cand in getattr(response, "candidates", None) or []:
        finish_reason = getattr(cand, "finish_reason", None)
        finish_name = getattr(finish_reason, "name", str(finish_reason or "")).upper()
        if "MAX_TOKENS" in finish_name:
            logger.warning(
                "  -> AVISO: Gemini finalizó por MAX_TOKENS en páginas %s; revisar posible truncamiento.",
                [p_idx + 1 for p_idx in page_indices],
            )
            break

def _extract_pdf_pages_with_gemini(
    doc: pymupdf.Document,
    page_indices: list[int],
    client: genai.Client,
    prompt: str,
    *,
    allow_text_layout_fallback: bool = True,
) -> str:
    """Recorta en memoria páginas de un PDF y las transcribe a Markdown vía Gemini."""
    sub_doc = pymupdf.open()
    for p_idx in page_indices:
        sub_doc.insert_pdf(doc, from_page=p_idx, to_page=p_idx)
    pdf_bytes = sub_doc.tobytes()
    sub_doc.close()

    raw_layout_pages = (
        [
            f"--- PÁGINA {p_idx + 1} ---\n" + doc[p_idx].get_text("text", sort=True)
            for p_idx in page_indices
        ]
        if allow_text_layout_fallback
        else []
    )
    layout_anchor = (
        "\n\nREFERENCIA LITERAL DEL TEXTO ALINEADO (úsala junto al PDF visual para no omitir ninguna columna "
        "izquierda de puestos/categorías ni recortar cabeceras o importes):\n"
        + "\n\n".join(raw_layout_pages)
        if raw_layout_pages
        else ""
    )

    try:
        response = _generate_with_fallback(
            client=client,
            contents=[
                types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                prompt + layout_anchor,
            ],
            config=types.GenerateContentConfig(temperature=0.0),
        )
    except Exception as exc:
        if allow_text_layout_fallback:
            logger.warning(
                "  -> Respaldo por texto estructurado activado tras timeout/error en bytes PDF (%s)...",
                exc,
            )
            response = _generate_with_fallback(
                client=client,
                contents=prompt + "\n\nTEXTO CON LAYOUT DE PÁGINAS:\n" + "\n\n".join(raw_layout_pages),
                config=types.GenerateContentConfig(temperature=0.0),
            )
        else:
            logger.warning(
                "  -> Respaldo por imagen PNG activado tras error en bytes PDF escaneados (%s)...",
                exc,
            )
            image_parts = [
                types.Part.from_bytes(
                    data=doc[p_idx].get_pixmap(dpi=200).tobytes("png"),
                    mime_type="image/png",
                )
                for p_idx in page_indices
            ]
            response = _generate_with_fallback(
                client=client,
                contents=[*image_parts, prompt],
                config=types.GenerateContentConfig(temperature=0.0),
            )

    _warn_if_max_tokens(response, page_indices)
    md_out = _clean_gemini_markdown_output(response.text or "")

    if not md_out or _has_recitation_finish_reason(response):
        human_pages = [p_idx + 1 for p_idx in page_indices]
        logger.warning(
            "  -> Salida vacía o RECITATION en páginas %s; activando recuperación PNG por página / bisección...",
            human_pages,
        )
        recovered_parts: list[str] = []
        for single_idx in page_indices:
            part_md = _extract_clip_with_recitation_bisection(
                doc[single_idx],
                doc[single_idx].rect,
                client,
                depth=0,
                max_depth=2,
            )
            if part_md.strip():
                recovered_parts.append(part_md.strip())
        md_out = "\n\n".join(recovered_parts)

    if allow_text_layout_fallback and raw_layout_pages:
        layout_joined = "\n".join(raw_layout_pages)
        missing_total, pdf_total, sample_missing = _count_missing_spanish_decimals(layout_joined, md_out)
        if pdf_total >= 4 and missing_total > 0:
            human_pages = [p_idx + 1 for p_idx in page_indices]
            logger.warning(
                "  -> Déficit decimal detectado en páginas %s (%d/%d faltantes, ejemplos=%s); "
                "reintentando con modelo alternativo y refuerzo anti-fusión...",
                human_pages,
                missing_total,
                pdf_total,
                sample_missing[:5],
            )
            repair_addendum = (
                f"\n\nATENCIÓN CRÍTICA DE AUDITORÍA: En tu intento anterior faltaron {missing_total} de {pdf_total} "
                f"importes decimales del PDF (ejemplos omitidos: {', '.join(sample_missing[:6])}). "
                "PROHIBIDO fusionar o eliminar columnas adyacentes aunque compartan importes idénticos "
                "(p. ej. si 2 o 3 columnas de establecimiento tienen exactamente el mismo importe, debes emitir "
                "CADA columna por separado). Emite obligatoriamente tantas columnas monetarias por fila como importes "
                "haya en cada línea de la REFERENCIA LITERAL DEL TEXTO ALINEADO."
            )
            retry_models = (
                (*GEMINI_FALLBACK_MODELS[1:], GEMINI_FALLBACK_MODELS[0])
                if len(GEMINI_FALLBACK_MODELS) > 1
                else GEMINI_FALLBACK_MODELS
            )
            try:
                retry_resp = _generate_with_fallback(
                    client=client,
                    contents=[
                        types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                        prompt + layout_anchor + repair_addendum,
                    ],
                    config=types.GenerateContentConfig(temperature=0.0),
                    models=retry_models,
                )
                _warn_if_max_tokens(retry_resp, page_indices)
                retry_md = _clean_gemini_markdown_output(retry_resp.text or "")
                retry_missing, _, _ = _count_missing_spanish_decimals(layout_joined, retry_md)
                if retry_missing < missing_total:
                    logger.info(
                        "  -> Reintento mejoró paridad en páginas %s: faltantes %d -> %d.",
                        human_pages,
                        missing_total,
                        retry_missing,
                    )
                    md_out = retry_md
            except Exception as exc:
                logger.warning("  -> Falló el reintento de paridad en páginas %s (%s).", human_pages, exc)

    return md_out

def _extract_table_pages_with_gemini(
    doc: pymupdf.Document,
    page_indices: list[int],
    client: genai.Client,
) -> str:
    """Recorta en memoria un conjunto de páginas con tablas y las convierte a Markdown vía Gemini."""
    return _extract_pdf_pages_with_gemini(
        doc=doc,
        page_indices=page_indices,
        client=client,
        prompt=_TABLE_EXTRACTION_PROMPT,
        allow_text_layout_fallback=True,
    )

def _extract_scanned_pages_with_gemini(
    doc: pymupdf.Document,
    page_indices: list[int],
    client: genai.Client,
) -> str:
    """Transcribe mediante OCR multimodal en Gemini páginas escaneadas (imagen sin capa de texto)."""
    return _extract_pdf_pages_with_gemini(
        doc=doc,
        page_indices=page_indices,
        client=client,
        prompt=_SCANNED_OCR_PROMPT,
        allow_text_layout_fallback=False,
    )

def extract_hybrid_markdown(
    pdf_path: Path,
    boundary: DocumentBoundary | DocumentManifestEntry,
    client: Optional[genai.Client] = None,
    max_table_batch_size: int = 2,
) -> str:
    """Extrae el rango [start_page, end_page] combinando adaptadores CPU (1 col / 2 col / rejilla limpia) y Gemini (tablas complejas / OCR)."""
    genai_client = client
    doc = pymupdf.open(pdf_path)

    layout = getattr(boundary, "layout", "single_column")
    force_gemini_pages = set(getattr(boundary, "force_gemini_pages", []) or [])
    skip_pages = set(getattr(boundary, "skip_pages", []) or [])

    start_idx = boundary.start_page - 1
    end_idx = boundary.end_page - 1

    markdown_parts: list[str] = []
    pending_table_pages: list[int] = []
    pending_coord_table_pages: list[int] = []
    pending_scanned_pages: list[int] = []

    def _client() -> genai.Client:
        nonlocal genai_client
        if genai_client is None:
            genai_client = get_genai_client()
        return genai_client

    def flush_table_batch() -> None:
        nonlocal pending_table_pages
        if not pending_table_pages:
            return
        human_pages = [p + 1 for p in pending_table_pages]
        logger.info(
            "  -> Extrayendo lote de páginas con tablas sin rejilla %s vía Gemini...",
            human_pages,
        )
        table_md = _extract_table_pages_with_gemini(
            doc, pending_table_pages, _client()
        )
        markdown_parts.append(table_md)
        pending_table_pages = []

    def flush_coord_table_stream() -> None:
        nonlocal pending_coord_table_pages
        if not pending_coord_table_pages:
            return
        human_pages = [p + 1 for p in pending_coord_table_pages]
        coord_md = _extract_coordinate_table_stream_cpu(doc, pending_coord_table_pages)
        if coord_md is not None:
            flush_table_batch()
            logger.info(
                "  -> Extrayendo flujo continuo de tablas por coordenadas (págs. %s) en CPU (0%% déficit decimal)...",
                human_pages,
            )
            markdown_parts.append(coord_md)
            pending_coord_table_pages = []
            return
        pages_fallback = list(pending_coord_table_pages)
        pending_coord_table_pages = []
        for cp_idx in pages_fallback:
            enqueue_table_page(doc[cp_idx], cp_idx)

    def flush_scanned_batch() -> None:
        nonlocal pending_scanned_pages
        if not pending_scanned_pages:
            return
        human_pages = [p + 1 for p in pending_scanned_pages]
        logger.info(
            "  -> Transcribiendo lote de páginas escaneadas %s vía Gemini OCR...",
            human_pages,
        )
        scanned_md = _extract_scanned_pages_with_gemini(
            doc, pending_scanned_pages, _client()
        )
        markdown_parts.append(scanned_md)
        pending_scanned_pages = []

    def enqueue_table_page(page_obj: pymupdf.Page, page_index: int) -> None:
        is_dense_page = len(page_obj.get_text("text")) >= 6000
        if is_dense_page and pending_table_pages:
            flush_table_batch()
        pending_table_pages.append(page_index)
        if is_dense_page or len(pending_table_pages) >= max_table_batch_size:
            flush_table_batch()

    for p_idx in range(start_idx, end_idx + 1):
        human_page = p_idx + 1
        if human_page in skip_pages:
            flush_coord_table_stream()
            flush_table_batch()
            flush_scanned_batch()
            logger.info("  -> Omitiendo página %d por directiva skip_pages del manifiesto.", human_page)
            continue

        page = doc[p_idx]

        if human_page in force_gemini_pages:
            flush_coord_table_stream()
            flush_scanned_batch()
            enqueue_table_page(page, p_idx)
            continue

        if layout == "scanned_ocr" or _is_scanned_page(page):
            flush_coord_table_stream()
            flush_table_batch()
            pending_scanned_pages.append(p_idx)
            if len(pending_scanned_pages) >= max_table_batch_size:
                flush_scanned_batch()
            continue

        flush_scanned_batch()
        if layout == "bilingual_right_es":
            flush_coord_table_stream()
            flush_table_batch()
            bilingual_md = _extract_bilingual_right_es_page_cpu(page)
            if bilingual_md:
                markdown_parts.append(bilingual_md)
            continue

        if _page_has_complex_table(page):
            if _has_clean_vector_table_grid(page):
                flush_coord_table_stream()
                flush_table_batch()
                logger.info(
                    "  -> Extrayendo tabla con rejilla vectorial limpia (pág. %d) en CPU (pymupdf4llm)...",
                    human_page,
                )
                markdown_parts.append(_extract_clean_vector_table_page_cpu(doc, p_idx))
            else:
                next_page_obj = doc[p_idx + 1] if p_idx + 1 <= end_idx else None
                clip_md = _extract_vector_tables_page_cpu(
                    page,
                    layout=layout,
                    next_page=next_page_obj,
                )
                if clip_md is not None and _markdown_table_is_healthy(clip_md):
                    flush_coord_table_stream()
                    flush_table_batch()
                    logger.info(
                        "  -> Extrayendo tablas vectoriales por clip de celda (pág. %d) en CPU (0%% déficit decimal)...",
                        human_page,
                    )
                    markdown_parts.append(clip_md)
                else:
                    pending_coord_table_pages.append(p_idx)
        else:
            flush_coord_table_stream()
            flush_table_batch()
            raw_page_text = (
                _extract_double_column_page_text(page)
                if layout == "double_column"
                else page.get_text("text")
            )
            markdown_parts.append(_format_plain_page_to_markdown(raw_page_text))

    flush_coord_table_stream()
    flush_table_batch()
    flush_scanned_batch()
    doc.close()

    stitched_parts = _stitch_headless_continuation_tables(markdown_parts)
    full_md = "\n\n".join(part for part in stitched_parts if part.strip())
    full_md = _apply_text_markers(
        full_md,
        start_marker=getattr(boundary, "start_marker", None),
        end_marker=getattr(boundary, "end_marker", None),
    )
    full_md = _normalize_spanish_thousands(_normalize_unicode_spaces(full_md))
    full_md = re.sub(r"\n{3,}", "\n\n", full_md).strip() + "\n"
    return full_md

def extract_errata_patches(
    errata_pdf_path: Path,
    client: Optional[genai.Client] = None,
) -> ErrataPatchList:
    """Extrae de un PDF de corrección de erratas la lista estructurada de sustituciones en castellano."""
    genai_client = client or get_genai_client()
    doc = pymupdf.open(errata_pdf_path)
    full_text = "\n\n".join(page.get_text("text") for page in doc)
    doc.close()

    prompt = (
        f"Analiza el siguiente documento oficial de Corrección de Erratas ('{errata_pdf_path.name}').\n"
        "Extrae todas las sustituciones indicadas ('donde dice' -> 'debe decir').\n"
        "IMPORTANTE: Si el documento de erratas menciona que el error ocurrió en una versión cooficial "
        "(o cita la frase en castellano/catalán), proporciona las cadenas exactas en CASTELLANO "
        "(tanto la versión con mayúscula inicial como en minúsculas si aplica, ej. 'Faltas muy leves' -> "
        "'Faltas muy graves' y 'faltas muy leves' -> 'faltas muy graves') para asegurar que se corrijan "
        "en el Markdown en castellano del convenio.\n\n"
        f"TEXTO DEL DOCUMENTO DE ERRATAS:\n{full_text}"
    )

    response = _generate_with_fallback(
        client=genai_client,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=ErrataPatchList,
        ),
    )
    return ErrataPatchList.model_validate_json(response.text)

def apply_errata_patches_to_markdown(
    markdown_text: str,
    patch_list: ErrataPatchList,
) -> str:
    """Aplica dinámicamente todos los parches extraídos sobre el Markdown del convenio correspondiente."""
    updated = markdown_text
    for patch in patch_list.parches:
        if patch.donde_dice and patch.debe_decir:
            count = updated.count(patch.donde_dice)
            if count > 0:
                updated = updated.replace(patch.donde_dice, patch.debe_decir)
                logger.info(
                    "  -> Parche aplicado en [%s]: '%s' -> '%s' (%d ocurrencias)",
                    patch.contexto_articulo,
                    patch.donde_dice,
                    patch.debe_decir,
                    count,
                )
            elif patch.debe_decir in updated:
                logger.info(
                    "  -> Verificado en [%s]: el texto corregido ('%s') ya consta en la edición en castellano.",
                    patch.contexto_articulo,
                    patch.debe_decir,
                )
            else:
                logger.warning(
                    "  -> No se encontró coincidencia literal para [%s]: '%s'",
                    patch.contexto_articulo,
                    patch.donde_dice,
                )
    return updated

def inspect_all_boundaries(raw_dir: Path = RAW_DATA_DIR) -> dict[str, DocumentBoundary]:
    """Ejecuta únicamente la Etapa 1 (detección de límites y metadatos) sobre todos los PDFs de raw_dir."""
    client = get_genai_client()
    results: dict[str, DocumentBoundary] = {}
    for pdf_path in sorted(raw_dir.glob("*.pdf")):
        logger.info("Analizando límites de: %s", pdf_path.name)
        boundary = detect_document_boundaries(pdf_path, client=client)
        results[pdf_path.name] = boundary
        logger.info(
            "  => %s | tipo=%s | territorio=%s | págs=%d..%d | %s",
            pdf_path.name,
            boundary.doc_type,
            boundary.territorio,
            boundary.start_page,
            boundary.end_page,
            boundary.justificacion,
        )
    return results

def _default_doc_role(doc_type: str) -> str:
    """Asigna un rol documental por defecto coherente con `doc_type`."""
    return {
        "estatuto_trabajadores": "estatuto",
        "aleh_estatal": "aleh",
        "correccion_erratas": "erratas",
    }.get(doc_type, "completo")

def _serialize_manifest_entry(entry: DocumentManifestEntry) -> dict:
    """Serializa una entrada del manifiesto conservando campos clave y directivas no vacías."""
    raw = entry.model_dump()
    core_keys = {"doc_type", "doc_role", "territorio", "start_page", "end_page", "justificacion"}
    return {
        key: value
        for key, value in raw.items()
        if key in core_keys
        or (key == "layout" and value != "single_column")
        or (key == "subsector" and value != "general")
        or bool(value)
    }

def _matches_only_filter(pdf_path: Path, only_files: list[str]) -> bool:
    """Determina si `pdf_path` coincide con algún token de `--only` (nombre, stem o subcadena)."""
    name_lower = pdf_path.name.lower()
    stem_lower = pdf_path.stem.lower()
    for raw_token in only_files:
        token = Path(raw_token).name.lower().strip()
        if not token:
            continue
        if token in {name_lower, stem_lower} or token in stem_lower:
            return True
    return False

def run_ingestion_pipeline(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
    skip_existing: bool = True,
    only_files: Optional[list[str]] = None,
    validate: bool = False,
    redetect_boundaries: bool = False,
) -> list[Path]:
    """Ejecuta el pipeline de ingesta híbrida (Etapas 1, 2 y 3) con soporte selectivo `--only` y Gate de Calidad."""
    output_dir.mkdir(parents=True, exist_ok=True)
    client: Optional[genai.Client] = None

    def _get_client() -> genai.Client:
        nonlocal client
        if client is None:
            client = get_genai_client()
        return client

    cache_path = output_dir / "boundaries_cache.json"
    cached_boundaries: dict[str, dict] = {}
    if cache_path.exists():
        try:
            cached_boundaries = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cached_boundaries = {}

    all_pdfs = sorted(raw_dir.glob("*.pdf"))
    target_pdfs = (
        [p for p in all_pdfs if _matches_only_filter(p, only_files)]
        if only_files
        else all_pdfs
    )
    if only_files and not target_pdfs:
        logger.warning("Ningún PDF en %s coincidió con --only=%s", raw_dir, only_files)
        return []

    boundaries: dict[Path, DocumentManifestEntry] = {}
    errata_files: list[tuple[Path, DocumentManifestEntry]] = []
    saved_by_territory: dict[str, Path] = {}
    saved_files: list[Path] = []
    freshly_extracted_paths: set[Path] = set()

    # Etapa 1: Manifiesto declarativo / detección automática de límites (respetando entradas curadas en caché)
    for pdf_path in target_pdfs:
        if pdf_path.name in cached_boundaries and not redetect_boundaries:
            manifest_entry = DocumentManifestEntry.model_validate(
                cached_boundaries[pdf_path.name]
            )
            logger.info(
                "[Etapa 1 - Manifiesto] %s -> rol=%s, layout=%s, territorio=%s, páginas=%d-%d",
                pdf_path.name,
                manifest_entry.doc_role,
                manifest_entry.layout,
                manifest_entry.territorio,
                manifest_entry.start_page,
                manifest_entry.end_page,
            )
        else:
            detected = detect_document_boundaries(pdf_path, client=_get_client())
            manifest_entry = DocumentManifestEntry(
                **detected.model_dump(),
                doc_role=_default_doc_role(detected.doc_type),
            )
            cached_boundaries[pdf_path.name] = _serialize_manifest_entry(manifest_entry)
            cache_path.write_text(
                json.dumps(cached_boundaries, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info(
                "[Etapa 1] %s -> rol=%s, territorio=%s, páginas=%d-%d",
                pdf_path.name,
                manifest_entry.doc_role,
                manifest_entry.territorio,
                manifest_entry.start_page,
                manifest_entry.end_page,
            )
        boundaries[pdf_path] = manifest_entry
        if manifest_entry.doc_type == "correccion_erratas":
            errata_files.append((pdf_path, manifest_entry))

    # Etapa 2: Extracción híbrida por familia de formato
    for pdf_path, manifest_entry in boundaries.items():
        if manifest_entry.doc_type == "correccion_erratas":
            continue

        output_path = output_dir / f"{pdf_path.stem}.md"
        if skip_existing and output_path.exists() and output_path.stat().st_size > 100:
            logger.info(
                "[Etapa 2] Ya existe %s (%d bytes), omitiendo re-extracción.",
                output_path.name,
                output_path.stat().st_size,
            )
        else:
            logger.info(
                "[Etapa 2] Extrayendo Markdown (%s) de %s (págs. %d-%d)...",
                manifest_entry.layout,
                pdf_path.name,
                manifest_entry.start_page,
                manifest_entry.end_page,
            )
            md_text = extract_hybrid_markdown(
                pdf_path,
                manifest_entry,
                client=client,
            )
            output_path.write_text(md_text, encoding="utf-8")
            freshly_extracted_paths.add(output_path)
            logger.info(
                "[Etapa 2] Guardado %s (%d caracteres).",
                output_path.name,
                len(md_text),
            )

        if manifest_entry.territorio not in saved_by_territory or manifest_entry.doc_role in {
            "completo",
            "base",
        }:
            saved_by_territory[manifest_entry.territorio] = output_path
        saved_files.append(output_path)

    # Etapa 3: Auto-Errata Patcher (siempre que el convenio matriz esté en esta ejecución)
    for errata_path, errata_boundary in errata_files:
        prelim_target = saved_by_territory.get(errata_boundary.territorio)
        if not prelim_target:
            for terr, path_candidate in saved_by_territory.items():
                if terr in errata_boundary.territorio or errata_boundary.territorio in terr:
                    prelim_target = path_candidate
                    break
        if skip_existing and (
            not freshly_extracted_paths
            or (prelim_target and prelim_target not in freshly_extracted_paths)
        ):
            logger.info(
                "[Etapa 3] Sin convenio matriz recién extraído para '%s'; omitiendo re-evaluación de erratas (%s).",
                errata_boundary.territorio,
                errata_path.name,
            )
            continue
        patch_list = extract_errata_patches(errata_path, client=_get_client())
        target_territory = patch_list.territorio or errata_boundary.territorio
        target_md_path = saved_by_territory.get(target_territory)

        if not target_md_path:
            for terr, path_candidate in saved_by_territory.items():
                if terr in target_territory or target_territory in terr:
                    target_md_path = path_candidate
                    break

        if target_md_path and target_md_path.exists():
            logger.info(
                "[Etapa 3] Aplicando %d parches de erratas de %s sobre %s...",
                len(patch_list.parches),
                errata_path.name,
                target_md_path.name,
            )
            original_md = target_md_path.read_text(encoding="utf-8")
            patched_md = apply_errata_patches_to_markdown(original_md, patch_list)
            target_md_path.write_text(patched_md, encoding="utf-8")
        else:
            logger.warning(
                "[Etapa 3] No se encontró convenio matriz para aplicar erratas de %s (territorio=%s)",
                errata_path.name,
                target_territory,
            )

    if validate and saved_files:
        from src.ingestion.validator import format_validation_summary, validate_document

        reports = [
            validate_document(md_path, raw_dir=raw_dir)
            for md_path in saved_files
            if md_path.exists()
        ]
        for rep in reports:
            logger.info("\n%s", format_validation_summary(rep))
        if any(not rep.passed for rep in reports):
            failed_names = [rep.md_file for rep in reports if not rep.passed]
            raise RuntimeError(
                f"Gate de Calidad rechazó los documentos con ERROR: {', '.join(failed_names)}"
            )

    return saved_files

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Motor de ingesta híbrida de convenios PDF -> Markdown Silver."
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Procesa únicamente los PDFs indicados (nombre, stem o subcadena; p. ej. --only sevilla).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fuerza re-extracción en Etapa 2 aunque el .md ya exista (mantiene boundaries_cache.json).",
    )
    parser.add_argument(
        "--redetect-boundaries",
        action="store_true",
        help="Re-ejecuta Etapa 1 con Gemini aunque el PDF ya exista en boundaries_cache.json.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Ejecuta el Gate de Calidad en CPU al terminar y finaliza con código != 0 si hay ERROR.",
    )
    args = parser.parse_args()
    run_ingestion_pipeline(
        skip_existing=not args.force,
        only_files=args.only,
        validate=args.validate,
        redetect_boundaries=args.redetect_boundaries,
    )

if __name__ == "__main__":
    _cli()
