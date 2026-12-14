"""Fachada de extractores CPU de tablas vectoriales, coordenadas y normalización Markdown."""

from __future__ import annotations

from src.ingestion.pdf_table_grid import (
    _collect_vector_table_raw_rows,
    _extract_clean_vector_table_page_cpu,
    _extract_continuation_matrix_from_next_page,
    _extract_vector_table_md_by_clip,
    _extract_vector_tables_page_cpu,
    _has_clean_vector_table_grid,
    _is_viable_vector_table,
    _page_has_complex_table,
)
from src.ingestion.pdf_table_normalizer import (
    _collapse_table_headers_and_body,
    _escape_md_cell,
    _format_markdown_table,
    _is_headless_table_start,
    _markdown_table_is_healthy,
    _stitch_headless_continuation_tables,
    _synthesize_headless_headers,
)
from src.ingestion.pdf_table_stream import (
    _extract_bilingual_right_es_page_cpu,
    _extract_coordinate_table_stream_cpu,
    _format_dotted_leader_block_to_md,
    _parse_coordinate_scale_headers,
)

__all__ = [
    "_collapse_table_headers_and_body",
    "_collect_vector_table_raw_rows",
    "_escape_md_cell",
    "_extract_bilingual_right_es_page_cpu",
    "_extract_clean_vector_table_page_cpu",
    "_extract_continuation_matrix_from_next_page",
    "_extract_coordinate_table_stream_cpu",
    "_extract_vector_table_md_by_clip",
    "_extract_vector_tables_page_cpu",
    "_format_dotted_leader_block_to_md",
    "_format_markdown_table",
    "_has_clean_vector_table_grid",
    "_is_headless_table_start",
    "_is_viable_vector_table",
    "_markdown_table_is_healthy",
    "_page_has_complex_table",
    "_parse_coordinate_scale_headers",
    "_stitch_headless_continuation_tables",
    "_synthesize_headless_headers",
]
