"""Suite de tests de regresión y canarios en CPU para el pipeline de ingesta y el Gate de Calidad.

Coste de tokens LLM = 0. Todos los tests operan determinísticamente sobre:
- heurísticas unitarias y adaptadores PDF en memoria (`TestPdfIngestorHeuristics`)
- páginas canario de los PDFs reales si están presentes en `data/raw/` (`TestRealPdfCanaries`)
- invariantes del manifiesto y del corpus Silver ya indexado (`TestManifestAndSilverCorpusInvariants`)
- trampas sintéticas de regresión para el validador (`TestValidatorDefectTraps`)
"""

from __future__ import annotations

from datetime import date
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf

from src.config import BOUNDARIES_CACHE_PATH, PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.evaluation.evaluator import (
    EvaluationCaseResult,
    _compute_skippable_case_ids,
    evaluate_golden_dataset,
)
from src.evaluation.golden_dataset import GoldenTestCase
from src.graph.nodes import (
    AiHorecaGraphNodes,
    _canonicalize_llm_province,
    _format_supported_territories_display,
    _pretty_territory_label,
)
from src.graph.state import LegalCitation, LegalSynthesisSchema, QueryAnalysisSchema
from src.ingestion.pdf_ingestor import (
    _apply_text_markers,
    _clean_gemini_markdown_output,
    _count_missing_spanish_decimals,
    _extract_double_column_page_text,
    _extract_vector_tables_page_cpu,
    _format_plain_page_to_markdown,
    _has_clean_vector_table_grid,
    _is_coofficial_non_spanish_text,
    _is_scanned_page,
    _normalize_spanish_thousands,
    _normalize_unicode_spaces,
    _page_has_complex_table,
)
from src.ingestion.schemas import DocumentManifestEntry
from src.ingestion.validator import (
    _check_monetary_row_label_parity,
    _extract_table_header_years,
    validate_corpus,
    validate_document,
)
from src.retrieval.chunker import (
    _canonicalize_territory,
    chunk_all_processed_documents,
    chunk_markdown_document,
)
from src.retrieval.schemas import LegalChunk, RetrievedDocument
from src.retrieval.vector_store import AiHorecaVectorStore


def _build_two_column_pdf_in_memory() -> pymupdf.Document:
    """Construye un PDF vectorial sintético de 1 página con cabecera ancha + 2 columnas."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # Cabecera de ancho completo
    page.insert_textbox(
        pymupdf.Rect(40, 40, 555, 80),
        "RESOLUCION BOP PROVINCIAL CONVENIO HOSTELERIA",
        fontsize=12,
    )
    # Columna izquierda
    page.insert_textbox(
        pymupdf.Rect(40, 110, 270, 260),
        "COLUMNA IZQUIERDA BLOQUE UNO\nArtículo 1. Ámbito territorial.",
        fontsize=10,
    )
    page.insert_textbox(
        pymupdf.Rect(40, 280, 270, 420),
        "COLUMNA IZQUIERDA BLOQUE DOS\nTexto continuo de la primera columna.",
        fontsize=10,
    )
    # Columna derecha (misma coordenada Y que la izquierda)
    page.insert_textbox(
        pymupdf.Rect(320, 110, 555, 260),
        "COLUMNA DERECHA BLOQUE UNO\nArtículo 2. Jornada laboral anual.",
        fontsize=10,
    )
    page.insert_textbox(
        pymupdf.Rect(320, 280, 555, 420),
        "COLUMNA DERECHA BLOQUE DOS\nTexto final de la segunda columna.",
        fontsize=10,
    )
    return doc


def _build_scanned_image_pdf_in_memory() -> pymupdf.Document:
    """Construye un PDF sintético de 1 página que contiene únicamente una imagen raster."""
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), 0)
    pix.clear_with(240)
    page.insert_image(pymupdf.Rect(20, 20, 380, 380), pixmap=pix)
    return doc


class TestPdfIngestorHeuristics(unittest.TestCase):
    """Pruebas unitarias sobre adaptadores CPU, normalización numérica y detección de formato."""

    def test_normalize_spanish_thousands_fixes_spaced_dots_and_preserves_valid(self) -> None:
        raw = "Camarero: 1. 623,07 €; Jefe: 2 .105,50 €; Ayudante: 12. 345,67 €; Año 2025; Normal 1.623,07 €"
        normalized = _normalize_spanish_thousands(raw)
        self.assertIn("1.623,07", normalized)
        self.assertIn("2.105,50", normalized)
        self.assertIn("12.345,67", normalized)
        self.assertNotIn("1. 623,07", normalized)
        self.assertNotIn("2 .105,50", normalized)
        self.assertIn("Año 2025", normalized)

    def test_clean_gemini_markdown_output_strips_fences_and_normalizes(self) -> None:
        raw = "```markdown\n| Categoría | 2025 |\n|---|---|\n| Cocinero | 1. 850,00 |\n```"
        cleaned = _clean_gemini_markdown_output(raw)
        self.assertFalse(cleaned.startswith("```"))
        self.assertFalse(cleaned.endswith("```"))
        self.assertIn("1.850,00", cleaned)

        raw_period = "## TABLA DE RETRIBUCIONES\nDel 1 de enero a 31 de diciembre de 2026\n\n### Horas extra"
        merged = _clean_gemini_markdown_output(raw_period)
        self.assertIn(
            "## TABLA DE RETRIBUCIONES — Del 1 de enero a 31 de diciembre de 2026",
            merged,
        )

    def test_format_plain_page_promotes_real_articles_and_rejects_inline_citations(self) -> None:
        sample_page = "\n".join(
            [
                "42",
                "Boletín Oficial de la Provincia de Málaga Núm. 70 — 14/04/2026",
                "CVE: BOP-SE-2025-102031",
                "Nº 102 - viernes 30 de mayo de 2025",
                "Butlletí Oficial de la Província d´Alacant",
                "edita excma. diputació provincial d´alacant",
                "Nº 200 de 18/10/2023",
                "8879 / 2023",
                "Real Decreto 713/2010 de 28 de mayo sobre registro.",
                "CAPÍTULO II",
                "Artículo 15. Salario base.",
                "Artículo 31º. Vacaciones.",
                "Artículo11º: Manutención.",
                "Artículo 15 del vigente Estatuto de los Trabajadores regula este punto.",
                "artículo 34.8 ET permite solicitar adaptación.",
                "Capítulo décimo sobre disposiciones varias.",
                "Anexo I. Clasificación profesional",
                "categorías establecidas en el",
                "Anexo 1 del vigente Convenio, en concordancia con las funciones ALEH.",
            ]
        )
        md = _format_plain_page_to_markdown(sample_page)
        self.assertIn("## CAPÍTULO II", md)
        self.assertIn("### Artículo 15. Salario base.", md)
        self.assertIn("### Artículo 31º. Vacaciones.", md)
        self.assertIn("### Artículo11º: Manutención.", md)
        self.assertIn("## Anexo I. Clasificación profesional", md)
        self.assertNotIn("## Anexo 1 del vigente Convenio", md)
        self.assertNotIn("### Artículo 15 del vigente Estatuto", md)
        self.assertNotIn("### artículo 34.8 ET", md)
        self.assertNotIn("## Capítulo décimo", md)
        self.assertNotIn("Boletín Oficial de la Provincia", md)
        self.assertNotIn("CVE: BOP-SE-2025-102031", md)
        self.assertNotIn("Nº 102 - viernes 30 de mayo de 2025", md)
        self.assertNotIn("Butlletí Oficial de la Província d´Alacant", md)
        self.assertNotIn("edita excma. diputació provincial", md)
        self.assertNotIn("Nº 200 de 18/10/2023", md)
        self.assertNotIn("8879 / 2023", md)
        self.assertIn("Real Decreto 713/2010 de 28 de mayo sobre registro.", md)
        self.assertNotRegex(md, r"(?m)^42$")

    def test_double_column_extractor_preserves_left_then_right_reading_order(self) -> None:
        doc = _build_two_column_pdf_in_memory()
        try:
            extracted = _extract_double_column_page_text(doc[0])
        finally:
            doc.close()

        pos_banner = extracted.find("RESOLUCION BOP PROVINCIAL")
        pos_l1 = extracted.find("COLUMNA IZQUIERDA BLOQUE UNO")
        pos_l2 = extracted.find("COLUMNA IZQUIERDA BLOQUE DOS")
        pos_r1 = extracted.find("COLUMNA DERECHA BLOQUE UNO")
        pos_r2 = extracted.find("COLUMNA DERECHA BLOQUE DOS")

        self.assertNotIn(-1, [pos_banner, pos_l1, pos_l2, pos_r1, pos_r2])
        self.assertLess(pos_banner, pos_l1)
        self.assertLess(pos_l1, pos_l2)
        self.assertLess(pos_l2, pos_r1)
        self.assertLess(pos_r1, pos_r2)

    def test_scanned_page_detector_distinguishes_text_from_raster_only(self) -> None:
        text_doc = _build_two_column_pdf_in_memory()
        scanned_doc = _build_scanned_image_pdf_in_memory()
        try:
            self.assertFalse(_is_scanned_page(text_doc[0]))
            self.assertTrue(_is_scanned_page(scanned_doc[0]))
        finally:
            text_doc.close()
            scanned_doc.close()

    def test_apply_text_markers_trims_prefix_and_trailing_local_notices(self) -> None:
        raw = (
            "Resolución administrativa previa\n"
            "EL DIRECTOR GENERAL DE TRABAJO.\n"
            "ACUERDO PARA LA MEJORA DE LAS CONDICIONES DE TRABAJO\n"
            "PRIMERO. Incremento del 4,00% en 2026.\n"
            "III. ADMINISTRACIÓN LOCAL\n"
            "EXCMO. CABILDO INSULAR DE FUERTEVENTURA\n"
            "12.345,67 €\n"
        )
        trimmed = _apply_text_markers(
            raw,
            start_marker="ACUERDO PARA LA MEJORA DE LAS CONDICIONES DE TRABAJO",
            end_marker="III. ADMINISTRACIÓN LOCAL",
        )
        self.assertTrue(trimmed.startswith("ACUERDO PARA LA MEJORA"))
        self.assertIn("4,00%", trimmed)
        self.assertNotIn("Resolución administrativa previa", trimmed)
        self.assertNotIn("CABILDO", trimmed)
        self.assertNotIn("12.345,67", trimmed)

    def test_format_plain_page_rejoins_split_article_headers(self) -> None:
        raw = (
            "Texto previo del artículo 10.\n"
            "ARTÍCULO\n"
            "11.\n"
            "GRATIFICACIONES\n"
            "EXTRAORDINARIAS.\n"
            "Las empresas abonarán dos pagas extras.\n"
            "ARTÍCULO\n"
            "6.\n"
            "COMPENSACIÓN\n"
        )
        md = _format_plain_page_to_markdown(raw)
        self.assertIn("### ARTÍCULO 11. GRATIFICACIONES", md)
        self.assertIn("### ARTÍCULO 6. COMPENSACIÓN", md)

    def test_las_palmas_island_aliases_canonicalize_uniformly(self) -> None:
        for alias in ("Las Palmas", "Las Palmas de Gran Canaria", "Gran Canaria", "Lanzarote", "Fuerteventura"):
            self.assertEqual(_canonicalize_territory(alias), "las_palmas", msg=alias)
            self.assertEqual(_canonicalize_llm_province(alias), "las_palmas", msg=alias)

    def test_santa_cruz_tenerife_island_aliases_canonicalize_uniformly(self) -> None:
        for alias in ("Santa Cruz de Tenerife", "Tenerife", "La Palma", "La Gomera", "El Hierro"):
            self.assertEqual(_canonicalize_territory(alias), "santa_cruz_tenerife", msg=alias)
            self.assertEqual(_canonicalize_llm_province(alias), "santa_cruz_tenerife", msg=alias)

    def test_count_missing_spanish_decimals_detects_dropped_amounts(self) -> None:
        pdf_txt = "Jefe cocina 1.711,30 € 1.689,95 € 1.689,95 € 1.643,30 €"
        md_ok = "| Jefe cocina | 1.711,30 € | 1.689,95 € | 1.689,95 € | 1.643,30 € |"
        missing_ok, total_ok, _ = _count_missing_spanish_decimals(pdf_txt, md_ok)
        self.assertEqual((missing_ok, total_ok), (0, 4))

        md_bad = "| Jefe cocina | 1.711,30 € | 1.689,95 € | 1.643,30 € |"
        missing_bad, total_bad, sample_bad = _count_missing_spanish_decimals(pdf_txt, md_bad)
        self.assertEqual((missing_bad, total_bad), (1, 4))
        self.assertEqual(sample_bad, ["1.689,95"])


class TestRealPdfCanaries(unittest.TestCase):
    """Páginas canario reales en `data/raw/` para vigilar regresiones de clasificación vectorial/Gemini."""

    @unittest.skipUnless(
        (RAW_DATA_DIR / "convenio_malaga_tablas_2025_2026.pdf").exists(),
        "PDF real convenio_malaga_tablas_2025_2026.pdf no presente en data/raw/",
    )
    def test_malaga_tablas_canary_pages_route_to_gemini_vision(self) -> None:
        doc = pymupdf.open(RAW_DATA_DIR / "convenio_malaga_tablas_2025_2026.pdf")
        try:
            # Pág. 1 es texto introductorio sin tabla compleja; págs. 16-17 son tablas sin rejilla cerrada
            self.assertFalse(_page_has_complex_table(doc[0]))
            for page_1idx in (2, 16, 17):
                page = doc[page_1idx - 1]
                self.assertTrue(_page_has_complex_table(page))
                self.assertFalse(_has_clean_vector_table_grid(page))
        finally:
            doc.close()

    @unittest.skipUnless(
        (RAW_DATA_DIR / "convenio_catalunya_bcn.pdf").exists(),
        "PDF real convenio_catalunya_bcn.pdf no presente en data/raw/",
    )
    def test_catalunya_clean_vector_table_grid_routes_to_cpu(self) -> None:
        doc = pymupdf.open(RAW_DATA_DIR / "convenio_catalunya_bcn.pdf")
        try:
            page_70 = doc[69]
            self.assertTrue(_page_has_complex_table(page_70))
            self.assertTrue(_has_clean_vector_table_grid(page_70))
        finally:
            doc.close()

    @unittest.skipUnless(
        (RAW_DATA_DIR / "convenio_madrid.pdf").exists()
        and (RAW_DATA_DIR / "convenio_leon_texto.pdf").exists(),
        "PDFs reales de Madrid/León no presentes en data/raw/",
    )
    def test_madrid_and_leon_table_pages_detected_as_complex(self) -> None:
        madrid_doc = pymupdf.open(RAW_DATA_DIR / "convenio_madrid.pdf")
        leon_doc = pymupdf.open(RAW_DATA_DIR / "convenio_leon_texto.pdf")
        try:
            self.assertTrue(_page_has_complex_table(madrid_doc[49]))
            self.assertTrue(_page_has_complex_table(leon_doc[71]))
        finally:
            madrid_doc.close()
            leon_doc.close()


class TestManifestAndSilverCorpusInvariants(unittest.TestCase):
    """Invariantes sobre `boundaries_cache.json`, los 942 chunks Silver y el Gate de Calidad."""

    def test_boundaries_cache_conforms_to_manifest_schema(self) -> None:
        raw = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(raw), 10)
        for pdf_name, payload in raw.items():
            entry = DocumentManifestEntry.model_validate(payload)
            self.assertLessEqual(entry.start_page, entry.end_page, msg=pdf_name)
        malaga_tablas = DocumentManifestEntry.model_validate(
            raw["convenio_malaga_tablas_2025_2026.pdf"]
        )
        self.assertEqual(malaga_tablas.doc_role, "tablas")
        self.assertEqual(malaga_tablas.expected_years, [2025, 2026])

    def test_silver_corpus_chunks_are_unique_and_non_empty(self) -> None:
        chunks = chunk_all_processed_documents(PROCESSED_DATA_DIR)
        self.assertGreaterEqual(len(chunks), 942)
        chunk_ids = [c.chunk_id for c in chunks]
        self.assertEqual(len(set(chunk_ids)), len(chunks))
        for chunk in chunks:
            self.assertTrue(chunk.territorio.strip(), msg=chunk.chunk_id)
            self.assertTrue(chunk.norma_titulo.strip(), msg=chunk.chunk_id)
            self.assertTrue(chunk.articulo.strip(), msg=chunk.chunk_id)
            self.assertTrue(chunk.text.strip(), msg=chunk.chunk_id)

    def test_malaga_monetary_and_classification_tables_invariants(self) -> None:
        base_chunks = chunk_markdown_document(PROCESSED_DATA_DIR / "convenio_malaga.md")
        tablas_chunks = chunk_markdown_document(
            PROCESSED_DATA_DIR / "convenio_malaga_tablas_2025_2026.md"
        )
        self.assertEqual(len(base_chunks), 116)
        self.assertEqual(len(tablas_chunks), 38)

        base_level_count = 0
        for chunk in base_chunks:
            doc_view = RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=1.0,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                norma_titulo=chunk.norma_titulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
                articulo=chunk.articulo,
                tipo_contenido=chunk.tipo_contenido,
                source_file=chunk.source_file,
                text=chunk.text,
            )
            if AiHorecaVectorStore._is_classification_level_table(doc_view):
                base_level_count += 1
        self.assertEqual(base_level_count, 2)

        monetary_years: set[int] = set()
        monetary_count = 0
        for chunk in tablas_chunks:
            doc_view = RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=1.0,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                norma_titulo=chunk.norma_titulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
                articulo=chunk.articulo,
                tipo_contenido=chunk.tipo_contenido,
                source_file=chunk.source_file,
                text=chunk.text,
            )
            if AiHorecaVectorStore._is_monetary_table(doc_view):
                monetary_count += 1
                yr = AiHorecaVectorStore._extract_chunk_year(doc_view)
                self.assertIn(yr, {2025, 2026}, msg=chunk.chunk_id)
                monetary_years.add(yr)
        self.assertEqual(monetary_count, 37)
        self.assertEqual(monetary_years, {2025, 2026})

    def test_validator_corpus_passes_and_malaga_tablas_passes_strict(self) -> None:
        corpus_report = validate_corpus(strict=False)
        self.assertTrue(corpus_report.passed, msg=corpus_report.model_dump_json(indent=2))
        self.assertEqual(corpus_report.total_errors, 0)

        malaga_report = validate_document(
            PROCESSED_DATA_DIR / "convenio_malaga_tablas_2025_2026.md",
            strict=True,
        )
        self.assertTrue(malaga_report.passed)
        self.assertEqual(malaga_report.error_count, 0)
        self.assertEqual(malaga_report.warning_count, 0)

    def test_sevilla_classification_strict_and_multiyear_tables(self) -> None:
        sevilla_path = PROCESSED_DATA_DIR / "convenio_sevilla.md"
        sevilla_report = validate_document(sevilla_path, strict=True)
        self.assertTrue(sevilla_report.passed, msg=sevilla_report.model_dump_json(indent=2))
        self.assertEqual(sevilla_report.error_count, 0)
        self.assertEqual(sevilla_report.warning_count, 0)

        chunks = chunk_markdown_document(sevilla_path)
        level_count = 0
        years_found: set[int] = set()
        for chunk in chunks:
            doc_view = RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=1.0,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                norma_titulo=chunk.norma_titulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
                articulo=chunk.articulo,
                tipo_contenido=chunk.tipo_contenido,
                source_file=chunk.source_file,
                text=chunk.text,
            )
            if AiHorecaVectorStore._is_classification_level_table(doc_view):
                level_count += 1
            if chunk.tipo_contenido == "tabla_salarial":
                years_found.update(_extract_table_header_years(chunk.text))
        self.assertEqual(level_count, 1)
        self.assertEqual(years_found, {2025, 2026, 2027, 2028})

    def test_alicante_classification_strict_and_2026_tables(self) -> None:
        base_path = PROCESSED_DATA_DIR / "convenio_alicante.md"
        tablas_path = PROCESSED_DATA_DIR / "convenio_alicante_tablas_2026.md"

        tablas_report = validate_document(tablas_path, strict=True)
        self.assertTrue(tablas_report.passed, msg=tablas_report.model_dump_json(indent=2))
        self.assertEqual(tablas_report.error_count, 0)
        self.assertEqual(tablas_report.warning_count, 0)

        base_chunks = chunk_markdown_document(base_path)
        level_count = 0
        for chunk in base_chunks:
            doc_view = RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=1.0,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                norma_titulo=chunk.norma_titulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
                articulo=chunk.articulo,
                tipo_contenido=chunk.tipo_contenido,
                source_file=chunk.source_file,
                text=chunk.text,
            )
            if AiHorecaVectorStore._is_classification_level_table(doc_view):
                level_count += 1
        self.assertGreaterEqual(level_count, 2)

        tablas_chunks = chunk_markdown_document(tablas_path)
        years_found: set[int] = set()
        for chunk in tablas_chunks:
            doc_view = RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=1.0,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                norma_titulo=chunk.norma_titulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
                articulo=chunk.articulo,
                tipo_contenido=chunk.tipo_contenido,
                source_file=chunk.source_file,
                text=chunk.text,
            )
            if AiHorecaVectorStore._is_monetary_table(doc_view):
                yr = AiHorecaVectorStore._extract_chunk_year(doc_view)
                self.assertEqual(yr, 2026, msg=chunk.chunk_id)
                years_found.add(yr)
        self.assertEqual(years_found, {2026})

    def test_las_palmas_classification_strict_and_2025_tables(self) -> None:
        base_path = PROCESSED_DATA_DIR / "convenio_las_palmas.md"
        tablas_path = PROCESSED_DATA_DIR / "convenio_las_palmas_acuerdo_tablas_2025_2026.md"
        self.assertTrue(base_path.exists())
        self.assertTrue(tablas_path.exists())

        base_report = validate_document(base_path, strict=True)
        tablas_report = validate_document(tablas_path, strict=True)
        self.assertTrue(base_report.passed, msg=base_report.model_dump_json(indent=2))
        self.assertEqual(base_report.error_count, 0)
        self.assertTrue(tablas_report.passed, msg=tablas_report.model_dump_json(indent=2))
        self.assertEqual(tablas_report.error_count, 0)

        base_chunks = chunk_markdown_document(base_path)
        level_count = 0
        for chunk in base_chunks:
            doc_view = RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=1.0,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                norma_titulo=chunk.norma_titulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
                articulo=chunk.articulo,
                tipo_contenido=chunk.tipo_contenido,
                source_file=chunk.source_file,
                text=chunk.text,
            )
            if AiHorecaVectorStore._is_classification_level_table(doc_view):
                level_count += 1
        self.assertGreaterEqual(level_count, 2)

        tablas_chunks = chunk_markdown_document(tablas_path)
        years_found: set[int] = set()
        for chunk in tablas_chunks:
            if chunk.tipo_contenido != "tabla_salarial":
                continue
            doc_view = RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=1.0,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                norma_titulo=chunk.norma_titulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
                articulo=chunk.articulo,
                tipo_contenido=chunk.tipo_contenido,
                source_file=chunk.source_file,
                text=chunk.text,
            )
            if AiHorecaVectorStore._is_monetary_table(doc_view):
                yr = AiHorecaVectorStore._extract_chunk_year(doc_view)
                self.assertEqual(yr, 2025, msg=chunk.chunk_id)
                years_found.add(yr)
        self.assertEqual(years_found, {2025})

    def test_santa_cruz_tenerife_strict_tables_and_anexo2_classification(self) -> None:
        base_path = PROCESSED_DATA_DIR / "convenio_santa_cruz_tenerife.md"
        tablas_path = PROCESSED_DATA_DIR / "convenio_santa_cruz_tenerife_tablas_2025_2028.md"
        rev3d_path = PROCESSED_DATA_DIR / "convenio_santa_cruz_tenerife_revision_3d_2025_2027.md"
        for p in (base_path, tablas_path, rev3d_path):
            self.assertTrue(p.exists(), msg=str(p))
            rep = validate_document(p, strict=True)
            self.assertTrue(rep.passed, msg=rep.model_dump_json(indent=2))
            self.assertEqual(rep.error_count, 0, msg=p.name)
            self.assertEqual(rep.warning_count, 0, msg=p.name)

        tablas_txt = tablas_path.read_text(encoding="utf-8")
        rev3d_txt = rev3d_path.read_text(encoding="utf-8")
        self.assertIn("1.448,63", tablas_txt)
        self.assertIn("1.583,97", tablas_txt)
        self.assertNotIn("1.302,18", tablas_txt)
        self.assertIn("1.307,24", rev3d_txt)
        self.assertIn("1.320,04", rev3d_txt)

        tablas_chunks = chunk_markdown_document(tablas_path)
        anexo2_cls = [
            c
            for c in tablas_chunks
            if AiHorecaVectorStore._is_classification_level_table(
                RetrievedDocument(
                    chunk_id=c.chunk_id,
                    score=1.0,
                    capa_normativa=c.capa_normativa,
                    territorio=c.territorio,
                    norma_titulo=c.norma_titulo,
                    titulo_o_capitulo=c.titulo_o_capitulo,
                    articulo=c.articulo,
                    tipo_contenido=c.tipo_contenido,
                    source_file=c.source_file,
                    text=c.text,
                )
            )
        ]
        self.assertGreaterEqual(len(anexo2_cls), 1)
        self.assertTrue(any("ANEXO II" in c.titulo_o_capitulo for c in anexo2_cls))

        base_chunks = chunk_markdown_document(base_path)
        art34_chunks = [c for c in base_chunks if "Artículo 34" in c.articulo]
        self.assertTrue(art34_chunks)
        self.assertTrue(
            all(
                c.tipo_contenido == "articulo"
                and c.titulo_o_capitulo == "CAPÍTULO VI. ESTRUCTURA SALARIAL"
                for c in art34_chunks
            ),
            msg=[(c.tipo_contenido, c.titulo_o_capitulo, c.articulo) for c in art34_chunks],
        )

        rev3d_chunks = chunk_markdown_document(rev3d_path)
        rev3d_camarero_26_27 = [
            c for c in rev3d_chunks if "1.320,04" in c.text and "2026" in c.titulo_o_capitulo
        ]
        self.assertEqual(len(rev3d_camarero_26_27), 1)
        self.assertIn("CLASIFICACIÓN 3D. RESTAURACIÓN Y OCIO", rev3d_camarero_26_27[0].titulo_o_capitulo)


class TestValidatorDefectTraps(unittest.TestCase):
    """Trampas de defectos sintéticos para garantizar que el Gate de Calidad bloquea cada fallo conocido."""

    def _validate_synthetic(
        self,
        md_content: str,
        *,
        filename: str = "convenio_prueba.md",
        manifest_entry: dict | None = None,
        pdf_text: str | None = None,
        strict: bool = False,
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            proc_dir = tmp / "processed"
            raw_dir.mkdir()
            proc_dir.mkdir()

            md_path = proc_dir / filename
            md_path.write_text(md_content, encoding="utf-8")

            pdf_name = f"{md_path.stem}.pdf"
            if pdf_text is not None:
                pdf_doc = pymupdf.open()
                page = pdf_doc.new_page()
                page.insert_textbox(pymupdf.Rect(40, 40, 550, 780), pdf_text, fontsize=10)
                pdf_doc.save(raw_dir / pdf_name)
                pdf_doc.close()

            cache_path = proc_dir / "boundaries_cache.json"
            if manifest_entry is not None:
                cache_path.write_text(
                    json.dumps({pdf_name: manifest_entry}, ensure_ascii=False),
                    encoding="utf-8",
                )

            return validate_document(
                md_path,
                raw_dir=raw_dir,
                manifest_cache_path=cache_path,
                strict=strict,
            )

    def test_trap_residual_code_fence(self) -> None:
        rep = self._validate_synthetic("```markdown\n## Artículo 1\nContenido.\n```\n")
        self.assertFalse(rep.passed)
        self.assertIn("RESIDUAL_CODE_FENCE", {i.code for i in rep.issues})

    def test_trap_html_table_leak(self) -> None:
        rep = self._validate_synthetic("## Artículo 1\n<table><tr><td>100,00</td></tr></table>\n")
        self.assertFalse(rep.passed)
        self.assertIn("HTML_TABLE_LEAK", {i.code for i in rep.issues})

    def test_trap_thousands_space_artifact(self) -> None:
        md = "## Tablas 2025\n\n| Categoría | 2025 |\n|---|---|\n| Camarero | 1. 623,07 |\n"
        rep = self._validate_synthetic(md)
        self.assertFalse(rep.passed)
        self.assertIn("THOUSANDS_SPACE_ARTIFACT", {i.code for i in rep.issues})

    def test_trap_dropped_label_column(self) -> None:
        md = "## Tablas salariales 2025\n\n| 2025 | 2026 |\n|---|---|\n| 1.850,00 | 1.920,00 |\n| 1.400,00 | 1.450,00 |\n"
        rep = self._validate_synthetic(md)
        self.assertFalse(rep.passed)
        self.assertIn("DROPPED_LABEL_COLUMN", {i.code for i in rep.issues})

    def test_trap_merged_header_cell_with_br(self) -> None:
        md = (
            "## Tablas salariales 2026\n\n"
            "| Categoría<br>1.850,00 | 2026 |\n"
            "|---|---|\n"
            "| Jefe de cocina | 1.920,00 |\n"
        )
        rep = self._validate_synthetic(md)
        self.assertFalse(rep.passed)
        self.assertIn("MERGED_HEADER_CELL", {i.code for i in rep.issues})

    def test_trap_inconsistent_pipe_columns_promoted_under_strict(self) -> None:
        md = (
            "## Tablas salariales 2025\n\n"
            "| Categoría | Salario Base | Plus |\n"
            "|---|---|---|\n"
            "| Cocinero | 1.600,00 |\n"
        )
        non_strict = self._validate_synthetic(md, strict=False)
        strict_rep = self._validate_synthetic(md, strict=True)
        self.assertTrue(non_strict.passed)
        self.assertIn("INCONSISTENT_PIPE_COLUMNS", {i.code for i in non_strict.issues})
        self.assertFalse(strict_rep.passed)

    def test_trap_table_missing_year_and_missing_expected_year(self) -> None:
        manifest = {
            "doc_type": "convenio_hosteleria",
            "doc_role": "tablas",
            "expected_years": [2025, 2026],
            "territorio": "prueba",
            "start_page": 1,
            "end_page": 1,
            "justificacion": "Test sintético de tablas salariales.",
        }
        md = (
            "## Tablas salariales definitivas\n\n"
            "| Categoría | Salario | Plus | Manutención |\n"
            "|---|---|---|---|\n"
            "| Camarero | 1.500,00 | 120,00 | 55,00 |\n"
            "| Cocinero | 1.750,00 | 120,00 | 55,00 |\n"
        )
        rep = self._validate_synthetic(md, manifest_entry=manifest)
        codes = {i.code for i in rep.issues if i.severity == "ERROR"}
        self.assertFalse(rep.passed)
        self.assertIn("TABLE_MISSING_YEAR", codes)
        self.assertIn("MISSING_EXPECTED_YEAR", codes)

    def test_trap_decimal_parity_loss_against_pdf(self) -> None:
        pdf_text = "Tablas 2026\nCategoría A 1.500,00\nCategoría B 1.600,00\nCategoría C 1.700,00\n"
        md = (
            "## Tablas 2026\n\n"
            "| Categoría | Salario 2026 |\n|---|---|\n"
            "| Categoría A | 1.500,00 |\n"
            "| Categoría C | 1.700,00 |\n"
        )
        manifest = {
            "doc_type": "convenio_hosteleria",
            "doc_role": "tablas",
            "territorio": "prueba",
            "start_page": 1,
            "end_page": 1,
            "justificacion": "Test de paridad numérica.",
        }
        rep = self._validate_synthetic(md, manifest_entry=manifest, pdf_text=pdf_text)
        self.assertFalse(rep.passed)
        self.assertIn("DECIMAL_PARITY_LOSS", {i.code for i in rep.issues})

    def test_multi_year_columnar_table_satisfies_expected_years_and_detects_missing_column(
        self,
    ) -> None:
        manifest = {
            "doc_type": "convenio_hosteleria",
            "doc_role": "completo",
            "expected_years": [2025, 2026, 2027, 2028],
            "territorio": "prueba",
            "start_page": 1,
            "end_page": 1,
            "justificacion": "Test de tabla salarial multi-año en columnas.",
        }
        md_ok = (
            "## TABLAS SALARIALES 2025-2028\n\n"
            "### Hoteles 5 y 4 estrellas\n\n"
            "| Niveles | 2025 | 2026 | 2027 | 2028 |\n"
            "|---|---|---|---|---|\n"
            "| Nivel 1 | 1.571,85 € | 1.650,44 € | 1.716,46 € | 1.785,11 € |\n"
        )
        rep_ok = self._validate_synthetic(md_ok, manifest_entry=manifest)
        self.assertTrue(rep_ok.passed)
        self.assertNotIn("MISSING_EXPECTED_YEAR", {i.code for i in rep_ok.issues})

        md_missing = (
            "## TABLAS SALARIALES 2025-2028\n\n"
            "### Hoteles 5 y 4 estrellas\n\n"
            "| Niveles | 2025 | 2026 | 2028 |\n"
            "|---|---|---|---|\n"
            "| Nivel 1 | 1.571,85 € | 1.650,44 € | 1.785,11 € |\n"
        )
        rep_missing = self._validate_synthetic(md_missing, manifest_entry=manifest)
        self.assertFalse(rep_missing.passed)
        self.assertIn("MISSING_EXPECTED_YEAR", {i.code for i in rep_missing.issues})

    def test_prose_monetary_article_without_table_does_not_trigger_strict_missing_year(
        self,
    ) -> None:
        manifest = {
            "doc_type": "convenio_hosteleria",
            "doc_role": "completo",
            "territorio": "prueba",
            "start_page": 1,
            "end_page": 1,
            "justificacion": "Artículo en prosa con cuantías fijas en euros sin tabla.",
        }
        md = (
            "## CAPÍTULO VII\n\n"
            "### Artículo 38. Seguro colectivo.\n\n"
            "Las empresas concertarán un seguro con indemnización de 18.000,00 € por muerte "
            "y 30.000,00 € por invalidez permanente absoluta.\n"
        )
        rep = self._validate_synthetic(md, manifest_entry=manifest, strict=True)
        self.assertTrue(rep.passed, msg=rep.model_dump_json(indent=2))
        self.assertNotIn("TABLE_MISSING_YEAR", {i.code for i in rep.issues})

    def test_transposed_single_row_category_headers_not_flagged_as_dropped_column(
        self,
    ) -> None:
        md_transposed = (
            "## Uniformidad 2026\n\n"
            "| Personal con esmoquin | Personal cocina | Resto personal |\n"
            "|---|---|---|\n"
            "| 25,00 € | 18,42 € | 10,86 € |\n"
        )
        rep_ok = self._validate_synthetic(md_transposed, strict=True)
        self.assertTrue(rep_ok.passed, msg=rep_ok.model_dump_json(indent=2))
        self.assertNotIn("DROPPED_LABEL_COLUMN", {i.code for i in rep_ok.issues})

        md_years_bad = (
            "## Tablas 2025-2026\n\n"
            "| 2025 | 2026 |\n"
            "|---|---|\n"
            "| 1.850,00 | 1.920,00 |\n"
        )
        rep_bad = self._validate_synthetic(md_years_bad)
        self.assertFalse(rep_bad.passed)
        self.assertIn("DROPPED_LABEL_COLUMN", {i.code for i in rep_bad.issues})

    def test_table_label_parity_loss_catches_dropped_job_title_column(self) -> None:
        pdf_text = "\n".join(
            [
                "ANEXO I Tablas salariales 2026",
                "Jefe/a recepción 1º 1 1.514,51 € 1.514,51 €",
                "Recepcionista 2º 3 1.338,56 € 1.338,56 €",
                "Administrativo/a 2º 3 1.332,74 € 1.332,74 €",
                "Cocinero/a 2º 4 1.307,24 € 1.307,24 €",
                "Repostero/a 2º 2 1.411,48 € 1.411,48 €",
                "Encargado economato 2º 3 1.332,74 € 1.332,74 €",
                "Camarero/a 2º 4 1.320,04 € 1.320,04 €",
                "Sumiller 2º 4 1.300,86 € 1.300,86 €",
                "Gobernante/a 1º 1 1.436,65 € 1.436,65 €",
                "Mantenimiento especialista 2º 4 1.300,85 € 1.300,85 €",
            ]
        )
        md_dropped_jobs = (
            "## ANEXO I Tablas salariales 2026\n\n"
            "| Gr. Prof | Gr. sal | Bares | Restaurantes |\n"
            "|---|---|---|---|\n"
            "| 1º | 1 | 1.514,51 € | 1.514,51 € |\n"
            "| 2º | 3 | 1.338,56 € | 1.338,56 € |\n"
            "| 2º | 3 | 1.332,74 € | 1.332,74 € |\n"
            "| 2º | 4 | 1.307,24 € | 1.307,24 € |\n"
            "| 2º | 2 | 1.411,48 € | 1.411,48 € |\n"
            "| 2º | 3 | 1.332,74 € | 1.332,74 € |\n"
            "| 2º | 4 | 1.320,04 € | 1.320,04 € |\n"
            "| 2º | 4 | 1.300,86 € | 1.300,86 € |\n"
            "| 1º | 1 | 1.436,65 € | 1.436,65 € |\n"
            "| 2º | 4 | 1.300,85 € | 1.300,85 € |\n"
        )
        rep = self._validate_synthetic(
            md_dropped_jobs,
            pdf_text=pdf_text,
            manifest_entry={
                "doc_type": "convenio_hosteleria",
                "doc_role": "tablas",
                "expected_years": [2026],
                "territorio": "prueba",
                "start_page": 1,
                "end_page": 1,
                "justificacion": "Trampa sintética por omisión de columna de puestos.",
            },
        )
        self.assertFalse(rep.passed)
        self.assertIn("TABLE_LABEL_PARITY_LOSS", {i.code for i in rep.issues})

    def test_table_label_parity_filters_pymupdf_vertical_span_fusions(self) -> None:
        """Verifica que la validación de etiquetas filtra tokens fusionados verticales de sort=True sin dejar de exigir etiquetas reales."""
        from unittest.mock import patch

        pdf_sorted = "\n".join(
            [
                "I JEFE/A DE RECEPCIÓN 1.332,08 19.981,19",
                "II RECEPCIONISTA 1.268,96 19.034,45",
                "II COCINERO/A 1.268,96 19.034,45",
                "II CAMARERO/A 1.268,96 19.034,45",
                "III AYUDANTE/ACOCINA O CATERINGDE 1.229,59 18.443,78",
                "III AYUDANTE/ACAMARERODE 1.229,59 18.443,78",
                "III ADMINISTRATIVO/AAYUDANTEA 1.232,42 18.486,24",
                "IV AUXILIAR DE RESTAURACIÓN MODERNA 1.202,51 18.037,72",
            ]
        )
        pdf_unsorted = "\n".join(
            [
                "JEFE/A DE RECEPCIÓN",
                "RECEPCIONISTA",
                "COCINERO/A",
                "CAMARERO/A",
                "AYUDANTE/A DE COCINA O CATERING",
                "AYUDANTE/A DE CAMARERO",
                "AYUDANTEA ADMINISTRATIVO/A",
                "AUXILIAR DE RESTAURACIÓN MODERNA",
            ]
        )
        md_clean = (
            "## TABLAS SALARIALES 2026\n\n"
            "| GR. | CARGO | Salario Mensual | Salario Anual 2026 |\n"
            "|---|---|---|---|\n"
            "| I | JEFE/A DE RECEPCIÓN | 1.332,08 | 19.981,19 |\n"
            "| II | RECEPCIONISTA | 1.268,96 | 19.034,45 |\n"
            "| II | COCINERO/A | 1.268,96 | 19.034,45 |\n"
            "| II | CAMARERO/A | 1.268,96 | 19.034,45 |\n"
            "| III | AYUDANTE/A DE COCINA O CATERING | 1.229,59 | 18.443,78 |\n"
            "| III | AYUDANTE/A DE CAMARERO | 1.229,59 | 18.443,78 |\n"
            "| III | AYUDANTEA ADMINISTRATIVO/A | 1.232,42 | 18.486,24 |\n"
            "| IV | AUXILIAR DE RESTAURACIÓN MODERNA | 1.202,51 | 18.037,72 |\n"
        )

        with patch(
            "src.ingestion.validator._extract_manifest_pdf_text",
            side_effect=lambda _p, _e, sort=False: pdf_sorted if sort else pdf_unsorted,
        ):
            issues = _check_monetary_row_label_parity(md_clean, Path(__file__), None)
        self.assertEqual(issues, [])


class TestRetrievalSelectionLogic(unittest.TestCase):
    """Tests deterministas en CPU para cuotas y selección territorial en rerank_and_select_by_territory."""

    @staticmethod
    def _doc(
        chunk_id: str,
        *,
        capa: str = "convenio_provincial",
        territorio: str = "alicante",
        titulo: str = "CAPITULO V",
        articulo: str = "",
        tipo: str = "articulo",
        text: str = "",
        rerank_score: float = 0.1,
    ) -> RetrievedDocument:
        return RetrievedDocument(
            chunk_id=chunk_id,
            score=rerank_score,
            rerank_score=rerank_score,
            capa_normativa=capa,
            territorio=territorio,
            matched_territorio=territorio if capa == "convenio_provincial" else None,
            norma_titulo="Convenio Colectivo de Hostelería de Alicante",
            titulo_o_capitulo=titulo,
            articulo=articulo,
            tipo_contenido=tipo,
            source_file="convenio_alicante.md",
            text=text,
        )

    def test_extra_pay_title_first_and_separate_2026_extra_pay_table(self) -> None:
        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        candidates = [
            # Art. 32 tiene mayor score pero solo menciona "gratificaciones extraordinarias de verano, navidad y octubre"
            self._doc(
                "art32",
                articulo="Artículo 32. ESTRUCTURA DEL SALARIO",
                tipo="articulo",
                rerank_score=0.95,
                text=(
                    "Además del salario base, están las gratificaciones extraordinarias de verano, "
                    "navidad y octubre."
                ),
            ),
            self._doc(
                "art39",
                articulo="Artículo 39. REVISIÓN SALARIAL DURANTE LA VIGENCIA DEL CONVENIO",
                tipo="articulo",
                rerank_score=0.90,
                text="Para el año 2026 el incremento será de un 2%.",
            ),
            # Art. 38 lleva la rúbrica específica pero menor score inicial que Art. 32
            self._doc(
                "art38",
                articulo="Artículo 38. GRATIFICACIONES EXTRAORDINARIAS",
                tipo="articulo",
                rerank_score=0.60,
                text=(
                    "a) VERANO Y NAVIDAD: 10 de julio y 10 de diciembre.\n"
                    "b) OCTUBRE: cuantía fija el 10 de octubre."
                ),
            ),
            self._doc(
                "tbl_base_2026",
                titulo="TABLA DE RETRIBUCIONES — Del 1 de enero a 31 de diciembre de 2026",
                articulo="Salarios base mensuales",
                tipo="tabla_salarial",
                rerank_score=0.92,
                text=(
                    "| NIVELES | GRUPOS DE ESTABLECIMIENTOS A | B | C |\n"
                    "|---|---|---|---|\n"
                    "| 1 | 1.727,77 | 1.644,83 | 1.499,70 |\n"
                    "| 4 | 1.461,45 | 1.388,30 | 1.314,25 |"
                ),
            ),
            self._doc(
                "tbl_extra_2026",
                titulo="TABLA DE RETRIBUCIONES — Del 1 de enero a 31 de diciembre de 2026",
                articulo="Valor del plus de nocturnidad por hora trabajada (Art. 34)",
                tipo="tabla_salarial",
                rerank_score=0.35,
                text=(
                    "| NIVELES | A | B | C |\n|---|---|---|---|\n| 4 | 1,21 | 1,14 | 1,10 |\n\n"
                    "### Conceptos económicos adicionales\n"
                    "| Concepto | Importe |\n|---|---|\n"
                    "| Gratificación Extraordinaria Octubre (Art. 38 letra b) | 1.235,82 |"
                ),
            ),
            self._doc(
                "anexo1",
                titulo="ANEXO I",
                articulo="ANEXO I (Parte 1/2)",
                tipo="anexo_o_disposicion",
                rerank_score=0.50,
                text="GRUPO A: Hoteles y hoteles-apartamentos de 4 estrellas, 4 estrellas superior y 5 estrellas.",
            ),
            self._doc(
                "anexo2",
                titulo="ANEXO II",
                articulo="ANEXO II (Parte 1/2)",
                tipo="tabla_salarial",
                rerank_score=0.55,
                text="| NIVEL 4 |\n|---|\n| Cocinero/a |",
            ),
            self._doc("aleh1", capa="aleh_estatal", territorio="estatal", articulo="Art. 16 ALEH", rerank_score=0.70, text="Área Funcional 2ª Cocina: Cocinero/a."),
            self._doc("aleh2", capa="aleh_estatal", territorio="estatal", articulo="Preámbulo ALEH", rerank_score=0.65, text="VI ALEH."),
            self._doc("et1", capa="estatuto_trabajadores", territorio="estatal", articulo="Art. 26 ET", rerank_score=0.68, text="Del salario."),
            self._doc("et2", capa="estatuto_trabajadores", territorio="estatal", articulo="Art. 31 ET", rerank_score=0.64, text="Gratificaciones extraordinarias."),
        ]

        selected = store.rerank_and_select_by_territory(
            candidates=candidates,
            query=(
                "Soy cocinero en un hotel de 4 estrellas en Benidorm (Alicante), "
                "¿cuál es mi salario base mensual vigente en 2026 y qué pagas extraordinarias me corresponden?"
            ),
            territorios=["alicante"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato, Grupo Profesional II)",
        )
        selected_ids = {d.chunk_id for d in selected}
        self.assertLessEqual(len(selected), 10)
        self.assertIn("art38", selected_ids)
        self.assertIn("tbl_base_2026", selected_ids)
        self.assertIn("tbl_extra_2026", selected_ids)
        self.assertIn("anexo1", selected_ids)
        self.assertIn("anexo2", selected_ids)

    def test_build_filter_preserves_multiword_territories_and_aliases(self) -> None:
        f_lp = AiHorecaVectorStore._build_filter(provincia="las_palmas")
        self.assertEqual(f_lp.must[0].match.value, "las_palmas")

        f_lanz = AiHorecaVectorStore._build_filter(provincia="Lanzarote")
        self.assertEqual(f_lanz.must[0].match.value, "las_palmas")

        f_pair = AiHorecaVectorStore._build_filter(provincia="madrid,_leon")
        self.assertEqual(f_pair.must[0].match.any, ["madrid", "leon"])

        f_canarias = AiHorecaVectorStore._build_filter(provincia="las_palmas,_santa_cruz_tenerife")
        self.assertEqual(f_canarias.must[0].match.any, ["las_palmas", "santa_cruz_tenerife"])

        for isla in ("La Palma", "La Gomera", "El Hierro"):
            f_isla = AiHorecaVectorStore._build_filter(provincia=isla)
            self.assertEqual(f_isla.must[0].match.value, "santa_cruz_tenerife", msg=isla)

    def test_date_span_and_preferred_monetary_table_selection(self) -> None:
        ref = date(2026, 11, 22)
        d_25_26 = self._doc(
            "t25_26",
            territorio="santa_cruz_tenerife",
            titulo="ANEXO I. Tablas salariales 1 de julio 2025 - 30 de junio 2026",
            articulo="AF 2ª — Cocina y Economato",
            tipo="tabla_salarial",
            text="| Cocinero/a | 1.403,03 € | 1.382,34 € |",
        )
        d_26_27 = self._doc(
            "t26_27",
            territorio="santa_cruz_tenerife",
            titulo="ANEXO I. Tablas salariales 1 de julio 2026 - 30 de junio 2027",
            articulo="AF 2ª — Cocina y Economato",
            tipo="tabla_salarial",
            text="| Cocinero/a | 1.448,63 € | 1.427,27 € |",
        )
        d_27_28 = self._doc(
            "t27_28",
            territorio="santa_cruz_tenerife",
            titulo="ANEXO I. Tablas salariales 1 de julio 2027 - 30 de junio 2028",
            articulo="AF 2ª — Cocina y Economato",
            tipo="tabla_salarial",
            text="| Cocinero/a | 1.495,71 € | 1.473,66 € |",
        )

        self.assertEqual(
            AiHorecaVectorStore._extract_chunk_date_span(d_25_26),
            (date(2025, 7, 1), date(2026, 6, 30)),
        )
        self.assertEqual(
            AiHorecaVectorStore._extract_chunk_date_span(d_26_27),
            (date(2026, 7, 1), date(2027, 6, 30)),
        )

        tenerife_docs = [d_25_26, d_26_27, d_27_28]
        self.assertEqual(
            AiHorecaVectorStore._select_preferred_monetary_tables(tenerife_docs, [], reference_date=ref),
            {"t26_27"},
        )
        self.assertEqual(
            AiHorecaVectorStore._select_preferred_monetary_tables(tenerife_docs, [2026], reference_date=ref),
            {"t26_27"},
        )
        self.assertEqual(
            AiHorecaVectorStore._select_preferred_monetary_tables(tenerife_docs, [2025], reference_date=ref),
            {"t25_26"},
        )

        d_ultra_25 = self._doc(
            "lp_25",
            territorio="las_palmas",
            titulo="TABLAS SALARIALES AÑO 2025",
            articulo="Nivel IV",
            tipo="tabla_salarial",
            text="| Nivel IV | 1.518,51 € |",
        )
        self.assertEqual(
            AiHorecaVectorStore._select_preferred_monetary_tables([d_ultra_25], [], reference_date=ref),
            {"lp_25"},
        )

        area_pat = AiHorecaVectorStore._extract_aleh_area_pattern(
            "Cocinero/a (Área Funcional 2ª Cocina y Economato, Grupo Profesional II)"
        )
        self.assertIsNotNone(area_pat)
        self.assertTrue(AiHorecaVectorStore._doc_matches_area(d_26_27, area_pat))

    def test_audit_accepts_annual_percentage_revision_and_prorated_and_rejects_hallucination(self) -> None:
        docs = [
            self._doc(
                "lp_tbl_2025",
                territorio="las_palmas",
                articulo="TABLAS SALARIALES AÑO 2025",
                tipo="tabla_salarial",
                text="| Nivel IV | 1.518,51 |",
            ),
            self._doc(
                "lp_acuerdo_2026",
                territorio="las_palmas",
                articulo="Preámbulo / Encabezado (Parte 2/4)",
                tipo="articulo",
                text="CUARTO. El incremento salarial para 2026 será de 4,00% sobre las tablas de 2025.",
            ),
        ]
        cite = LegalCitation(
            norma="Convenio Colectivo de Hostelería de Las Palmas",
            capa_normativa="convenio_provincial",
            articulo_o_tabla="Acuerdo Cuarto y Tabla 2025",
            extracto_clave="1.518,51 € en abril 2025 + 4,00 % en enero 2026.",
        )

        synth_ok = LegalSynthesisSchema(
            jerarquia_normativa_aplicada="Convenio Las Palmas sobre mínimos ET.",
            citas_normativas=[cite],
            cifras_y_datos_criticos=["1.518,51 €", "4,00%"],
            respuesta_final_markdown=(
                "Según la Tabla Salarial 2025 el salario base es 1.518,51 € mensuales; "
                "aplicando la subida obligatoria del 4,00 % prevista en el Acuerdo Cuarto para 2026, "
                "el importe actualizado asciende a 1.579,25 € brutos/mes en 14 pagas "
                "(1.842,46 € brutos/mes prorrateado en 12 pagas)."
            ),
        )
        rep_ok = AiHorecaGraphNodes._audit_numerical_and_citation_fidelity(
            synthesis=synth_ok,
            docs=docs,
            expected_territorio="las_palmas",
        )
        self.assertTrue(rep_ok.passed, msg=rep_ok.model_dump_json(indent=2))
        self.assertEqual(rep_ok.unverified_numbers, [])

        synth_bad = LegalSynthesisSchema(
            jerarquia_normativa_aplicada="Convenio Las Palmas.",
            citas_normativas=[cite],
            cifras_y_datos_criticos=["1.518,51 €"],
            respuesta_final_markdown=(
                "Según la Tabla Salarial 2025 corresponde 1.518,51 € y en 2026 pasaría a 1.999,99 €."
            ),
        )
        rep_bad = AiHorecaGraphNodes._audit_numerical_and_citation_fidelity(
            synthesis=synth_bad,
            docs=docs,
            expected_territorio="las_palmas",
        )
        self.assertFalse(rep_bad.passed)
        self.assertIn("1.999,99", rep_bad.unverified_numbers)

    def test_router_rescues_supported_insular_province_reclassified_from_unsupported(self) -> None:
        inline, _ = _format_supported_territories_display(
            {"santa_cruz_tenerife", "las_palmas", "baleares"}
        )
        for token in (
            "La Palma",
            "La Gomera",
            "El Hierro",
            "Lanzarote",
            "Fuerteventura",
            "Mallorca",
            "Ibiza",
        ):
            self.assertIn(token, inline)

        nodes = AiHorecaGraphNodes.__new__(AiHorecaGraphNodes)
        nodes.indexed_territories = {"santa_cruz_tenerife", "las_palmas", "madrid"}

        fake_analysis = QueryAnalysisSchema(
            intent="UNSUPPORTED_PROVINCE",
            motivo_clasificacion="La Palma no aparece literal",
            provincias_detectadas_en_turno_actual=["la palma"],
            cambio_de_puesto_en_turno_actual=True,
            requiere_consulta_normativa_bbdd=False,
            requiere_convenio_provincial=True,
            requiere_puesto_o_categoria=True,
            oficio_coloquial_detectado="cocinero",
            categoria_profesional_aleh="Cocinero/a (Área Funcional 2ª Cocina y Economato, Grupo Profesional II)",
            area_funcional_aleh="Área Funcional 2ª",
            consulta_autocontenida_resuelta="Salario base de cocinero en hotel de 4 estrellas en La Palma",
            query_busqueda_hibrida="salario base cocinero hotel 4 estrellas Santa Cruz de Tenerife tablas salariales",
        )

        with patch(
            "src.graph.nodes._call_structured_llm",
            return_value=(fake_analysis, "mock-lite"),
        ):
            out = nodes.analyze_and_route_node(
                {
                    "query": "Soy cocinero en un hotel de 4 estrellas en La Palma, ¿cuál es mi salario base?",
                    "conversation_history": [],
                    "session_slots": {},
                }
            )

        self.assertEqual(out["intent"], "HOSPITALITY_CORE")
        self.assertEqual(out["territorio_normalizado"], "santa_cruz_tenerife")
        self.assertTrue(out["requiere_consulta_normativa_bbdd"])
        self.assertTrue(out["datos_completos"])
        self.assertEqual(out["route_decision"], "parallel_retrieve")

    def test_multi_topic_title_first_and_area_stem_table_priority(self) -> None:
        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        candidates = [
            self._doc(
                "art23",
                territorio="santa_cruz_tenerife",
                articulo="Artículo 23º. Jornada Nocturna",
                tipo="articulo",
                rerank_score=0.96,
                text="Las horas nocturnas entre 22:00 y 06:00 se retribuyen con un 50% de incremento.",
            ),
            self._doc(
                "art32_extra_mention",
                territorio="santa_cruz_tenerife",
                articulo="Artículo 32º. Salario Bruto Garantizado",
                tipo="articulo",
                rerank_score=0.92,
                text="La estructura salarial contempla gratificaciones extraordinarias y complementos.",
            ),
            self._doc(
                "art19",
                territorio="santa_cruz_tenerife",
                articulo="Artículo 19º. Clasificación de Empresas",
                tipo="articulo",
                rerank_score=0.88,
                text="Clasificación de establecimientos por grupos.",
            ),
            self._doc(
                "art24",
                territorio="santa_cruz_tenerife",
                articulo="Artículo 24º. Horas Extraordinarias",
                tipo="articulo",
                rerank_score=0.45,
                text="Dividiendo el total devengado anual entre 1.829 horas.",
            ),
            self._doc(
                "tbl_parte2_ayudante",
                territorio="santa_cruz_tenerife",
                titulo="ANEXO I. 1 de julio 2026 - 30 de junio 2027 | CLASIFICACIÓN 3",
                articulo="AF 3ª RESTAURANTE (Parte 2/2)",
                tipo="tabla_salarial",
                rerank_score=0.94,
                text="| Ayudante/a de camarero | 3º | 5 | 1.298,23 € |",
            ),
            self._doc(
                "tbl_3d_camarero",
                territorio="santa_cruz_tenerife",
                titulo="ANEXO I. 1 de julio 2026 - 30 de junio 2027 | CLASIFICACIÓN 3D. RESTAURACIÓN Y OCIO",
                articulo="AF 3ª: Restaurante, Sala, Bar y Similares",
                tipo="tabla_salarial",
                rerank_score=0.72,
                text="| Camarero/a. | 2º | 4 | 1.320,04 € |",
            ),
            self._doc(
                "anexo2",
                territorio="santa_cruz_tenerife",
                titulo="ANEXO II. CLASIFICACIÓN EMPRESAS",
                articulo="Tabla de clasificación de empresas",
                tipo="tabla_salarial",
                rerank_score=0.80,
                text="| D | Pensiones | Aptos | Restaurantes | Club |",
            ),
            self._doc(
                "art7",
                territorio="santa_cruz_tenerife",
                articulo="Artículo 7º. Revisión Salarial",
                tipo="articulo",
                rerank_score=0.90,
                text="Cláusula de revisión salarial por IPC.",
            ),
            self._doc(
                "aleh1",
                capa="aleh_estatal",
                territorio="estatal",
                articulo="Art. 15 ALEH",
                rerank_score=0.70,
                text="Área Funcional 3ª: Camarero/a.",
            ),
            self._doc(
                "aleh2",
                capa="aleh_estatal",
                territorio="estatal",
                articulo="Art. 16 ALEH",
                rerank_score=0.66,
                text="Grupos profesionales VI ALEH.",
            ),
            self._doc(
                "et1",
                capa="estatuto_trabajadores",
                territorio="estatal",
                articulo="Art. 35 ET",
                rerank_score=0.68,
                text="Horas extraordinarias.",
            ),
            self._doc(
                "et2",
                capa="estatuto_trabajadores",
                territorio="estatal",
                articulo="Art. 36 ET",
                rerank_score=0.64,
                text="Trabajo nocturno.",
            ),
        ]

        selected = store.rerank_and_select_by_territory(
            candidates=candidates,
            query=(
                "Trabajo como camarero en un restaurante ordinario en San Sebastián de La Gomera. "
                "¿Cuál es mi salario base, cómo se retribuye la nocturnidad y cuál es el divisor anual "
                "para calcular las horas extraordinarias?"
            ),
            territorios=["santa_cruz_tenerife"],
            use_cohere_rerank=False,
            role_context="camarero | Camarero/a (Área Funcional 3ª Restauración) | Área Funcional 3ª",
        )
        selected_ids = {d.chunk_id for d in selected}
        self.assertIn("art23", selected_ids)
        self.assertIn("art24", selected_ids)
        self.assertIn("tbl_3d_camarero", selected_ids)
        self.assertNotIn("tbl_parte2_ayudante", selected_ids)

    def test_atomic_replace_source_files_fails_fast_on_per_day_quota_without_deleting(self) -> None:
        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        store.collection_name = "test_collection"
        store.qdrant = MagicMock()
        store.ensure_collection = MagicMock()
        store._embed_sparse_batch = MagicMock()
        store.genai_client = MagicMock()
        store.genai_client.models.embed_content.side_effect = RuntimeError(
            "429 RESOURCE_EXHAUSTED: EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier"
        )

        chunk = LegalChunk(
            chunk_id="00000000-0000-0000-0000-000000000001",
            source_file="convenio_santa_cruz_tenerife.md",
            norma_titulo="Convenio Santa Cruz de Tenerife",
            capa_normativa="convenio_provincial",
            territorio="santa_cruz_tenerife",
            provincias_aplicables=["santa_cruz_tenerife"],
            titulo_o_capitulo="CAPÍTULO VI",
            articulo="Artículo 34º. Pagas Extraordinarias",
            tipo_contenido="articulo",
            chunk_index=0,
            text="Texto artículo 34º",
        )

        with self.assertRaises(RuntimeError) as ctx:
            store.index_chunks(
                [chunk],
                replace_source_files=["convenio_santa_cruz_tenerife.md"],
            )

        self.assertIn("Cuota diaria agotada", str(ctx.exception))
        # Fail-fast: exactamente 1 intento sin bucle 8x25s
        self.assertEqual(store.genai_client.models.embed_content.call_count, 1)
        # Atomicidad: nunca borra ni upserta si fallaron los embeddings
        store.qdrant.delete.assert_not_called()
        store.qdrant.upsert.assert_not_called()

    def test_establishment_subsector_disambiguates_hotel_vs_ordinary_restaurant_tables(
        self,
    ) -> None:
        self.assertEqual(
            AiHorecaVectorStore._extract_query_establishment_subsector(
                "Trabajo como camarero en un restaurante ordinario en La Gomera"
            ),
            "restauracion",
        )
        self.assertEqual(
            AiHorecaVectorStore._extract_query_establishment_subsector(
                "Soy camarero en un hotel de 4 estrellas en Alicante"
            ),
            "hospedaje",
        )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        common_cands = [
            self._doc(
                "art23",
                territorio="santa_cruz_tenerife",
                articulo="Artículo 23º. Jornada Nocturna",
                tipo="articulo",
                rerank_score=0.90,
                text="Trabajo nocturno del 50%.",
            ),
            self._doc(
                "art24",
                territorio="santa_cruz_tenerife",
                articulo="Artículo 24º. Horas Extraordinarias",
                tipo="articulo",
                rerank_score=0.88,
                text="Dividiendo el total devengado anual entre 1.829 horas.",
            ),
            self._doc(
                "art32",
                territorio="santa_cruz_tenerife",
                articulo="Artículo 32º. Salario Bruto Garantizado",
                tipo="articulo",
                rerank_score=0.85,
                text="Salarios brutos garantizados.",
            ),
            self._doc(
                "art7",
                territorio="santa_cruz_tenerife",
                articulo="Artículo 7º. Revisión Salarial",
                tipo="articulo",
                rerank_score=0.82,
                text="Revisión salarial.",
            ),
            self._doc(
                "tbl_cls1_hoteles",
                territorio="santa_cruz_tenerife",
                titulo="ANEXO I. Tablas salariales 1 de julio 2026 - 30 de junio 2027 | CLASIFICACIÓN 1. HOTELES Y PENSIONES",
                articulo="AF 3ª Restaurante, Sala, Bar y Similares (Parte 1/2)",
                tipo="tabla_salarial",
                rerank_score=0.95,
                text=(
                    "| AF 3ª | Gr. Prof | Gr. sal | H 5* | H 4* | H 3* | Pensiones |\n"
                    "|---|---|---|---|---|---|---|\n"
                    "| Camarero/a. | 2º | 4 | 1.455,26 € | 1.455,26 € | 1.433,90 € | 1.369,76 € |"
                ),
            ),
            self._doc(
                "tbl_cls3_lujo",
                territorio="santa_cruz_tenerife",
                titulo="ANEXO I. Tablas salariales 1 de julio 2026 - 30 de junio 2027 | CLASIFICACIÓN 3. CAMPOS DE GOLF, CASINOS... RESTAURACIÓN",
                articulo="AF 3ª RESTAURANTE (Parte 1/2)",
                tipo="tabla_salarial",
                rerank_score=0.90,
                text=(
                    "| AF 3ª | Gr. Prof | Gr. sal | Campos golf | Casinos | Rtesy cafés bares lujo |\n"
                    "|---|---|---|---|---|---|\n"
                    "| Camarero/a. | 2º | 4 | 1.455,26 € | 1.455,26 € | 1.455,26 € |"
                ),
            ),
            self._doc(
                "tbl_cls3d_restauracion",
                territorio="santa_cruz_tenerife",
                titulo="ANEXO I. Tablas salariales 1 de julio 2026 - 30 de junio 2027 | CLASIFICACIÓN 3D. RESTAURACIÓN Y OCIO",
                articulo="AF 3ª: Restaurante, Sala, Bar y Similares",
                tipo="tabla_salarial",
                rerank_score=0.60,
                text=(
                    "| Puesto | Gr. Prof | Gr. sal | Bares y Cafet. | Rtes | Sal. recreativos |\n"
                    "|---|---|---|---|---|---|\n"
                    "| Camarero/a. | 2º | 4 | 1.320,04 € | 1.320,04 € | 1.320,04 € |"
                ),
            ),
            self._doc(
                "anexo2",
                territorio="santa_cruz_tenerife",
                titulo="ANEXO II. CLASIFICACIÓN EMPRESAS",
                articulo="Tabla de clasificación de empresas",
                tipo="tabla_salarial",
                rerank_score=0.75,
                text="| D | Pensiones | Aptos | Restaurantes | Club |",
            ),
            self._doc("aleh1", capa="aleh_estatal", territorio="estatal", articulo="Art. 15 ALEH", rerank_score=0.70, text="AF 3ª"),
            self._doc("aleh2", capa="aleh_estatal", territorio="estatal", articulo="Art. 16 ALEH", rerank_score=0.68, text="Grupo II"),
            self._doc("et1", capa="estatuto_trabajadores", territorio="estatal", articulo="Art. 26 ET", rerank_score=0.69, text="Salario"),
            self._doc("et2", capa="estatuto_trabajadores", territorio="estatal", articulo="Art. 36 ET", rerank_score=0.67, text="Nocturnidad"),
        ]

        role_ctx = "camarero | Camarero/a (Área Funcional 3ª Restauración) | Área Funcional 3ª"

        sel_rest = store.rerank_and_select_by_territory(
            candidates=common_cands,
            query="Trabajo como camarero en un restaurante ordinario en San Sebastián de La Gomera. ¿Salario, nocturnidad y divisor?",
            territorios=["santa_cruz_tenerife"],
            use_cohere_rerank=False,
            role_context=role_ctx,
        )
        rest_ids = {d.chunk_id for d in sel_rest}
        self.assertIn("tbl_cls3d_restauracion", rest_ids)
        self.assertNotIn("tbl_cls1_hoteles", rest_ids)
        self.assertNotIn("tbl_cls3_lujo", rest_ids)

        sel_hotel = store.rerank_and_select_by_territory(
            candidates=common_cands,
            query="Trabajo como camarero en un hotel de 4 estrellas en Tenerife. ¿Cuál es mi salario base?",
            territorios=["santa_cruz_tenerife"],
            use_cohere_rerank=False,
            role_context=role_ctx,
        )
        hotel_ids = {d.chunk_id for d in sel_hotel}
        self.assertIn("tbl_cls1_hoteles", hotel_ids)
        self.assertNotIn("tbl_cls3d_restauracion", hotel_ids)


class TestEvaluationCheckpointLogic(unittest.TestCase):
    """Tests deterministas en CPU para el checkpoint incremental por caso y reanudación multi-turno."""

    @staticmethod
    def _case(
        case_id: str,
        session_id: str,
        *,
        reset_session_before: bool = True,
    ) -> GoldenTestCase:
        return GoldenTestCase(
            case_id=case_id,
            category="guardrail_routing",
            session_id=session_id,
            reset_session_before=reset_session_before,
            query=f"Consulta {case_id}",
            expected_intent="HOSPITALITY_CORE",
            expected_route="ask_clarification",
            expected_territorio=None,
            ground_truth_reference=f"Referencia {case_id}",
        )

    @staticmethod
    def _cached(tc: GoldenTestCase, final_response: str = "OK") -> EvaluationCaseResult:
        return EvaluationCaseResult(
            case_id=tc.case_id,
            category=tc.category,
            session_id=tc.session_id,
            query=tc.query,
            effective_query=tc.query,
            expected_intent=tc.expected_intent,
            predicted_intent=tc.expected_intent,
            intent_match=True,
            expected_route=tc.expected_route,
            predicted_route=tc.expected_route,
            route_match=True,
            expected_territorio=tc.expected_territorio,
            predicted_territorio=tc.expected_territorio,
            territorio_match=True,
            num_retrieved_docs=0,
            retrieved_layers=[],
            retrieved_articles=[],
            layer_coverage_score=1.0,
            citation_recall_at_k=1.0,
            ground_truth_number_hit=1.0,
            zero_numerical_hallucination=True,
            verified_numbers=[],
            unverified_numbers=[],
            faithfulness=1.0,
            answer_relevancy=1.0,
            context_recall_semantic=1.0,
            hierarchy_application_score=1.0,
            judge_critique="ok",
            judge_model_used="mock",
            node_timings_ms={"analyze_and_route": 10.0},
            total_latency_ms=10.0,
            final_response=final_response,
        )

    def test_checkpoint_skippable_ids_enforces_multiturn_session_chain_integrity(self) -> None:
        c1 = self._case("C1", "ses-1", reset_session_before=True)
        c2 = self._case("C2", "ses-m", reset_session_before=True)
        c3 = self._case("C3", "ses-m", reset_session_before=False)
        c4 = self._case("C4", "ses-m", reset_session_before=False)
        c5 = self._case("C5", "ses-2", reset_session_before=True)
        c6 = self._case("C6", "ses-2", reset_session_before=False)
        dataset = [c1, c2, c3, c4, c5, c6]

        cached = {tc.case_id: self._cached(tc) for tc in (c1, c2, c3, c5, c6)}
        skippable = _compute_skippable_case_ids(dataset, cached)
        self.assertEqual(skippable, {"C1", "C5", "C6"})

    def test_evaluate_golden_dataset_saves_atomically_and_resumes_after_midrun_error(self) -> None:
        t1 = self._case("T1", "ses-t1", reset_session_before=True)
        t2 = self._case("T2", "ses-t2", reset_session_before=True)
        t3 = self._case("T3", "ses-t3", reset_session_before=True)
        dataset = [t1, t2, t3]

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "evaluation_results.json"

            calls_run1: list[str] = []

            def _run1_side_effect(*, query: str, session_id: str, **_: object) -> dict[str, object]:
                calls_run1.append(session_id)
                if session_id == "ses-t3":
                    raise RuntimeError("503 UNAVAILABLE")
                return {
                    "intent": "HOSPITALITY_CORE",
                    "route_decision": "ask_clarification",
                    "territorio_normalizado": None,
                    "retrieved_docs": [],
                    "audit_report": {"unverified_numbers": [], "verified_numbers": []},
                    "node_timings_ms": {"analyze_and_route": 12.0},
                    "final_response": f"Resp {session_id}",
                }

            with (
                patch("src.evaluation.evaluator.AiHorecaVectorStore", return_value=MagicMock()),
                patch("src.evaluation.evaluator.build_aihoreca_graph", return_value=MagicMock()),
                patch("src.evaluation.evaluator.run_legal_query", side_effect=_run1_side_effect),
            ):
                with self.assertRaises(RuntimeError):
                    evaluate_golden_dataset(
                        force_recompute=True,
                        output_path=out_path,
                        cases=dataset,
                        skip_semantic_judge=True,
                    )

            self.assertTrue(out_path.exists())
            self.assertFalse(out_path.with_name(f"{out_path.name}.tmp").exists())
            partial_data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual([c["case_id"] for c in partial_data["cases"]], ["T1", "T2"])

            calls_run2: list[str] = []

            def _run2_side_effect(*, query: str, session_id: str, **_: object) -> dict[str, object]:
                calls_run2.append(session_id)
                return {
                    "intent": "HOSPITALITY_CORE",
                    "route_decision": "ask_clarification",
                    "territorio_normalizado": None,
                    "retrieved_docs": [],
                    "audit_report": {"unverified_numbers": [], "verified_numbers": []},
                    "node_timings_ms": {"analyze_and_route": 15.0},
                    "final_response": f"Resp {session_id}",
                }

            with (
                patch("src.evaluation.evaluator.AiHorecaVectorStore", return_value=MagicMock()),
                patch("src.evaluation.evaluator.build_aihoreca_graph", return_value=MagicMock()),
                patch("src.evaluation.evaluator.run_legal_query", side_effect=_run2_side_effect),
            ):
                resumed_report = evaluate_golden_dataset(
                    force_recompute=False,
                    output_path=out_path,
                    cases=dataset,
                    skip_semantic_judge=True,
                )

            self.assertEqual(calls_run2, ["ses-t3"])
            self.assertEqual([c.case_id for c in resumed_report.cases], ["T1", "T2", "T3"])
            final_data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual([c["case_id"] for c in final_data["cases"]], ["T1", "T2", "T3"])

    def test_evaluate_golden_dataset_subset_force_preserves_other_cached_cases(self) -> None:
        t1 = self._case("T1", "ses-t1")
        t2 = self._case("T2", "ses-t2")
        t3 = self._case("T3", "ses-t3")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "evaluation_results.json"
            seed = {
                "total_cases": 3,
                "generative_cases": 0,
                "guardrail_and_hitl_cases": 3,
                "intent_accuracy": 1.0,
                "route_accuracy": 1.0,
                "territorio_accuracy": 1.0,
                "mean_layer_coverage": 0.0,
                "mean_citation_recall_at_k": 0.0,
                "mean_ground_truth_number_hit": 0.0,
                "zero_hallucination_rate": 1.0,
                "mean_faithfulness": 1.0,
                "mean_answer_relevancy": 1.0,
                "mean_context_recall_semantic": 1.0,
                "mean_hierarchy_application_score": 1.0,
                "mean_routing_latency_ms": 10.0,
                "mean_retrieval_latency_ms": 0.0,
                "mean_synthesis_latency_ms": 0.0,
                "mean_total_latency_ms": 10.0,
                "cases": [self._cached(tc, final_response=f"Old {tc.case_id}").model_dump() for tc in (t1, t2, t3)],
            }
            out_path.write_text(json.dumps(seed, ensure_ascii=False, indent=2), encoding="utf-8")

            with (
                patch("src.evaluation.evaluator.AiHorecaVectorStore", return_value=MagicMock()),
                patch("src.evaluation.evaluator.build_aihoreca_graph", return_value=MagicMock()),
                patch(
                    "src.evaluation.evaluator.run_legal_query",
                    return_value={
                        "intent": "HOSPITALITY_CORE",
                        "route_decision": "ask_clarification",
                        "territorio_normalizado": None,
                        "retrieved_docs": [],
                        "audit_report": {"unverified_numbers": [], "verified_numbers": []},
                        "node_timings_ms": {"analyze_and_route": 20.0},
                        "final_response": "Updated T2",
                    },
                ),
            ):
                subset_report = evaluate_golden_dataset(
                    force_recompute=True,
                    output_path=out_path,
                    cases=[t2],
                    skip_semantic_judge=True,
                    preserve_other_cached=True,
                )

            self.assertEqual([c.case_id for c in subset_report.cases], ["T2"])
            self.assertEqual(subset_report.cases[0].final_response, "Updated T2")
            persisted = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(
                [(c["case_id"], c["final_response"]) for c in persisted["cases"]],
                [("T1", "Old T1"), ("T2", "Updated T2"), ("T3", "Old T3")],
            )


class TestCadizIngestionAndRetrieval(unittest.TestCase):
    """Invariantes CPU para el convenio de Cádiz y extracción tabular vectorial por clip."""

    def test_cadiz_territory_canonicalization_and_pretty_label(self) -> None:
        self.assertEqual(_canonicalize_llm_province("Cádiz"), "cadiz")
        self.assertEqual(_canonicalize_llm_province("Provincia de Cádiz"), "cadiz")
        self.assertEqual(_canonicalize_territory("Cádiz"), "cadiz")
        self.assertEqual(_pretty_territory_label("cadiz"), "Cádiz")

    def test_cadiz_silver_chunks_and_2026_table_selection(self) -> None:
        cadiz_md = PROCESSED_DATA_DIR / "convenio_cadiz.md"
        if not cadiz_md.exists():
            self.skipTest("convenio_cadiz.md no disponible en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(cadiz_md, boundaries_cache=cache)
        self.assertEqual(len(chunks), 87)

        texts_all = "\n".join(c.text for c in chunks)
        self.assertIn("ART. 7º.- NOCTURNIDAD", texts_all)
        self.assertIn("ART. 8º.- PAGAS EXTRAORDINARIAS", texts_all)
        self.assertIn("ART. 20º.- JORNADA DE TRABAJO", texts_all)
        self.assertIn("ART. 21º.- HORAS EXTRAORDINARIAS", texts_all)
        self.assertIn("Cocinero/a.", texts_all)
        self.assertIn("Camarero/a.", texts_all)

        anexo3_tables = [
            c
            for c in chunks
            if c.tipo_contenido == "tabla_salarial" and "ANEXO III" in c.titulo_o_capitulo
        ]
        self.assertEqual(len(anexo3_tables), 4)

        docs_anexo3 = [
            RetrievedDocument(
                chunk_id=c.chunk_id,
                source_file=c.source_file,
                norma_titulo=c.norma_titulo,
                capa_normativa=c.capa_normativa,
                territorio=c.territorio,
                titulo_o_capitulo=c.titulo_o_capitulo,
                articulo=c.articulo,
                tipo_contenido=c.tipo_contenido,
                text=c.text,
                score=0.9,
            )
            for c in anexo3_tables
        ]
        selected_ids = AiHorecaVectorStore._select_preferred_monetary_tables(
            docs_anexo3,
            [],
            reference_date=date(2026, 11, 23),
        )
        selected_docs = [d for d in docs_anexo3 if d.chunk_id in selected_ids]
        self.assertEqual(len(selected_docs), 1)
        self.assertIn("TABLA SALARIAL 2026", selected_docs[0].articulo)
        self.assertIn("1.447,69", selected_docs[0].text)
        self.assertIn("1.411,04", selected_docs[0].text)
        self.assertIn("1.253,89", selected_docs[0].text)
        self.assertIn("3,02", selected_docs[0].text)

    def test_cadiz_pdf_prose_filter_and_clip_table_cpu(self) -> None:
        cadiz_pdf = RAW_DATA_DIR / "convenio_cadiz.pdf"
        if not cadiz_pdf.exists():
            self.skipTest("convenio_cadiz.pdf no disponible en data/raw/")

        doc = pymupdf.open(cadiz_pdf)
        try:
            self.assertFalse(_page_has_complex_table(doc[1]))  # P02 prosa con decimales inline
            self.assertFalse(_page_has_complex_table(doc[4]))  # P05 prosa con importes seguro/natalidad
            p10_md = _extract_vector_tables_page_cpu(doc[9], layout="double_column")
            self.assertIsNotNone(p10_md)
            assert p10_md is not None
            missing, total, _ = _count_missing_spanish_decimals(doc[9].get_text("text"), p10_md)
            self.assertGreater(total, 50)
            self.assertEqual(missing, 0)
            self.assertIn("| GRUPO 3 | 1.447,69 | 1.292,71 | 1.272,06 |", p10_md)
            self.assertIn("Encargado/a de Lavandería/Lencería", p10_md)
            self.assertIn("Dependiente/a 1ª/1º.", p10_md)
            self.assertNotIn("| g y g |", p10_md)
        finally:
            doc.close()

    def test_cadiz_dual_classification_anexo1_and_anexo2_selected_together(self) -> None:
        cadiz_md = PROCESSED_DATA_DIR / "convenio_cadiz.md"
        if not cadiz_md.exists():
            self.skipTest("convenio_cadiz.md no disponible en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(cadiz_md, boundaries_cache=cache)
        anexo1 = next(c for c in chunks if c.titulo_o_capitulo == "ANEXO I")
        anexo2 = next(c for c in chunks if c.titulo_o_capitulo == "ANEXO II")
        tbl25 = next(c for c in chunks if c.articulo == "TABLA SALARIAL 2025")
        tbl26 = next(c for c in chunks if c.articulo == "TABLA SALARIAL 2026")
        art7 = next(c for c in chunks if c.articulo.startswith("ART. 7º"))
        art8 = next(c for c in chunks if c.articulo.startswith("ART. 8º"))
        art14 = next(c for c in chunks if c.articulo.startswith("ART. 14º"))
        art16 = next(c for c in chunks if c.articulo.startswith("ART. 16º"))
        art20 = next(c for c in chunks if c.articulo.startswith("ART. 20º"))
        art21 = next(c for c in chunks if c.articulo.startswith("ART. 21º"))

        def _to_doc(ch: LegalChunk, rscore: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=ch.chunk_id,
                source_file=ch.source_file,
                norma_titulo=ch.norma_titulo,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                text=ch.text,
                score=rscore,
                rerank_score=rscore,
            )

        anexo1_doc = _to_doc(anexo1, 0.01)
        anexo2_doc = _to_doc(anexo2, 0.02)
        self.assertTrue(AiHorecaVectorStore._is_classification_level_table(anexo1_doc))
        self.assertTrue(AiHorecaVectorStore._is_classification_level_table(anexo2_doc))

        state_docs = [
            RetrievedDocument(
                chunk_id=f"aleh_{i}",
                source_file="aleh_vi_estatal.md",
                norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                titulo_o_capitulo="ALEH",
                articulo=f"Art. {i} ALEH",
                tipo_contenido="articulo",
                text="Clasificación profesional estatal.",
                score=0.4,
                rerank_score=0.4,
            )
            for i in range(1, 3)
        ] + [
            RetrievedDocument(
                chunk_id=f"et_{i}",
                source_file="estatuto_trabajadores_consolidado.md",
                norma_titulo="ET",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                titulo_o_capitulo="ET",
                articulo=f"Art. {i} ET",
                tipo_contenido="articulo",
                text="Normativa estatal supletoria.",
                score=0.35,
                rerank_score=0.35,
            )
            for i in range(1, 3)
        ]

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        pool = [
            _to_doc(art14, 0.90),
            _to_doc(art16, 0.85),
            _to_doc(tbl25, 0.82),
            _to_doc(tbl26, 0.80),
            _to_doc(art20, 0.78),
            _to_doc(art21, 0.76),
            _to_doc(art7, 0.74),
            _to_doc(art8, 0.72),
            anexo2_doc,
            anexo1_doc,
            *state_docs,
        ]

        with patch.object(
            AiHorecaVectorStore,
            "_select_preferred_monetary_tables",
            return_value={tbl26.chunk_id},
        ):
            sel_salary = store.rerank_and_select_by_territory(
                candidates=pool,
                query="Soy cocinero en un hotel de 4 estrellas en Jerez de la Frontera (Cádiz), ¿cuál es mi salario base mensual vigente y cuántas pagas extraordinarias me corresponden?",
                territorios=["cadiz"],
                use_cohere_rerank=False,
                role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato, Grupo Profesional II)",
            )
            ids_salary = {d.chunk_id for d in sel_salary}
            self.assertIn(tbl26.chunk_id, ids_salary)
            self.assertIn(anexo1.chunk_id, ids_salary)
            self.assertIn(anexo2.chunk_id, ids_salary)
            self.assertIn(art8.chunk_id, ids_salary)

            sel_cond = store.rerank_and_select_by_territory(
                candidates=pool,
                query="Trabajo como camarero en un restaurante de 1 tenedor en Tarifa (Cádiz). ¿Cuál es mi salario base mensual vigente, cuál es la jornada máxima anual, a partir de qué hora y con qué recargo se paga la nocturnidad, y qué recargo tienen las horas extraordinarias?",
                territorios=["cadiz"],
                use_cohere_rerank=False,
                role_context="Camarero/a (Área Funcional 3ª Restaurante, Sala, Bar y Similares, Grupo Profesional II)",
            )
            ids_cond = {d.chunk_id for d in sel_cond}
            self.assertIn(tbl26.chunk_id, ids_cond)
            self.assertIn(anexo1.chunk_id, ids_cond)
            self.assertIn(anexo2.chunk_id, ids_cond)
            self.assertIn(art20.chunk_id, ids_cond)
            self.assertIn(art7.chunk_id, ids_cond)
            self.assertIn(art21.chunk_id, ids_cond)

    def test_part1_priority_and_backfill_excludes_stale_monetary_tables(self) -> None:
        cadiz_md = PROCESSED_DATA_DIR / "convenio_cadiz.md"
        if not cadiz_md.exists():
            self.skipTest("convenio_cadiz.md no disponible en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(cadiz_md, boundaries_cache=cache)
        anexo1 = next(c for c in chunks if c.titulo_o_capitulo == "ANEXO I")
        anexo2 = next(c for c in chunks if c.titulo_o_capitulo == "ANEXO II")
        tbl25 = next(c for c in chunks if c.articulo == "TABLA SALARIAL 2025")
        tbl26 = next(c for c in chunks if c.articulo == "TABLA SALARIAL 2026")
        tbl27 = next(c for c in chunks if c.articulo == "TABLA SALARIAL 2027")
        art7 = next(c for c in chunks if c.articulo.startswith("ART. 7º"))
        art21 = next(c for c in chunks if c.articulo.startswith("ART. 21º"))
        art20_parts = [c for c in chunks if c.articulo.startswith("ART. 20º")]
        self.assertGreaterEqual(len(art20_parts), 2)
        art20_p1 = next(c for c in art20_parts if "(Parte 1/" in c.articulo)
        art20_p2 = next(c for c in art20_parts if "(Parte 2/" in c.articulo)

        def _to_doc(ch: LegalChunk, rscore: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=ch.chunk_id,
                source_file=ch.source_file,
                norma_titulo=ch.norma_titulo,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                text=ch.text,
                score=rscore,
                rerank_score=rscore,
            )

        aleh_docs = [
            RetrievedDocument(
                chunk_id=f"aleh_f_{i}",
                source_file="aleh_vi_estatal.md",
                norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                titulo_o_capitulo="ALEH",
                articulo=f"Art. {i} ALEH",
                tipo_contenido="articulo",
                text="Normativa estatal.",
                score=0.3,
                rerank_score=0.3,
            )
            for i in range(1, 3)
        ]
        et_docs = [
            RetrievedDocument(
                chunk_id=f"et_f_{i}",
                source_file="estatuto_trabajadores_consolidado.md",
                norma_titulo="ET",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                titulo_o_capitulo="ET",
                articulo=f"Art. {i} ET",
                tipo_contenido="articulo",
                text="Normativa básica estatal.",
                score=0.28,
                rerank_score=0.28,
            )
            for i in range(1, 3)
        ]

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        base_prov = [
            _to_doc(tbl27, 0.96),
            _to_doc(tbl25, 0.94),
            _to_doc(art20_p2, 0.92),  # Parte 2 con mayor score que Parte 1
            _to_doc(art7, 0.88),
            _to_doc(art21, 0.86),
            _to_doc(art20_p1, 0.70),  # Parte 1 con "1.800" horas
            _to_doc(tbl26, 0.65),
            _to_doc(anexo2, 0.50),
            _to_doc(anexo1, 0.45),
        ]
        extra_arts = [
            _to_doc(ch, 0.25)
            for ch in chunks
            if ch.tipo_contenido == "articulo"
            and ch.chunk_id not in {art20_p1.chunk_id, art20_p2.chunk_id, art7.chunk_id, art21.chunk_id}
        ][:5]
        pool_full = [*base_prov, *aleh_docs, *et_docs]
        pool_backfill = [*base_prov, *aleh_docs, *extra_arts]
        query_str = "Camarero restaurante Tarifa Cádiz salario, jornada máxima anual, nocturnidad y horas extraordinarias"

        with patch.object(
            AiHorecaVectorStore,
            "_select_preferred_monetary_tables",
            return_value={tbl26.chunk_id},
        ):
            sel_full = store.rerank_and_select_by_territory(
                candidates=pool_full,
                query=query_str,
                territorios=["cadiz"],
                use_cohere_rerank=False,
                role_context="Camarero/a (Área Funcional 3ª)",
            )
            ids_full = {d.chunk_id for d in sel_full}
            self.assertIn(art20_p1.chunk_id, ids_full)
            self.assertNotIn(art20_p2.chunk_id, ids_full)
            self.assertIn(tbl26.chunk_id, ids_full)
            self.assertNotIn(tbl25.chunk_id, ids_full)
            self.assertNotIn(tbl27.chunk_id, ids_full)

            sel_backfill = store.rerank_and_select_by_territory(
                candidates=pool_backfill,
                query=query_str,
                territorios=["cadiz"],
                use_cohere_rerank=False,
                role_context="Camarero/a (Área Funcional 3ª)",
            )
            ids_backfill = {d.chunk_id for d in sel_backfill}
            self.assertEqual(len(sel_backfill), 10)
            self.assertIn(tbl26.chunk_id, ids_backfill)
            self.assertNotIn(tbl25.chunk_id, ids_backfill)
            self.assertNotIn(tbl27.chunk_id, ids_backfill)


class TestGranadaIngestionAndRetrieval(unittest.TestCase):
    """Tests en CPU sobre la ingesta, clasificación, corrección de errores y tablas 2026-2028 de Granada."""

    def test_clock_hours_do_not_trigger_complex_table_flag(self) -> None:
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        prose = (
            "Artículo 40.- PLUS NOCTURNIDAD\n"
            "Se considera trabajo nocturno el realizado entre las 22.00 horas y las 06.00 horas.\n"
            "1) HOTELES:\n"
            "- Entre las 22,00 h y las 23,00 h., sin incremento alguno.\n"
            "- Entre las 23,00 h. y las 6,00 h., incremento del 15 % de su salario.\n"
            "- Costa del 1 de junio al 30 de septiembre entre las 0,00 h y las 6,00 h.\n"
            "2) Resto de sectores:\n"
            "- Entre las 22,00 h y las 0,00 h., sin incremento alguno.\n"
            "- Entre las 0,00 h. y las 6,00 h., incremento del 15% de su salario.\n"
        )
        page.insert_text((40, 60), prose, fontsize=10)
        self.assertFalse(_page_has_complex_table(page))
        doc.close()

    def test_granada_strict_validation_errata_level_iv_and_year_selection(self) -> None:
        base_path = PROCESSED_DATA_DIR / "convenio_granada.md"
        tablas_path = PROCESSED_DATA_DIR / "convenio_granada_tablas_2026_2028.md"
        if not base_path.exists() or not tablas_path.exists():
            self.skipTest("Convenio de Granada no disponible en data/processed/")

        base_report = validate_document(base_path, strict=True)
        tablas_report = validate_document(tablas_path, strict=True)
        self.assertTrue(base_report.passed, msg=base_report.model_dump_json(indent=2))
        self.assertEqual(base_report.error_count, 0)
        self.assertEqual(base_report.warning_count, 0)
        self.assertTrue(tablas_report.passed, msg=tablas_report.model_dump_json(indent=2))
        self.assertEqual(tablas_report.error_count, 0)
        self.assertEqual(tablas_report.warning_count, 0)

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        base_chunks = chunk_markdown_document(base_path, boundaries_cache=cache)
        cls_chunks = []
        for ch in base_chunks:
            doc_view = RetrievedDocument(
                chunk_id=ch.chunk_id,
                score=1.0,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                norma_titulo=ch.norma_titulo,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                source_file=ch.source_file,
                text=ch.text,
            )
            if AiHorecaVectorStore._is_classification_level_table(doc_view):
                cls_chunks.append(ch)
        self.assertTrue(
            any("59" in c.articulo and "Hoteles de 4 y 5 estrellas" in c.text for c in cls_chunks),
            msg=[c.articulo for c in cls_chunks],
        )

        tablas_chunks = chunk_markdown_document(tablas_path, boundaries_cache=cache)
        tablas_docs = [
            RetrievedDocument(
                chunk_id=ch.chunk_id,
                score=1.0,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                norma_titulo=ch.norma_titulo,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                source_file=ch.source_file,
                text=ch.text,
            )
            for ch in tablas_chunks
        ]

        # Verificar corrección de errores del BOP n.º 214: CAMARERA DE PISOS en NIVEL IV (no en NIVEL V)
        chunk_2026 = next(
            d for d in tablas_docs if d.tipo_contenido == "tabla_salarial" and "ANEXO I" in d.titulo_o_capitulo and "OTROS CONCEPTOS" not in d.articulo
        )
        nivel_iv_block = chunk_2026.text.split("| NIVEL IV |", 1)[1].split("### NIVEL V", 1)[0]
        nivel_v_block = chunk_2026.text.split("### NIVEL V", 1)[1]
        self.assertIn("1.737,50", nivel_iv_block)
        self.assertIn("1.489,03", nivel_iv_block)
        self.assertIn("CAMARERA DE PISOS", nivel_iv_block)
        self.assertNotIn("CAMARERA DE PISOS", nivel_v_block)

        otros_years = {
            AiHorecaVectorStore._extract_chunk_year(d)
            for d in tablas_docs
            if "OTROS CONCEPTOS RETRIBUTIVOS" in d.articulo
        }
        self.assertEqual(otros_years, {2026, 2027, 2028})

        mon_docs = [d for d in tablas_docs if d.tipo_contenido == "tabla_salarial" and AiHorecaVectorStore._is_monetary_table(d)]
        preferred_2026 = AiHorecaVectorStore._select_preferred_monetary_tables(
            mon_docs,
            [],
            reference_date=date(2026, 11, 23),
        )
        self.assertEqual(len(preferred_2026), 2)
        self.assertEqual(
            {AiHorecaVectorStore._extract_chunk_year(d) for d in mon_docs if d.chunk_id in preferred_2026},
            {2026},
        )

    def test_granada_retrieval_preserves_main_salary_table_with_aux_concepts_and_art59(self) -> None:
        base_path = PROCESSED_DATA_DIR / "convenio_granada.md"
        tablas_path = PROCESSED_DATA_DIR / "convenio_granada_tablas_2026_2028.md"
        if not base_path.exists() or not tablas_path.exists():
            self.skipTest("Convenio de Granada no disponible en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        base_chunks = chunk_markdown_document(base_path, boundaries_cache=cache)
        tablas_chunks = chunk_markdown_document(tablas_path, boundaries_cache=cache)

        def _to_doc(ch: LegalChunk, rscore: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=ch.chunk_id,
                source_file=ch.source_file,
                norma_titulo=ch.norma_titulo,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                text=ch.text,
                score=rscore,
                rerank_score=rscore,
            )

        art40 = next(c for c in base_chunks if c.articulo.startswith("Artículo 40"))
        art15 = next(c for c in base_chunks if c.articulo.startswith("Artículo 15"))
        art18 = next(c for c in base_chunks if c.articulo.startswith("Artículo 18"))
        art33 = next(c for c in base_chunks if c.articulo.startswith("Artículo 33"))
        art34 = next(c for c in base_chunks if c.articulo.startswith("Artículo 34"))
        art59 = next(c for c in base_chunks if "59" in c.articulo)
        main_2026 = next(c for c in tablas_chunks if c.tipo_contenido == "tabla_salarial" and "ANEXO I" in c.titulo_o_capitulo and "OTROS CONCEPTOS" not in c.articulo)
        otros_2026 = next(c for c in tablas_chunks if c.tipo_contenido == "tabla_salarial" and "ANEXO I" in c.titulo_o_capitulo and "OTROS CONCEPTOS" in c.articulo)
        main_2027 = next(c for c in tablas_chunks if c.tipo_contenido == "tabla_salarial" and "ANEXO II" in c.titulo_o_capitulo and "OTROS CONCEPTOS" not in c.articulo)

        # Artículo 40 con horarios 22,00 h / 23,00 h / 0,00 h / 6,00 h NO es tabla monetaria
        self.assertFalse(AiHorecaVectorStore._is_monetary_table(_to_doc(art40, 0.5)))
        self.assertTrue(AiHorecaVectorStore._is_auxiliary_concepts_table(_to_doc(otros_2026, 0.5)))
        self.assertFalse(AiHorecaVectorStore._is_auxiliary_concepts_table(_to_doc(main_2026, 0.5)))

        aleh_docs = [
            RetrievedDocument(
                chunk_id=f"aleh_gr_{i}",
                source_file="aleh_vi_estatal.md",
                norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                titulo_o_capitulo="ALEH",
                articulo=f"Art. {i} ALEH",
                tipo_contenido="articulo",
                text="Normativa estatal.",
                score=0.2,
                rerank_score=0.2,
            )
            for i in range(1, 3)
        ]
        et_docs = [
            RetrievedDocument(
                chunk_id=f"et_gr_{i}",
                source_file="estatuto_trabajadores_consolidado.md",
                norma_titulo="ET",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                titulo_o_capitulo="ET",
                articulo=f"Art. {i} ET",
                tipo_contenido="articulo",
                text="Normativa básica estatal.",
                score=0.18,
                rerank_score=0.18,
            )
            for i in range(1, 3)
        ]
        extra_arts = [
            _to_doc(c, 0.25)
            for c in base_chunks
            if c.tipo_contenido == "articulo"
            and c.chunk_id not in {art40.chunk_id, art15.chunk_id, art18.chunk_id, art33.chunk_id, art34.chunk_id, art59.chunk_id}
        ][:3]

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        # Escenario GD_37: Art. 59 y OTROS CONCEPTOS puntúan por encima de TABLAS SALARIALES 2026
        pool_37 = [
            _to_doc(art59, 0.98),
            _to_doc(otros_2026, 0.96),
            _to_doc(main_2027, 0.94),
            _to_doc(art34, 0.89),
            _to_doc(art33, 0.85),
            _to_doc(main_2026, 0.55),
            *extra_arts,
            *aleh_docs,
            *et_docs,
        ]
        with patch.object(
            AiHorecaVectorStore,
            "_select_preferred_monetary_tables",
            return_value={main_2026.chunk_id, otros_2026.chunk_id},
        ):
            sel_37 = store.rerank_and_select_by_territory(
                candidates=pool_37,
                query="Trabajo como camarera de pisos en un hotel de 4 estrellas en Granada capital. ¿Qué salario base mensual y nivel retributivo me corresponden, cuántas pagas extraordinarias tengo al año y cuánto es el plus cultural?",
                territorios=["granada"],
                use_cohere_rerank=False,
                role_context="Camarera de pisos (Área Funcional 4ª Pisos y Limpieza, Grupo Profesional II)",
            )
            ids_37 = {d.chunk_id for d in sel_37}
            self.assertIn(main_2026.chunk_id, ids_37)
            self.assertIn(otros_2026.chunk_id, ids_37)
            self.assertIn(art59.chunk_id, ids_37)
            self.assertIn(art33.chunk_id, ids_37)
            self.assertIn(art34.chunk_id, ids_37)
            self.assertNotIn(main_2027.chunk_id, ids_37)

            # Escenario GD_38: Art. 15, Art. 18, Art. 40, Art. 59 y TABLAS SALARIALES 2026
            pool_38 = [
                _to_doc(otros_2026, 0.90),
                _to_doc(art40, 0.88),
                _to_doc(art18, 0.84),
                _to_doc(art15, 0.82),
                _to_doc(main_2026, 0.62),
                _to_doc(art59, 0.45),
                *extra_arts,
                *aleh_docs,
                *et_docs,
            ]
            sel_38 = store.rerank_and_select_by_territory(
                candidates=pool_38,
                query="Soy camarero en un restaurante de 2 tenedores en Motril (Granada) en 2026. ¿Cuál es mi salario base mensual, cuál es la jornada laboral y el descanso semanal, cómo se retribuye el plus de nocturnidad si trabajo hasta las 02:00 y cómo se calculan y abonan las horas extraordinarias?",
                territorios=["granada"],
                use_cohere_rerank=False,
                role_context="Camarero/a (Área Funcional 3ª Restaurante, Sala, Bar y Similares, Grupo Profesional II)",
            )
            ids_38 = {d.chunk_id for d in sel_38}
            self.assertIn(main_2026.chunk_id, ids_38)
            self.assertIn(art59.chunk_id, ids_38)
            self.assertIn(art15.chunk_id, ids_38)
            self.assertIn(art18.chunk_id, ids_38)
            self.assertIn(art40.chunk_id, ids_38)


class TestGuipuzcoaIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para Guipúzcoa (bilingüe BOG y doble convenio subsectorial)."""

    def test_coofficial_language_filter_distinguishes_basque_from_spanish(self) -> None:
        self.assertTrue(_is_coofficial_non_spanish_text("V. ERANSKINA"))
        self.assertTrue(_is_coofficial_non_spanish_text("LEHEN EREMU FUNTZIONALA"))
        self.assertTrue(_is_coofficial_non_spanish_text("2026KO SOLDATA-TAULAK"))
        self.assertFalse(_is_coofficial_non_spanish_text("ANEXO II TABLAS SALARIALES AÑO 2026"))
        self.assertFalse(_is_coofficial_non_spanish_text("Camarero/a de pisos"))

    def test_guipuzcoa_territory_and_subsector_routing_filters(self) -> None:
        for alias in ("Donostia", "San Sebastián", "Donostia-San Sebastián", "Gipuzkoa", "Guipúzcoa"):
            self.assertEqual(_canonicalize_territory(alias), "guipuzcoa")
            self.assertEqual(_canonicalize_llm_province(alias), "guipuzcoa")

        self.assertIn("guipuzcoa", AiHorecaVectorStore.get_split_subsector_territories())
        self.assertEqual(
            AiHorecaVectorStore._extract_query_agreement_subsector(
                "Trabajo como camarera de pisos en un hotel de 4 estrellas en Donostia."
            ),
            "alojamiento",
        )
        self.assertEqual(
            AiHorecaVectorStore._extract_query_agreement_subsector(
                "Soy cocinero en un restaurante en Irún (Gipuzkoa)."
            ),
            "restauracion",
        )
        self.assertIsNone(
            AiHorecaVectorStore._extract_query_agreement_subsector(
                "¿Cuántos días de vacaciones tengo en hostelería en Gipuzkoa?"
            )
        )

        flt_aloj = AiHorecaVectorStore._build_filter(
            capa_normativa="convenio_provincial",
            provincia="guipuzcoa",
            subsector="alojamiento",
        )
        self.assertIsNotNone(flt_aloj)
        keys_vals = {
            cond.key: getattr(cond.match, "value", None)
            for cond in (flt_aloj.must or [])
        }
        self.assertEqual(keys_vals.get("provincias_aplicables"), "guipuzcoa")
        self.assertEqual(keys_vals.get("subsector"), "alojamiento")

        flt_rest = AiHorecaVectorStore._build_filter(
            capa_normativa="convenio_provincial",
            provincia="Donostia",
            subsector="restauracion",
        )
        self.assertIsNotNone(flt_rest)
        keys_vals_rest = {
            cond.key: getattr(cond.match, "value", None)
            for cond in (flt_rest.must or [])
        }
        self.assertEqual(keys_vals_rest.get("provincias_aplicables"), "guipuzcoa")
        self.assertEqual(keys_vals_rest.get("subsector"), "restauracion")

    def test_guipuzcoa_strict_validation_and_chunk_metadata(self) -> None:
        files_expected = [
            (
                "convenio_guipuzcoa_alojamientos.md",
                "alojamiento",
                "Convenio Colectivo de Alojamientos de Guipúzcoa",
            ),
            (
                "convenio_guipuzcoa_alojamientos_tablas_2026.md",
                "alojamiento",
                "Convenio Colectivo de Alojamientos de Guipúzcoa",
            ),
            (
                "convenio_guipuzcoa_restauracion.md",
                "restauracion",
                "Convenio Colectivo de Empresas de Restauración de Guipúzcoa",
            ),
            (
                "convenio_guipuzcoa_restauracion_tablas_2026.md",
                "restauracion",
                "Convenio Colectivo de Empresas de Restauración de Guipúzcoa",
            ),
        ]
        if not all((PROCESSED_DATA_DIR / fn).exists() for fn, _, _ in files_expected):
            self.skipTest("Convenios de Guipúzcoa no disponibles en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        for fname, expected_sub, expected_title in files_expected:
            report = validate_document(PROCESSED_DATA_DIR / fname, strict=True)
            self.assertTrue(report.passed, msg=f"{fname} falló validación estricta: {report.issues}")
            self.assertEqual(report.error_count, 0, msg=f"{fname} tiene errores: {report.issues}")
            self.assertEqual(report.warning_count, 0, msg=f"{fname} tiene warnings: {report.issues}")

            chunks = chunk_markdown_document(PROCESSED_DATA_DIR / fname, boundaries_cache=cache)
            self.assertGreater(len(chunks), 0)
            self.assertTrue(all(c.territorio == "guipuzcoa" for c in chunks))
            self.assertTrue(all(c.subsector == expected_sub for c in chunks))
            self.assertTrue(all(c.norma_titulo == expected_title for c in chunks))

        aloj_t_chunks = chunk_markdown_document(
            PROCESSED_DATA_DIR / "convenio_guipuzcoa_alojamientos_tablas_2026.md",
            boundaries_cache=cache,
        )
        for ch in aloj_t_chunks:
            if ch.tipo_contenido == "tabla_salarial":
                self.assertIn("2026", ch.titulo_o_capitulo)

        rest_t_chunks = chunk_markdown_document(
            PROCESSED_DATA_DIR / "convenio_guipuzcoa_restauracion_tablas_2026.md",
            boundaries_cache=cache,
        )
        for ch in rest_t_chunks:
            if ch.tipo_contenido == "tabla_salarial":
                self.assertIn("2026", ch.titulo_o_capitulo)

    def test_guipuzcoa_retrieval_selection_for_alojamientos_and_restauracion(self) -> None:
        required_files = [
            "convenio_guipuzcoa_alojamientos.md",
            "convenio_guipuzcoa_alojamientos_tablas_2026.md",
            "convenio_guipuzcoa_restauracion.md",
            "convenio_guipuzcoa_restauracion_tablas_2026.md",
        ]
        if not all((PROCESSED_DATA_DIR / fn).exists() for fn in required_files):
            self.skipTest("Convenios de Guipúzcoa no disponibles en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        aloj_base = chunk_markdown_document(PROCESSED_DATA_DIR / "convenio_guipuzcoa_alojamientos.md", boundaries_cache=cache)
        aloj_2026 = chunk_markdown_document(PROCESSED_DATA_DIR / "convenio_guipuzcoa_alojamientos_tablas_2026.md", boundaries_cache=cache)
        rest_base = chunk_markdown_document(PROCESSED_DATA_DIR / "convenio_guipuzcoa_restauracion.md", boundaries_cache=cache)
        rest_2026 = chunk_markdown_document(PROCESSED_DATA_DIR / "convenio_guipuzcoa_restauracion_tablas_2026.md", boundaries_cache=cache)

        def _to_doc(ch: LegalChunk, rscore: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=ch.chunk_id,
                source_file=ch.source_file,
                norma_titulo=ch.norma_titulo,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                subsector=ch.subsector,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                text=ch.text,
                score=rscore,
                rerank_score=rscore,
            )

        aleh_docs = [
            RetrievedDocument(
                chunk_id=f"aleh_gi_{i}",
                source_file="aleh_vi_estatal.md",
                norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                titulo_o_capitulo="ALEH",
                articulo=f"Art. {i} ALEH",
                tipo_contenido="articulo",
                text="Normativa estatal.",
                score=0.2,
                rerank_score=0.2,
            )
            for i in range(1, 3)
        ]
        et_docs = [
            RetrievedDocument(
                chunk_id=f"et_gi_{i}",
                source_file="estatuto_trabajadores_consolidado.md",
                norma_titulo="ET",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                titulo_o_capitulo="ET",
                articulo=f"Art. {i} ET",
                tipo_contenido="articulo",
                text="Normativa básica estatal.",
                score=0.18,
                rerank_score=0.18,
            )
            for i in range(1, 3)
        ]

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)

        # Escenario GD_39 (Alojamientos)
        aloj_anexo1 = next(c for c in aloj_base if c.articulo.startswith("ANEXO I (Parte 1"))
        aloj_art7 = next(c for c in aloj_base if c.articulo.startswith("Artículo 7"))
        aloj_art13 = next(c for c in aloj_base if c.articulo.startswith("Artículo 13") and "1.705" in c.text)
        aloj_art18 = next(c for c in aloj_base if c.articulo.startswith("Artículo 18"))
        aloj_main_2026 = next(c for c in aloj_2026 if c.titulo_o_capitulo == "ANEXO II | 2026")
        aloj_anexo6_2026 = next(c for c in aloj_2026 if c.titulo_o_capitulo == "ANEXO VI | 2026")
        self.assertTrue(AiHorecaVectorStore._is_auxiliary_concepts_table(_to_doc(aloj_anexo6_2026, 0.98)))
        self.assertFalse(AiHorecaVectorStore._is_auxiliary_concepts_table(_to_doc(aloj_main_2026, 0.60)))
        aloj_extra = [
            _to_doc(c, 0.25)
            for c in aloj_base
            if c.tipo_contenido == "articulo"
            and c.chunk_id not in {aloj_art7.chunk_id, aloj_art13.chunk_id, aloj_art18.chunk_id}
        ][:3]
        pool_39 = [
            _to_doc(aloj_anexo6_2026, 0.98),
            _to_doc(aloj_anexo1, 0.96),
            _to_doc(aloj_art7, 0.90),
            _to_doc(aloj_art13, 0.89),
            _to_doc(aloj_art18, 0.88),
            _to_doc(aloj_main_2026, 0.60),
            *aloj_extra,
            *aleh_docs,
            *et_docs,
        ]
        sel_39 = store.rerank_and_select_by_territory(
            candidates=pool_39,
            query="Trabajo como camarera de pisos en un hotel de 4 estrellas en Donostia - San Sebastián (Guipúzcoa). ¿Qué nivel salarial, salario mensual y anual me corresponden en 2026, cuál es mi jornada anual ordinaria, cuántas pagas extraordinarias tengo y cómo se retribuye la nocturnidad?",
            territorios=["guipuzcoa"],
            use_cohere_rerank=False,
            role_context="Camarera de pisos (Área Funcional 4ª)",
        )
        ids_39 = {d.chunk_id for d in sel_39}
        self.assertIn(aloj_anexo1.chunk_id, ids_39)
        self.assertIn(aloj_main_2026.chunk_id, ids_39)
        self.assertIn(aloj_art7.chunk_id, ids_39)
        self.assertIn(aloj_art13.chunk_id, ids_39)
        self.assertIn(aloj_art18.chunk_id, ids_39)

        # Escenario GD_40 (Restauración)
        rest_anexo2 = next(c for c in rest_base if c.articulo.startswith("ANEXO II (Parte 1"))
        rest_art14 = next(c for c in rest_base if c.articulo.startswith("Artículo 14"))
        rest_art18 = next(c for c in rest_base if c.articulo.startswith("Artículo 18"))
        rest_art28 = next(c for c in rest_base if c.articulo.startswith("Artículo 28") and "1.723" in c.text)
        rest_main_2026 = next(c for c in rest_2026 if "ANEXO III" in c.titulo_o_capitulo)
        rest_anexo5_2026 = next(c for c in rest_2026 if "ANEXO V" in c.titulo_o_capitulo)
        rest_extra = [
            _to_doc(c, 0.25)
            for c in rest_base
            if c.tipo_contenido == "articulo"
            and c.chunk_id not in {rest_art14.chunk_id, rest_art18.chunk_id, rest_art28.chunk_id}
        ][:2]
        pool_40 = [
            _to_doc(rest_anexo2, 0.96),
            _to_doc(rest_main_2026, 0.95),
            _to_doc(rest_anexo5_2026, 0.93),
            _to_doc(rest_art14, 0.90),
            _to_doc(rest_art18, 0.89),
            _to_doc(rest_art28, 0.88),
            *rest_extra,
            *aleh_docs,
            *et_docs,
        ]
        sel_40 = store.rerank_and_select_by_territory(
            candidates=pool_40,
            query="Soy cocinero en un restaurante en Irún (Gipuzkoa). ¿Qué nivel salarial y salario base mensual y anual me corresponden en 2026, cuál es la jornada anual ordinaria, cómo se regulan las pagas extraordinarias y cuánto es el plus de nocturnidad?",
            territorios=["guipuzcoa"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina)",
        )
        ids_40 = {d.chunk_id for d in sel_40}
        self.assertIn(rest_anexo2.chunk_id, ids_40)
        self.assertIn(rest_main_2026.chunk_id, ids_40)
        self.assertIn(rest_anexo5_2026.chunk_id, ids_40)
        self.assertIn(rest_art14.chunk_id, ids_40)
        self.assertIn(rest_art18.chunk_id, ids_40)
        self.assertIn(rest_art28.chunk_id, ids_40)


class TestAlavaIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el Convenio Colectivo de Hostelería de Álava (BOTHA n.º 20/2026)."""

    def test_alava_territory_aliases_and_pretty_label(self) -> None:
        aliases = (
            "Álava",
            "alava",
            "Araba",
            "Araba/Álava",
            "Araba / Álava",
            "Álava/Araba",
            "Vitoria-Gasteiz",
            "Vitoria",
            "Gasteiz",
            "Llodio",
            "Laudio",
            "Amurrio",
        )
        for alias in aliases:
            self.assertEqual(_canonicalize_territory(alias), "alava")
            self.assertEqual(_canonicalize_llm_province(alias), "alava")
        self.assertEqual(_pretty_territory_label("alava"), "Álava")

    def test_alava_strict_validation_and_2025_vs_2026_table_selection(self) -> None:
        md_path = PROCESSED_DATA_DIR / "convenio_alava.md"
        if not md_path.exists():
            self.skipTest("Convenio de Álava no disponible en data/processed/")

        report = validate_document(md_path, strict=True)
        self.assertTrue(report.passed, msg=f"convenio_alava.md falló validación estricta: {report.issues}")
        self.assertEqual(report.error_count, 0, msg=f"Errores en convenio_alava.md: {report.issues}")
        self.assertEqual(report.warning_count, 0, msg=f"Warnings en convenio_alava.md: {report.issues}")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(md_path, boundaries_cache=cache)
        self.assertGreater(len(chunks), 0)
        self.assertTrue(all(c.territorio == "alava" for c in chunks))
        self.assertTrue(all(c.subsector == "general" for c in chunks))

        t_2025 = next(c for c in chunks if "1 de diciembre de 2025" in c.articulo)
        t_2026 = next(c for c in chunks if "Tabla salarial año 2026" in c.articulo)
        self.assertNotEqual(t_2025.chunk_id, t_2026.chunk_id)

        def _to_doc(ch: LegalChunk) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=ch.chunk_id,
                source_file=ch.source_file,
                norma_titulo=ch.norma_titulo,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                subsector=ch.subsector,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                text=ch.text,
                score=0.8,
                rerank_score=0.8,
            )

        d25 = _to_doc(t_2025)
        d26 = _to_doc(t_2026)
        self.assertEqual(AiHorecaVectorStore._extract_chunk_year(d25), 2025)
        self.assertEqual(AiHorecaVectorStore._extract_chunk_year(d26), 2026)
        preferred = AiHorecaVectorStore._select_preferred_monetary_tables(
            [d25, d26],
            [],
            reference_date=date(2026, 11, 24),
        )
        self.assertEqual(preferred, {d26.chunk_id})

    def test_alava_retrieval_selection_gd41_and_gd42(self) -> None:
        md_path = PROCESSED_DATA_DIR / "convenio_alava.md"
        if not md_path.exists():
            self.skipTest("Convenio de Álava no disponible en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(md_path, boundaries_cache=cache)

        def _to_doc(ch: LegalChunk, rscore: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=ch.chunk_id,
                source_file=ch.source_file,
                norma_titulo=ch.norma_titulo,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                subsector=ch.subsector,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                text=ch.text,
                score=rscore,
                rerank_score=rscore,
            )

        aleh_docs = [
            RetrievedDocument(
                chunk_id=f"aleh_vi_{i}",
                source_file="aleh_vi_estatal.md",
                norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                titulo_o_capitulo="ALEH",
                articulo=f"Art. {i} ALEH",
                tipo_contenido="articulo",
                text="Normativa estatal.",
                score=0.2,
                rerank_score=0.2,
            )
            for i in range(1, 3)
        ]
        et_docs = [
            RetrievedDocument(
                chunk_id=f"et_vi_{i}",
                source_file="estatuto_trabajadores_consolidado.md",
                norma_titulo="ET",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                titulo_o_capitulo="ET",
                articulo=f"Art. {i} ET",
                tipo_contenido="articulo",
                text="Normativa básica estatal.",
                score=0.18,
                rerank_score=0.18,
            )
            for i in range(1, 3)
        ]

        anexo2 = next(c for c in chunks if c.articulo == "Anexo II (Parte 2/4)")
        anexo2_part3 = next(c for c in chunks if c.articulo == "Anexo II (Parte 3/4)")
        t_2025 = next(c for c in chunks if "1 de diciembre de 2025" in c.articulo)
        t_2026 = next(c for c in chunks if "Tabla salarial año 2026" in c.articulo)
        art6 = next(c for c in chunks if c.articulo.startswith("Artículo 6º"))
        art8 = next(c for c in chunks if c.articulo.startswith("Artículo 8º"))
        art11 = next(c for c in chunks if c.articulo.startswith("Artículo 11º"))
        art14 = next(c for c in chunks if c.articulo.startswith("Artículo 14º"))
        art15 = next(c for c in chunks if c.articulo.startswith("Artículo 15º"))
        art16 = next(c for c in chunks if c.articulo.startswith("Artículo 16º"))
        art17 = next(c for c in chunks if c.articulo.startswith("Artículo 17º"))
        art18 = next(c for c in chunks if c.articulo.startswith("Artículo 18."))
        extra = [
            _to_doc(c, 0.22)
            for c in chunks
            if c.tipo_contenido == "articulo"
            and c.chunk_id
            not in {
                art6.chunk_id,
                art8.chunk_id,
                art11.chunk_id,
                art14.chunk_id,
                art15.chunk_id,
                art16.chunk_id,
                art17.chunk_id,
                art18.chunk_id,
            }
        ][:2]

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)

        self.assertTrue(store._matches_primary_role_stem(_to_doc(anexo2, 0.5), ["camarer"]))
        self.assertFalse(store._matches_primary_role_stem(_to_doc(anexo2_part3, 0.5), ["camarer"]))
        self.assertTrue(store._matches_primary_role_stem(_to_doc(anexo2_part3, 0.5), ["camarer", "pis"]))

        # Escenario GD_41: art11 y art6 con score superior a art8 para validar rescate por descanso semanal
        pool_41 = [
            _to_doc(t_2025, 0.99),
            _to_doc(art11, 0.98),
            _to_doc(anexo2, 0.96),
            _to_doc(art18, 0.90),
            _to_doc(art17, 0.88),
            _to_doc(art6, 0.85),
            _to_doc(t_2026, 0.65),
            _to_doc(art8, 0.60),
            *extra,
            *aleh_docs,
            *et_docs,
        ]
        sel_41 = store.rerank_and_select_by_territory(
            candidates=pool_41,
            query="Trabajo como cocinero en un hotel de 4 estrellas en Vitoria-Gasteiz (Álava). ¿Cuál es mi nivel salarial, salario base, complemento en especie y bruto mensual en 2026, cuántas pagas extraordinarias tengo, cuánto es el Bonus 31 de octubre y cuántos días de descanso semanal me corresponden?",
            territorios=["alava"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina, Grupo Profesional II)",
        )
        ids_41 = {d.chunk_id for d in sel_41}
        self.assertIn(anexo2.chunk_id, ids_41)
        self.assertIn(t_2026.chunk_id, ids_41)
        self.assertNotIn(t_2025.chunk_id, ids_41)
        self.assertIn(art8.chunk_id, ids_41)
        self.assertIn(art17.chunk_id, ids_41)
        self.assertIn(art18.chunk_id, ids_41)

        # Escenario GD_42: anexo2_part3 con score superior a anexo2 para validar prioridad de puesto principal
        pool_42 = [
            _to_doc(t_2025, 0.995),
            _to_doc(anexo2_part3, 0.99),
            _to_doc(art6, 0.92),
            _to_doc(art14, 0.90),
            _to_doc(art15, 0.89),
            _to_doc(art16, 0.87),
            _to_doc(anexo2, 0.70),
            _to_doc(t_2026, 0.65),
            *extra,
            *aleh_docs,
            *et_docs,
        ]
        sel_42 = store.rerank_and_select_by_territory(
            candidates=pool_42,
            query="Soy camarero en un restaurante en Llodio (Araba) en 2026. ¿Qué nivel salarial y salario base mensual me corresponden, cuál es la jornada laboral anual, cómo se retribuye la nocturnidad si trabajo hasta las 02:00, cuánto vale cada hora extraordinaria y cuál es el plus de domingos y festivos?",
            territorios=["alava"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Grupo Profesional II)",
        )
        ids_42 = {d.chunk_id for d in sel_42}
        self.assertIn(anexo2.chunk_id, ids_42)
        self.assertNotIn(anexo2_part3.chunk_id, ids_42)
        self.assertIn(t_2026.chunk_id, ids_42)
        self.assertNotIn(t_2025.chunk_id, ids_42)
        self.assertIn(art6.chunk_id, ids_42)
        self.assertIn(art14.chunk_id, ids_42)
        self.assertIn(art15.chunk_id, ids_42)
        self.assertIn(art16.chunk_id, ids_42)


class TestACorunaIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el Convenio Colectivo de Hostelería de A Coruña (BOP n.º 209 y 216/2026)."""

    def test_a_coruna_territory_aliases_and_pretty_label(self) -> None:
        aliases = (
            "A Coruña",
            "a coruna",
            "La Coruña",
            "Coruña",
            "Santiago de Compostela",
            "Santiago",
            "Compostela",
            "Ferrol",
            "Narón",
            "Carballo",
            "Oleiros",
            "Arteixo",
            "Culleredo",
            "Ribeira",
        )
        for alias in aliases:
            self.assertEqual(_canonicalize_territory(alias), "a_coruna")
            self.assertEqual(_canonicalize_llm_province(alias), "a_coruna")
        self.assertEqual(_pretty_territory_label("a_coruna"), "A Coruña")

    def test_a_coruna_strict_validation_and_coofficial_matching(self) -> None:
        base_md = PROCESSED_DATA_DIR / "convenio_a_coruna.md"
        par_md = PROCESSED_DATA_DIR / "convenio_a_coruna_paritaria_2026.md"
        if not base_md.exists() or not par_md.exists():
            self.skipTest("Convenio de A Coruña no disponible en data/processed/")

        for path in (base_md, par_md):
            report = validate_document(path, strict=True)
            self.assertTrue(report.passed, msg=f"{path.name} falló validación estricta: {report.issues}")
            self.assertEqual(report.error_count, 0, msg=f"Errores en {path.name}: {report.issues}")
            self.assertEqual(report.warning_count, 0, msg=f"Warnings en {path.name}: {report.issues}")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        chunks_base = chunk_markdown_document(base_md, boundaries_cache=cache)
        chunks_par = chunk_markdown_document(par_md, boundaries_cache=cache)
        self.assertEqual(len(chunks_base), 86)
        self.assertEqual(len(chunks_par), 2)
        self.assertTrue(all(c.territorio == "a_coruna" for c in chunks_base + chunks_par))
        self.assertTrue(all(c.subsector == "general" for c in chunks_base + chunks_par))

        def _to_doc(ch: LegalChunk) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=ch.chunk_id,
                source_file=ch.source_file,
                norma_titulo=ch.norma_titulo,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                subsector=ch.subsector,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                text=ch.text,
                score=0.8,
                rerank_score=0.8,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        s1_m_p1 = _to_doc(next(c for c in chunks_base if "SALARIO BASE MENSUAL 2026 - SECCIÓN 1ª" in c.articulo and "(Parte 1/2)" in c.articulo))
        s1_m_p2 = _to_doc(next(c for c in chunks_base if "SALARIO BASE MENSUAL 2026 - SECCIÓN 1ª" in c.articulo and "(Parte 2/2)" in c.articulo))
        s3_m = _to_doc(next(c for c in chunks_base if "SALARIO BASE MENSUAL 2026 - SECCIÓN 3ª" in c.articulo))
        s3_he = _to_doc(next(c for c in chunks_base if "HORAS EXTRAS 2026 - SECCIÓN 3ª" in c.articulo))

        self.assertEqual(store._extract_chunk_year(s1_m_p1), 2026)
        self.assertTrue(store._is_monetary_table(s1_m_p1))
        self.assertFalse(store._is_auxiliary_concepts_table(s1_m_p1))
        self.assertTrue(store._is_auxiliary_concepts_table(s3_he))

        self.assertTrue(store._matches_primary_role_stem(s1_m_p1, ["cociner"]))
        self.assertFalse(store._matches_primary_role_stem(s1_m_p2, ["cociner"]))
        self.assertTrue(store._matches_primary_role_stem(s3_m, ["camarer"]))

    def test_a_coruna_retrieval_selection_gd43_and_gd44(self) -> None:
        base_md = PROCESSED_DATA_DIR / "convenio_a_coruna.md"
        par_md = PROCESSED_DATA_DIR / "convenio_a_coruna_paritaria_2026.md"
        if not base_md.exists() or not par_md.exists():
            self.skipTest("Convenio de A Coruña no disponible en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        chunks_base = chunk_markdown_document(base_md, boundaries_cache=cache)
        chunks_par = chunk_markdown_document(par_md, boundaries_cache=cache)

        def _to_doc(ch: LegalChunk, rscore: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=ch.chunk_id,
                source_file=ch.source_file,
                norma_titulo=ch.norma_titulo,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                subsector=ch.subsector,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                text=ch.text,
                score=rscore,
                rerank_score=rscore,
            )

        aleh_docs = [
            RetrievedDocument(
                chunk_id=f"aleh_cor_{i}",
                source_file="aleh_vi_estatal.md",
                norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                titulo_o_capitulo="ALEH",
                articulo=f"Art. {i} ALEH",
                tipo_contenido="articulo",
                text="Normativa estatal.",
                score=0.2,
                rerank_score=0.2,
            )
            for i in range(1, 3)
        ]
        et_docs = [
            RetrievedDocument(
                chunk_id=f"et_cor_{i}",
                source_file="estatuto_trabajadores_consolidado.md",
                norma_titulo="ET",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                titulo_o_capitulo="ET",
                articulo=f"Art. {i} ET",
                tipo_contenido="articulo",
                text="Normativa básica estatal.",
                score=0.18,
                rerank_score=0.18,
            )
            for i in range(1, 3)
        ]

        s1_m_p1 = next(c for c in chunks_base if "SALARIO BASE MENSUAL 2026 - SECCIÓN 1ª" in c.articulo and "(Parte 1/2)" in c.articulo)
        s1_m_p2 = next(c for c in chunks_base if "SALARIO BASE MENSUAL 2026 - SECCIÓN 1ª" in c.articulo and "(Parte 2/2)" in c.articulo)
        s1_a_p1 = next(c for c in chunks_base if "SALARIO BASE ANUAL 2026 - SECCIÓN 1ª" in c.articulo and "(Parte 1/2)" in c.articulo)
        s1_he_p1 = next(c for c in chunks_base if "HORAS EXTRAS 2026 - SECCIÓN 1ª" in c.articulo and "(Parte 1/2)" in c.articulo)
        s3_m = next(c for c in chunks_base if "SALARIO BASE MENSUAL 2026 - SECCIÓN 3ª" in c.articulo)
        s3_he = next(c for c in chunks_base if "HORAS EXTRAS 2026 - SECCIÓN 3ª" in c.articulo)

        art6 = next(c for c in chunks_base if c.articulo.startswith("Artigo 6.-"))
        art6_bis = next(c for c in chunks_base if c.articulo.startswith("Artigo 6 bis"))
        art9 = next(c for c in chunks_base if c.articulo.startswith("Artigo 9.-"))
        art11 = next(c for c in chunks_base if c.articulo.startswith("Artigo 11.-"))
        art14 = next(c for c in chunks_base if c.articulo.startswith("Artigo 14.-"))
        paritaria = next(c for c in chunks_par if c.tipo_contenido == "articulo")
        extra = [
            _to_doc(c, 0.25)
            for c in chunks_base
            if c.tipo_contenido == "articulo"
            and c.chunk_id not in {art6.chunk_id, art6_bis.chunk_id, art9.chunk_id, art11.chunk_id, art14.chunk_id}
        ][:3]

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)

        # Escenario GD_43: Cocinero hotel 4* en Santiago (debe elegir SECCIÓN 1ª Parte 1/2 mensual y anual sobre Parte 2/2, HORAS EXTRAS o SECCIÓN 3ª)
        pool_43 = [
            _to_doc(s1_he_p1, 0.99),
            _to_doc(s1_m_p2, 0.98),
            _to_doc(s3_m, 0.95),
            _to_doc(art6, 0.92),
            _to_doc(art6_bis, 0.90),
            _to_doc(paritaria, 0.88),
            _to_doc(art9, 0.72),
            _to_doc(s1_m_p1, 0.65),
            _to_doc(s1_a_p1, 0.60),
            *extra,
            *aleh_docs,
            *et_docs,
        ]
        sel_43 = store.rerank_and_select_by_territory(
            candidates=pool_43,
            query="Trabajo como cocinero en un hotel de 4 estrellas en Santiago de Compostela (A Coruña). ¿Qué salario base mensual y anual me corresponden en 2026, cuántas pagas extraordinarias tengo al año, cuánto es el plus de transporte y cómo aplica la paga única de 500 € del 2025?",
            territorios=["a_coruna"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina, Grupo Profesional II)",
        )
        ids_43 = {d.chunk_id for d in sel_43}
        self.assertIn(s1_m_p1.chunk_id, ids_43)
        self.assertIn(s1_a_p1.chunk_id, ids_43)
        self.assertNotIn(s1_he_p1.chunk_id, ids_43)
        self.assertNotIn(s1_m_p2.chunk_id, ids_43)
        self.assertIn(art6.chunk_id, ids_43)
        self.assertIn(art6_bis.chunk_id, ids_43)
        self.assertIn(art9.chunk_id, ids_43)

        # Escenario GD_44: Camarero restaurante 2ª en Ferrol con jornada, nocturnidad y horas extra (debe elegir SALARIO BASE MENSUAL SECCIÓN 3ª + HORAS EXTRAS SECCIÓN 3ª)
        pool_44 = [
            _to_doc(s1_m_p2, 0.99),
            _to_doc(s1_he_p1, 0.98),
            _to_doc(art11, 0.91),
            _to_doc(art14, 0.89),
            _to_doc(s3_m, 0.70),
            _to_doc(s3_he, 0.65),
            *extra,
            *aleh_docs,
            *et_docs,
        ]
        sel_44 = store.rerank_and_select_by_territory(
            candidates=pool_44,
            query="Soy camarero en un restaurante de categoría segunda en Ferrol (A Coruña) en 2026. ¿Cuál es mi salario base mensual, cuál es la jornada anual ordinaria y descanso semanal, cómo se retribuye la nocturnidad entre las 22:00 y las 02:00 y cuánto vale cada hora extraordinaria?",
            territorios=["a_coruna"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Grupo Profesional II)",
        )
        ids_44 = {d.chunk_id for d in sel_44}
        self.assertIn(s3_m.chunk_id, ids_44)
        self.assertIn(s3_he.chunk_id, ids_44)
        self.assertNotIn(s1_m_p2.chunk_id, ids_44)
        self.assertNotIn(s1_he_p1.chunk_id, ids_44)
        self.assertIn(art11.chunk_id, ids_44)
        self.assertIn(art14.chunk_id, ids_44)


class TestPontevedraIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Pontevedra (BOPPO 209/2025, 100% CPU)."""

    def test_pontevedra_territory_aliases_and_pretty_label(self) -> None:
        aliases = (
            "Pontevedra",
            "Vigo",
            "Vilagarcía de Arousa",
            "Sanxenxo",
            "Redondela",
            "Cangas",
            "Marín",
            "O Porriño",
            "Lalín",
            "Baiona",
            "Tui",
        )
        for alias in aliases:
            self.assertEqual(_canonicalize_territory(alias), "pontevedra")
            self.assertEqual(_canonicalize_llm_province(alias), "pontevedra")
        self.assertEqual(_pretty_territory_label("pontevedra"), "Pontevedra")

    def test_pontevedra_strict_validation_and_cpu_table_extraction(self) -> None:
        pontevedra_md = PROCESSED_DATA_DIR / "convenio_pontevedra.md"
        if not pontevedra_md.exists():
            self.skipTest("Convenio de Pontevedra no disponible en data/processed/")

        report = validate_document(pontevedra_md, strict=True)
        self.assertTrue(report.passed, msg=f"convenio_pontevedra.md falló validación estricta: {report.issues}")
        self.assertEqual(report.error_count, 0, msg=f"Errores: {report.issues}")
        self.assertEqual(report.warning_count, 0, msg=f"Warnings: {report.issues}")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(pontevedra_md, boundaries_cache=cache)
        self.assertEqual(len(chunks), 63)
        self.assertTrue(all(c.territorio == "pontevedra" for c in chunks))
        self.assertTrue(all(c.subsector == "general" for c in chunks))

        raw_md = pontevedra_md.read_text(encoding="utf-8")
        self.assertNotIn("Deputación de Pontevedra", raw_md)
        self.assertNotIn("sede.depo.gal", raw_md)
        self.assertIn("| Plus Manutención | 38,74 | 38,74 |", raw_md)
        self.assertIn("| Jefe/a de Recepción | 2 | 2 | 3 |", raw_md)
        self.assertIn("| Antiguo Nivel 6 ⇨ Complemento personal | 35,69€ | 37,11€ |", raw_md)

        def _to_doc(ch: LegalChunk) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=ch.chunk_id,
                source_file=ch.source_file,
                norma_titulo=ch.norma_titulo,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                subsector=ch.subsector,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                text=ch.text,
                score=0.8,
                rerank_score=0.8,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        niveles_tbl = _to_doc(next(c for c in chunks if "2.- Niveles y salario base" in c.articulo))
        pluses_tbl = _to_doc(next(c for c in chunks if "Pluses para los años" in c.articulo))
        art42_tbl = _to_doc(next(c for c in chunks if c.articulo.startswith("Art. 42.")))
        desc_est = _to_doc(next(c for c in chunks if "1.- Descripción de establecimientos" in c.articulo))
        cat_p1 = _to_doc(
            next(c for c in chunks if "CATEGORÍAS ACUERDO LABORAL" in c.articulo and "Cocinero/a" in c.text)
        )

        self.assertEqual(store._extract_chunk_year(niveles_tbl), 2025)
        self.assertTrue(store._is_monetary_table(niveles_tbl))
        self.assertFalse(store._is_auxiliary_concepts_table(niveles_tbl))
        self.assertTrue(store._is_auxiliary_concepts_table(pluses_tbl))
        self.assertTrue(store._is_auxiliary_concepts_table(art42_tbl))
        self.assertTrue(store._is_classification_level_table(desc_est))
        self.assertTrue(store._is_classification_level_table(cat_p1))
        self.assertTrue(store._matches_primary_role_stem(cat_p1, ["cociner"]))

    def test_pontevedra_retrieval_selection_gd45_and_gd46(self) -> None:
        pontevedra_md = PROCESSED_DATA_DIR / "convenio_pontevedra.md"
        if not pontevedra_md.exists():
            self.skipTest("Convenio de Pontevedra no disponible en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(pontevedra_md, boundaries_cache=cache)

        def _to_doc(ch: LegalChunk, rscore: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=ch.chunk_id,
                source_file=ch.source_file,
                norma_titulo=ch.norma_titulo,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                subsector=ch.subsector,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                text=ch.text,
                score=rscore,
                rerank_score=rscore,
            )

        aleh_docs = [
            RetrievedDocument(
                chunk_id=f"aleh_pon_{i}",
                source_file="aleh_vi_estatal.md",
                norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                titulo_o_capitulo="ALEH",
                articulo=f"Art. {i} ALEH",
                tipo_contenido="articulo",
                text="Normativa estatal.",
                score=0.2,
                rerank_score=0.2,
            )
            for i in range(1, 3)
        ]
        et_docs = [
            RetrievedDocument(
                chunk_id=f"et_pon_{i}",
                source_file="estatuto_trabajadores_consolidado.md",
                norma_titulo="ET",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                titulo_o_capitulo="ET",
                articulo=f"Art. {i} ET",
                tipo_contenido="articulo",
                text="Normativa básica estatal.",
                score=0.18,
                rerank_score=0.18,
            )
            for i in range(1, 3)
        ]

        niveles_tbl = next(c for c in chunks if "2.- Niveles y salario base" in c.articulo)
        pluses_tbl = next(c for c in chunks if "Pluses para los años" in c.articulo)
        art42_tbl = next(c for c in chunks if c.articulo.startswith("Art. 42."))
        desc_est = next(c for c in chunks if "1.- Descripción de establecimientos" in c.articulo)
        cat_cocinero = next(
            c for c in chunks if "CATEGORÍAS ACUERDO LABORAL" in c.articulo and "Cocinero/a" in c.text
        )
        cat_camarero = next(
            c for c in chunks if "CATEGORÍAS ACUERDO LABORAL" in c.articulo and "Camarero/a (" in c.text
        )
        art14 = next(c for c in chunks if c.articulo.startswith("Art. 14º"))
        art31 = next(c for c in chunks if c.articulo.startswith("Art. 31º"))
        art32 = next(c for c in chunks if c.articulo.startswith("Art. 32º"))
        art36 = next(c for c in chunks if c.articulo.startswith("Art. 36º"))
        extra = [
            _to_doc(c, 0.25)
            for c in chunks
            if c.tipo_contenido == "articulo"
            and c.chunk_id not in {art14.chunk_id, art31.chunk_id, art32.chunk_id, art36.chunk_id}
        ][:3]

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)

        # Escenario GD_45: debe elegir 2.- Niveles y salario base sobre Art. 42, más Pluses, Cocinero/a, Descripción establecimientos y Art. 31º
        pool_45 = [
            _to_doc(art42_tbl, 0.99),
            _to_doc(pluses_tbl, 0.95),
            _to_doc(art31, 0.92),
            _to_doc(desc_est, 0.78),
            _to_doc(cat_cocinero, 0.72),
            _to_doc(niveles_tbl, 0.65),
            *extra,
            *aleh_docs,
            *et_docs,
        ]
        sel_45 = store.rerank_and_select_by_territory(
            candidates=pool_45,
            query="Trabajo como cocinero en un hotel de 4 estrellas en Vigo (Pontevedra). ¿Qué salario base mensual y anual me corresponden en 2026 según las tablas vigentes en ultraactividad, cuántas pagas extraordinarias tengo al año y cuánto es el plus de manutención?",
            territorios=["pontevedra"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina, Grupo Profesional II)",
        )
        ids_45 = {d.chunk_id for d in sel_45}
        self.assertIn(niveles_tbl.chunk_id, ids_45)
        self.assertIn(pluses_tbl.chunk_id, ids_45)
        self.assertIn(cat_cocinero.chunk_id, ids_45)
        self.assertIn(desc_est.chunk_id, ids_45)
        self.assertIn(art31.chunk_id, ids_45)
        self.assertNotIn(art42_tbl.chunk_id, ids_45)

        # Escenario GD_46: debe elegir 2.- Niveles y salario base, Camarero/a, Descripción establecimientos y Art. 14º/32º/36º sin robar slots por pluses de manutención
        pool_46 = [
            _to_doc(art42_tbl, 0.99),
            _to_doc(pluses_tbl, 0.97),
            _to_doc(art14, 0.91),
            _to_doc(art32, 0.90),
            _to_doc(art36, 0.89),
            _to_doc(desc_est, 0.75),
            _to_doc(cat_camarero, 0.70),
            _to_doc(niveles_tbl, 0.65),
            *extra,
            *aleh_docs,
            *et_docs,
        ]
        sel_46 = store.rerank_and_select_by_territory(
            candidates=pool_46,
            query="Soy camarero en un restaurante de 2 tenedores en Sanxenxo (Pontevedra) en 2026. ¿Cuál es mi salario base mensual y anual, cuál es la jornada anual máxima, cómo se retribuye la nocturnidad si trabajo hasta las 02:00 y cuánto se cobra por plus de transporte?",
            territorios=["pontevedra"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Grupo Profesional II)",
        )
        ids_46 = {d.chunk_id for d in sel_46}
        self.assertIn(niveles_tbl.chunk_id, ids_46)
        self.assertIn(cat_camarero.chunk_id, ids_46)
        self.assertIn(desc_est.chunk_id, ids_46)
        self.assertIn(art14.chunk_id, ids_46)
        self.assertIn(art32.chunk_id, ids_46)
        self.assertIn(art36.chunk_id, ids_46)
        self.assertNotIn(art42_tbl.chunk_id, ids_46)
        self.assertNotIn(pluses_tbl.chunk_id, ids_46)


class TestAsturiasIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo del Principado de Asturias (BOPA 55/2023 + 44/2026)."""

    def test_asturias_territory_aliases_and_pretty_label(self) -> None:
        aliases = (
            "Asturias",
            "Principado de Asturias",
            "Oviedo",
            "Gijón",
            "Xixón",
            "Avilés",
            "Siero",
            "Pola de Siero",
            "Langreo",
            "La Felguera",
            "Mieres",
            "Llanes",
            "Cangas de Onís",
            "Cangas del Narcea",
            "Ribadesella",
            "Navia",
            "Villaviciosa",
            "Cudillero",
        )
        for alias in aliases:
            self.assertEqual(_canonicalize_territory(alias), "asturias")
            self.assertEqual(_canonicalize_llm_province(alias), "asturias")
        self.assertEqual(_pretty_territory_label("asturias"), "Asturias")

    def test_asturias_strict_validation_and_cpu_table_extraction(self) -> None:
        ast_base = PROCESSED_DATA_DIR / "convenio_asturias.md"
        ast_2026 = PROCESSED_DATA_DIR / "convenio_asturias_tablas_2026.md"
        if not ast_base.exists() or not ast_2026.exists():
            self.skipTest("Convenio de Asturias no disponible en data/processed/")

        for md_path in (ast_base, ast_2026):
            report = validate_document(md_path, strict=True)
            self.assertTrue(report.passed, msg=f"{md_path.name} falló validación estricta: {report.issues}")
            self.assertEqual(report.error_count, 0, msg=f"Errores en {md_path.name}: {report.issues}")
            self.assertEqual(report.warning_count, 0, msg=f"Warnings en {md_path.name}: {report.issues}")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        base_chunks = chunk_markdown_document(ast_base, boundaries_cache=cache)
        chunks_2026 = chunk_markdown_document(ast_2026, boundaries_cache=cache)
        self.assertEqual(len(base_chunks), 94)
        self.assertEqual(len(chunks_2026), 4)
        self.assertTrue(all(c.territorio == "asturias" and c.subsector == "general" for c in base_chunks + chunks_2026))

        raw_base = ast_base.read_text(encoding="utf-8")
        raw_2026 = ast_2026.read_text(encoding="utf-8")
        for blob in (raw_base, raw_2026):
            self.assertNotIn("BOLETÍN OFICIAL DEL PRINCIPADO DE ASTURIAS", blob)
            self.assertNotIn("\u019f", blob)
            self.assertNotIn("\u01a1", blob)
            self.assertNotIn("\u0372", blob)
            self.assertNotIn("\uf0de", blob)
            self.assertNotIn("\x03", blob)
        self.assertNotIn("1,257,36", raw_2026)

        # Tablas empalmadas sin cabecera en Anexo I y en Tablas 2026
        self.assertIn("| CONSERJE | 5 | 6 | 7 | 8 |", raw_base)
        self.assertIn("| AUXILIAR DE RECEPCION | 9 | 10 |", raw_base)
        self.assertIn("| AYUDANTE CAMARERO | 8 |", raw_base)
        self.assertIn("| AUXILIAR DE COLECTIVIDADES | 8 |", raw_base)
        self.assertIn("| I | 1.484,33.-€ |", raw_2026)
        self.assertIn("| V | 1.335,80.-€ |", raw_2026)
        self.assertIn("| VII | 1.257,36.-€ |", raw_2026)
        self.assertIn("| XI | 1.136,32.-€ |", raw_2026)
        self.assertIn("| Economato | 18,19.-€ |", raw_2026)
        self.assertIn("| Santa Marta | 1.136,32.-€ |", raw_2026)
        self.assertIn("| VII | 34,88€ | 51,39€ | 67,91€ |", raw_2026)

        def _to_doc(ch: LegalChunk) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=ch.chunk_id,
                source_file=ch.source_file,
                norma_titulo=ch.norma_titulo,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                subsector=ch.subsector,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                text=ch.text,
                score=0.8,
                rerank_score=0.8,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        sal_2026 = _to_doc(next(c for c in chunks_2026 if "tablas salariales" in c.articulo.lower() and c.tipo_contenido == "tabla_salarial"))
        noc_2026 = _to_doc(next(c for c in chunks_2026 if "TABLA NOCTURNIDAD 2026" in c.articulo))
        hoteles_cls = _to_doc(next(c for c in base_chunks if "HOTELES" in c.articulo and c.tipo_contenido == "tabla_salarial"))
        rest_cls = _to_doc(next(c for c in base_chunks if "RESTAURANTES Y CASAS DE COMIDAS" in c.articulo))

        self.assertEqual(store._extract_chunk_year(sal_2026), 2026)
        self.assertEqual(store._extract_chunk_year(noc_2026), 2026)
        self.assertTrue(store._is_monetary_table(sal_2026))
        self.assertFalse(store._is_auxiliary_concepts_table(sal_2026))
        self.assertTrue(store._is_auxiliary_concepts_table(noc_2026))
        self.assertTrue(store._doc_matches_establishment_subsector(hoteles_cls, "hospedaje"))
        self.assertFalse(store._doc_matches_establishment_subsector(hoteles_cls, "restauracion"))
        self.assertTrue(store._doc_matches_establishment_subsector(rest_cls, "restauracion"))

    def test_asturias_retrieval_selection_gd47_and_gd48(self) -> None:
        ast_base = PROCESSED_DATA_DIR / "convenio_asturias.md"
        ast_2026 = PROCESSED_DATA_DIR / "convenio_asturias_tablas_2026.md"
        if not ast_base.exists() or not ast_2026.exists():
            self.skipTest("Convenio de Asturias no disponible en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        base_chunks = chunk_markdown_document(ast_base, boundaries_cache=cache)
        chunks_2026 = chunk_markdown_document(ast_2026, boundaries_cache=cache)

        def _to_doc(ch: LegalChunk, rscore: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=ch.chunk_id,
                source_file=ch.source_file,
                norma_titulo=ch.norma_titulo,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                subsector=ch.subsector,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                text=ch.text,
                score=rscore,
                rerank_score=rscore,
            )

        aleh_docs = [
            RetrievedDocument(
                chunk_id=f"aleh_ast_{i}",
                source_file="aleh_vi_estatal.md",
                norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                titulo_o_capitulo="ALEH",
                articulo=f"Art. {i} ALEH",
                tipo_contenido="articulo",
                text="Normativa estatal.",
                score=0.2,
                rerank_score=0.2,
            )
            for i in range(1, 3)
        ]
        et_docs = [
            RetrievedDocument(
                chunk_id=f"et_ast_{i}",
                source_file="estatuto_trabajadores_consolidado.md",
                norma_titulo="ET",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                titulo_o_capitulo="ET",
                articulo=f"Art. {i} ET",
                tipo_contenido="articulo",
                text="Normativa básica estatal.",
                score=0.18,
                rerank_score=0.18,
            )
            for i in range(1, 3)
        ]

        sal_2026 = next(c for c in chunks_2026 if "tablas salariales" in c.articulo.lower() and c.tipo_contenido == "tabla_salarial")
        noc_2026 = next(c for c in chunks_2026 if "TABLA NOCTURNIDAD 2026" in c.articulo)
        noc_2026_intro = next(c for c in chunks_2026 if "Actualización tabla nocturnidad" in c.articulo and c.tipo_contenido == "articulo")
        sal_2023 = next(c for c in base_chunks if "TABLA SALARIAL DE 2023" in c.articulo)
        noc_2023 = next(c for c in base_chunks if c.articulo == "TABLA NOCTURNIDAD")
        hoteles_cls = next(c for c in base_chunks if "HOTELES" in c.articulo and "Parte 1/2" in c.articulo)
        rest_cls = next(c for c in base_chunks if c.articulo == "RESTAURANTES Y CASAS DE COMIDAS")
        art13 = next(c for c in base_chunks if c.articulo.startswith("Artículo 13"))
        art20 = next(c for c in base_chunks if c.articulo.startswith("Artículo 20"))
        art22 = next(c for c in base_chunks if c.articulo.startswith("Artículo 22"))
        art23 = next(c for c in base_chunks if c.articulo.startswith("Artículo 23"))
        art30 = next(c for c in base_chunks if c.articulo.startswith("Artículo 30"))
        art36 = next(c for c in base_chunks if c.articulo.startswith("Artículo 36"))
        art37_p1 = next(c for c in base_chunks if c.articulo.startswith("Artículo 37") and "Parte 1/2" in c.articulo)
        extra = [
            _to_doc(c, 0.25)
            for c in base_chunks
            if c.tipo_contenido == "articulo"
            and c.chunk_id not in {art13.chunk_id, art20.chunk_id, art22.chunk_id, art23.chunk_id, art30.chunk_id, art36.chunk_id, art37_p1.chunk_id}
        ][:3]

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)

        # Escenario GD_47: prioriza Tablas 2026 + Hoteles sobre Tablas 2023 + Restaurantes y recupera Arts. 23, 30, 36
        pool_47 = [
            _to_doc(sal_2023, 0.99),
            _to_doc(noc_2026, 0.96),
            _to_doc(rest_cls, 0.95),
            _to_doc(art30, 0.92),
            _to_doc(art23, 0.90),
            _to_doc(art36, 0.88),
            _to_doc(hoteles_cls, 0.72),
            _to_doc(sal_2026, 0.68),
            *extra,
            *aleh_docs,
            *et_docs,
        ]
        sel_47 = store.rerank_and_select_by_territory(
            candidates=pool_47,
            query="Trabajo como cocinero en un hotel de 4 estrellas en Gijón (Asturias). ¿Cuál es mi salario base mensual en 2026, cuántas pagas extraordinarias tengo al año y cuánto corresponde por la de Santa Marta, qué cuantía tiene la ayuda de economato y cuál es mi descanso semanal mínimo?",
            territorios=["asturias"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina, Grupo Profesional II)",
        )
        ids_47 = {d.chunk_id for d in sel_47}
        self.assertIn(sal_2026.chunk_id, ids_47)
        self.assertIn(hoteles_cls.chunk_id, ids_47)
        self.assertIn(art30.chunk_id, ids_47)
        self.assertIn(art23.chunk_id, ids_47)
        self.assertIn(art36.chunk_id, ids_47)
        self.assertNotIn(sal_2023.chunk_id, ids_47)
        self.assertNotIn(noc_2026.chunk_id, ids_47)

        # Escenario GD_48: prioriza Tablas 2026 + Restaurantes + Nocturnidad 2026 + Art. 20 (no Art. 13) + Art. 22 + Art. 37
        pool_48 = [
            _to_doc(sal_2023, 0.99),
            _to_doc(noc_2023, 0.98),
            _to_doc(hoteles_cls, 0.97),
            _to_doc(art13, 0.96),
            _to_doc(noc_2026_intro, 0.95),
            _to_doc(art20, 0.91),
            _to_doc(art22, 0.90),
            _to_doc(art37_p1, 0.89),
            _to_doc(rest_cls, 0.72),
            _to_doc(noc_2026, 0.70),
            _to_doc(sal_2026, 0.65),
            *extra,
            *aleh_docs,
            *et_docs,
        ]
        sel_48 = store.rerank_and_select_by_territory(
            candidates=pool_48,
            query="Soy camarero en un restaurante de 2 tenedores en Oviedo (Asturias) en 2026. ¿Cuál es mi salario base mensual, cuál es la jornada anual máxima, cómo se retribuyen las horas extraordinarias y cuánto cobraría de plus de nocturnidad si realizo 25 horas nocturnas al mes?",
            territorios=["asturias"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Grupo Profesional II)",
        )
        ids_48 = {d.chunk_id for d in sel_48}
        self.assertIn(sal_2026.chunk_id, ids_48)
        self.assertIn(noc_2026.chunk_id, ids_48)
        self.assertIn(rest_cls.chunk_id, ids_48)
        self.assertIn(art20.chunk_id, ids_48)
        self.assertIn(art22.chunk_id, ids_48)
        self.assertIn(art37_p1.chunk_id, ids_48)
        self.assertNotIn(sal_2023.chunk_id, ids_48)
        self.assertNotIn(noc_2023.chunk_id, ids_48)
        self.assertNotIn(hoteles_cls.chunk_id, ids_48)
        self.assertNotIn(art13.chunk_id, ids_48)
        self.assertNotIn(noc_2026_intro.chunk_id, ids_48)


class TestCantabriaIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Cantabria (BOC 173/2026)."""

    def test_cantabria_territory_aliases_and_pretty_label(self) -> None:
        aliases = (
            "Cantabria",
            "Comunidad Autónoma de Cantabria",
            "Santander",
            "Torrelavega",
            "Castro Urdiales",
            "Castro-Urdiales",
            "Camargo",
            "Maliaño",
            "Piélagos",
            "El Astillero",
            "Laredo",
            "Santoña",
            "Los Corrales de Buelna",
            "Santa Cruz de Bezana",
            "Reinosa",
            "Suances",
            "Colindres",
            "Cabezón de la Sal",
            "Santillana del Mar",
            "San Vicente de la Barquera",
            "Comillas",
            "Potes",
            "Noja",
            "Ampuero",
        )
        for alias in aliases:
            self.assertEqual(_canonicalize_territory(alias), "cantabria")
            self.assertEqual(_canonicalize_llm_province(alias), "cantabria")
        self.assertEqual(_pretty_territory_label("cantabria"), "Cantabria")

    def test_cantabria_strict_validation_and_cpu_table_extraction(self) -> None:
        cant_md = PROCESSED_DATA_DIR / "convenio_cantabria.md"
        if not cant_md.exists():
            self.skipTest("Convenio de Cantabria no disponible en data/processed/")

        report = validate_document(cant_md, strict=True)
        self.assertTrue(report.passed, msg=f"convenio_cantabria.md falló validación estricta: {report.issues}")
        self.assertEqual(report.error_count, 0, msg=f"Errores en convenio_cantabria.md: {report.issues}")
        self.assertEqual(report.warning_count, 0, msg=f"Warnings en convenio_cantabria.md: {report.issues}")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(cant_md, boundaries_cache=cache)
        self.assertEqual(len(chunks), 92)
        self.assertTrue(all(c.territorio == "cantabria" and c.subsector == "general" for c in chunks))

        raw_txt = cant_md.read_text(encoding="utf-8")
        self.assertNotIn("boc.cantabria.es", raw_txt.lower())
        self.assertNotIn("CVE-2026-6643", raw_txt)
        self.assertNotIn("|  | PROFESIONAL | MES |  |", raw_txt)
        self.assertNotIn("23,750,10", raw_txt)

        # Verificación de expansión de rowspan vertical, cabeceras limpias y años 2026-2029
        for yr in (2026, 2027, 2028, 2029):
            self.assertIn(f"### TABLA SALARIAL {yr}", raw_txt)
        self.assertEqual(raw_txt.count("| GRUPO | CATEGORÍA PROFESIONAL | SALARIO MES | SALARIO ANUAL (15 PAGAS) |"), 4)
        self.assertEqual(raw_txt.count("| Antigüedad 3 | 10 AÑOS | + 10 % | + 10 % |"), 4)
        self.assertIn("| II | COCINERO | 1.323,06 € | 19.845,90 € |", raw_txt)
        self.assertIn("| II | CAMARERO | 1.270,03 € | 19050,45 € |", raw_txt)
        self.assertIn("| III | CAMARERO PISOS | 1.214,51 € | 18.217,65 € |", raw_txt)
        self.assertIn("| II | COCINERO | 1.375,98 € | 20.639,70 € |", raw_txt)
        self.assertIn("| II | COCINERO | 1.424,14 € | 21.362,10 € |", raw_txt)
        self.assertIn("| II | COCINERO | 1.473,98 € | 22.109,70 € |", raw_txt)

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        table_chunks = [c for c in chunks if c.tipo_contenido == "tabla_salarial"]
        self.assertEqual(len(table_chunks), 4)
        extracted_years = [
            store._extract_chunk_year(
                RetrievedDocument(
                    chunk_id=c.chunk_id,
                    source_file=c.source_file,
                    norma_titulo=c.norma_titulo,
                    capa_normativa=c.capa_normativa,
                    territorio=c.territorio,
                    subsector=c.subsector,
                    titulo_o_capitulo=c.titulo_o_capitulo,
                    articulo=c.articulo,
                    tipo_contenido=c.tipo_contenido,
                    text=c.text,
                    score=0.8,
                    rerank_score=0.8,
                )
            )
            for c in table_chunks
        ]
        self.assertEqual(extracted_years, [2026, 2027, 2028, 2029])

    def test_cantabria_retrieval_selection_gd49_and_gd50(self) -> None:
        cant_md = PROCESSED_DATA_DIR / "convenio_cantabria.md"
        if not cant_md.exists():
            self.skipTest("Convenio de Cantabria no disponible en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(cant_md, boundaries_cache=cache)

        def _to_doc(ch: LegalChunk, rscore: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=ch.chunk_id,
                source_file=ch.source_file,
                norma_titulo=ch.norma_titulo,
                capa_normativa=ch.capa_normativa,
                territorio=ch.territorio,
                subsector=ch.subsector,
                titulo_o_capitulo=ch.titulo_o_capitulo,
                articulo=ch.articulo,
                tipo_contenido=ch.tipo_contenido,
                text=ch.text,
                score=rscore,
                rerank_score=rscore,
            )

        aleh_docs = [
            RetrievedDocument(
                chunk_id=f"aleh_cant_{i}",
                source_file="aleh_vi_estatal.md",
                norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                titulo_o_capitulo="ALEH",
                articulo=f"Art. {i} ALEH",
                tipo_contenido="articulo",
                text="Normativa estatal.",
                score=0.2,
                rerank_score=0.2,
            )
            for i in range(1, 3)
        ]
        et_docs = [
            RetrievedDocument(
                chunk_id=f"et_cant_{i}",
                source_file="estatuto_trabajadores_consolidado.md",
                norma_titulo="ET",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                titulo_o_capitulo="ET",
                articulo=f"Art. {i} ET",
                tipo_contenido="articulo",
                text="Normativa básica estatal.",
                score=0.18,
                rerank_score=0.18,
            )
            for i in range(1, 3)
        ]

        t2026 = next(c for c in chunks if c.articulo == "TABLA SALARIAL 2026")
        t2027 = next(c for c in chunks if c.articulo == "TABLA SALARIAL 2027")
        t2028 = next(c for c in chunks if c.articulo == "TABLA SALARIAL 2028")
        t2029 = next(c for c in chunks if c.articulo == "TABLA SALARIAL 2029")
        art20 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 20."))
        art24 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 24."))
        art27 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 27."))
        art37 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 37."))
        art40 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 40."))
        art42 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 42."))
        art43 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 43."))
        art44 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 44."))
        art46 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 46.") and "Parte 1/2" in c.articulo)
        da5 = next(c for c in chunks if "DISPOSICION ADICIONAL QUINTA" in c.articulo)

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)

        # Escenario GD_49: prioriza Tabla 2026 sobre 2027-2029 y retiene Arts. 40, 43 y 46
        pool_49 = [
            _to_doc(t2029, 0.99),
            _to_doc(t2028, 0.98),
            _to_doc(t2027, 0.97),
            _to_doc(art37, 0.95),
            _to_doc(da5, 0.94),
            _to_doc(art40, 0.85),
            _to_doc(art46, 0.84),
            _to_doc(art43, 0.78),
            _to_doc(t2026, 0.65),
            *aleh_docs,
            *et_docs,
        ]
        sel_49 = store.rerank_and_select_by_territory(
            candidates=pool_49,
            query="Trabajo como cocinero en un hotel de 4 estrellas en Santander (Cantabria) en 2026. ¿Cuál es mi salario base mensual y anual en 2026, cuántas pagas extraordinarias tengo al año y en qué meses se abonan, qué cuantía mensual tiene el complemento por manutención y cuánto es el plus compensatorio de formación?",
            territorios=["cantabria"],
            use_cohere_rerank=False,
            role_context="Cocinero (Grupo II, Área Funcional 2ª Cocina)",
        )
        ids_49 = {d.chunk_id for d in sel_49}
        self.assertIn(t2026.chunk_id, ids_49)
        self.assertNotIn(t2027.chunk_id, ids_49)
        self.assertNotIn(t2028.chunk_id, ids_49)
        self.assertNotIn(t2029.chunk_id, ids_49)
        self.assertIn(art40.chunk_id, ids_49)
        self.assertIn(art43.chunk_id, ids_49)
        self.assertIn(art46.chunk_id, ids_49)

        # Escenario GD_50: prioriza Tabla 2026 sobre 2027-2029 y retiene Arts. 20, 24, 27, 42 y 44
        pool_50 = [
            _to_doc(t2029, 0.99),
            _to_doc(t2028, 0.98),
            _to_doc(t2027, 0.97),
            _to_doc(da5, 0.94),
            _to_doc(art20, 0.91),
            _to_doc(art27, 0.90),
            _to_doc(art44, 0.89),
            _to_doc(art42, 0.88),
            _to_doc(art24, 0.85),
            _to_doc(t2026, 0.65),
            *aleh_docs,
            *et_docs,
        ]
        sel_50 = store.rerank_and_select_by_territory(
            candidates=pool_50,
            query="Soy camarero en un restaurante en Torrelavega (Cantabria) en 2026. ¿Cuál es mi salario base mensual y anual, cuál es la jornada laboral anual máxima y el descanso semanal mínimo, cuántos días de vacaciones me corresponden, cómo se retribuye el complemento por nocturnidad y qué recargo mínimo tienen las horas extraordinarias?",
            territorios=["cantabria"],
            use_cohere_rerank=False,
            role_context="Camarero (Grupo II, Área Funcional 3ª Restaurante)",
        )
        ids_50 = {d.chunk_id for d in sel_50}
        self.assertIn(t2026.chunk_id, ids_50)
        self.assertNotIn(t2027.chunk_id, ids_50)
        self.assertNotIn(t2028.chunk_id, ids_50)
        self.assertNotIn(t2029.chunk_id, ids_50)
        self.assertIn(art20.chunk_id, ids_50)
        self.assertIn(art24.chunk_id, ids_50)
        self.assertIn(art27.chunk_id, ids_50)
        self.assertIn(art42.chunk_id, ids_50)
        self.assertIn(art44.chunk_id, ids_50)


class TestZaragozaIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio de Hostelería de Zaragoza (BOPZ 84/2024 + 255/2026)."""

    def test_zaragoza_territory_aliases_and_pretty_label(self) -> None:
        aliases = (
            "Zaragoza",
            "Calatayud",
            "Utebo",
            "Ejea de los Caballeros",
            "Tarazona",
            "Caspe",
            "Cuarte de Huerva",
            "Zuera",
            "Alagón",
            "La Almunia",
            "Daroca",
            "Cariñena",
            "Borja",
            "Alhama de Aragón",
            "Nuévalos",
        )
        for alias in aliases:
            self.assertEqual(_canonicalize_territory(alias), "zaragoza", msg=alias)
            self.assertEqual(_canonicalize_llm_province(alias), "zaragoza", msg=alias)
        self.assertEqual(_pretty_territory_label("zaragoza"), "Zaragoza")

    @staticmethod
    def _to_doc(ch: LegalChunk, rscore: float = 0.8) -> RetrievedDocument:
        return RetrievedDocument(
            chunk_id=ch.chunk_id,
            source_file=ch.source_file,
            norma_titulo=ch.norma_titulo,
            capa_normativa=ch.capa_normativa,
            territorio=ch.territorio,
            subsector=ch.subsector,
            titulo_o_capitulo=ch.titulo_o_capitulo,
            articulo=ch.articulo,
            tipo_contenido=ch.tipo_contenido,
            text=ch.text,
            score=rscore,
            rerank_score=rscore,
        )

    def test_zaragoza_strict_validation_and_cpu_table_extraction(self) -> None:
        zgz_base = PROCESSED_DATA_DIR / "convenio_zaragoza.md"
        zgz_2026 = PROCESSED_DATA_DIR / "convenio_zaragoza_tablas_2026.md"
        if not zgz_base.exists() or not zgz_2026.exists():
            self.skipTest("Convenio de Zaragoza no disponible en data/processed/")

        for md_path in (zgz_base, zgz_2026):
            report = validate_document(md_path, strict=True)
            self.assertTrue(report.passed, msg=f"{md_path.name} falló validación estricta: {report.issues}")
            self.assertEqual(report.error_count, 0, msg=f"Errores en {md_path.name}: {report.issues}")
            self.assertEqual(report.warning_count, 0, msg=f"Warnings en {md_path.name}: {report.issues}")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        base_chunks = chunk_markdown_document(zgz_base, boundaries_cache=cache)
        chunks_2026 = chunk_markdown_document(zgz_2026, boundaries_cache=cache)
        self.assertEqual(len(base_chunks), 81)
        self.assertEqual(len(chunks_2026), 6)
        self.assertTrue(all(c.territorio == "zaragoza" for c in base_chunks + chunks_2026))

        raw_base = zgz_base.read_text(encoding="utf-8")
        raw_2026 = zgz_2026.read_text(encoding="utf-8")
        for blob in (raw_base, raw_2026):
            self.assertNotIn("\xad", blob)
            self.assertNotIn("Núm. 84", blob)
            self.assertNotIn("Núm. 255", blob)
            self.assertNotIn("-----------", blob)
            self.assertNotIn("| Categoría / Puesto | Categoría 1 |", blob)
        self.assertIn("| —Cocinero/a | Segunda | II |", raw_base)
        self.assertIn("| —Camarero/a | Tercera | II |", raw_base)
        self.assertIn("Hostelería", raw_base)
        self.assertEqual(raw_2026.count("| Concepto / Nivel | MENSUAL | ANUAL |"), 5)
        self.assertIn("| Nivel II | 1.396,09 € | 22.361,47 € |", raw_2026)
        self.assertIn("| Nivel II | 1.352,14 € | 21.718,88 € |", raw_2026)
        self.assertIn("| Transporte | 104,53 euros/mes |", raw_2026)
        self.assertIn("| Mantenimiento ropa | 26,07 euros/mes |", raw_2026)
        self.assertIn("1.359,07 euros", raw_2026)
        self.assertIn("12,80 euros", raw_2026)
        self.assertIn("| Plus de festivos | 25,00 euros |", raw_2026)

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        tables_2026 = [self._to_doc(c) for c in chunks_2026 if c.tipo_contenido == "tabla_salarial"]
        self.assertEqual(len(tables_2026), 4)
        self.assertTrue(all(store._extract_chunk_year(d) == 2026 for d in tables_2026))

        grupo_ii = next(d for d in tables_2026 if d.articulo.startswith("Grupo II de actividad"))
        grupo_iv = next(d for d in tables_2026 if d.articulo.startswith("Grupo de actividad IV"))
        pluses = next(d for d in tables_2026 if d.articulo.startswith("Pluses"))
        self.assertTrue(store._is_auxiliary_concepts_table(pluses))
        self.assertFalse(store._is_auxiliary_concepts_table(grupo_ii))

        self.assertEqual(
            store._extract_query_establishment_tier("camarero en un restaurante de 2 tenedores"),
            ("tenedores", 2),
        )
        self.assertEqual(
            store._extract_query_establishment_tier("cocinero en un hotel de 4 estrellas"),
            ("estrellas", 4),
        )
        self.assertTrue(store._doc_matches_establishment_tier(grupo_iv, "tenedores", 2))
        self.assertFalse(store._doc_matches_establishment_tier(grupo_ii, "tenedores", 2))
        self.assertTrue(store._doc_matches_establishment_tier(grupo_ii, "estrellas", 4))
        self.assertFalse(store._doc_matches_establishment_tier(grupo_iv, "estrellas", 4))
        self.assertTrue(store._doc_matches_establishment_subsector(grupo_iv, "restauracion"))

    def test_zaragoza_retrieval_selection_gd51_and_gd52(self) -> None:
        zgz_base = PROCESSED_DATA_DIR / "convenio_zaragoza.md"
        zgz_2026 = PROCESSED_DATA_DIR / "convenio_zaragoza_tablas_2026.md"
        if not zgz_base.exists() or not zgz_2026.exists():
            self.skipTest("Convenio de Zaragoza no disponible en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        base_chunks = chunk_markdown_document(zgz_base, boundaries_cache=cache)
        chunks_2026 = chunk_markdown_document(zgz_2026, boundaries_cache=cache)

        aleh_docs = [
            RetrievedDocument(
                chunk_id=f"aleh_zgz_{i}",
                source_file="aleh_vi_estatal.md",
                norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                titulo_o_capitulo="ALEH",
                articulo=f"Art. {i} ALEH",
                tipo_contenido="articulo",
                text="Normativa estatal.",
                score=0.2,
                rerank_score=0.2,
            )
            for i in range(1, 3)
        ]
        et_docs = [
            RetrievedDocument(
                chunk_id=f"et_zgz_{i}",
                source_file="estatuto_trabajadores_consolidado.md",
                norma_titulo="ET",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                titulo_o_capitulo="ET",
                articulo=f"Art. {i} ET",
                tipo_contenido="articulo",
                text="Normativa básica estatal.",
                score=0.18,
                rerank_score=0.18,
            )
            for i in range(1, 3)
        ]

        def _art(prefix: str) -> LegalChunk:
            return next(c for c in base_chunks if c.articulo.startswith(prefix))

        tbl_grupo_i = next(c for c in chunks_2026 if c.articulo.startswith("Tablas salariales en euros"))
        tbl_grupo_ii = next(c for c in chunks_2026 if c.articulo.startswith("Grupo II de actividad"))
        tbl_grupo_iv = next(c for c in chunks_2026 if c.articulo.startswith("Grupo de actividad IV"))
        tbl_pluses = next(c for c in chunks_2026 if c.articulo.startswith("Pluses"))
        anexo_p1 = next(c for c in base_chunks if c.articulo == "ANEXO I (Parte 1/2)")
        art26, art27, art28, art30 = (
            _art("Art. 26."),
            _art("Art. 27."),
            _art("Art. 28."),
            _art("Art. 30. Vacaciones y festivos. (Parte 1/2)"),
        )
        art45, art46, art49, art50 = _art("Art. 45."), _art("Art. 46."), _art("Art. 49."), _art("Art. 50.")

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)

        # Escenario GD_51: hotel 4* -> Grupo II (no Grupo IV de 3 estrellas) + Pluses + Anexo I + Arts. 45 y 49
        pool_51 = [
            self._to_doc(tbl_grupo_iv, 0.99),
            self._to_doc(tbl_grupo_ii, 0.95),
            self._to_doc(tbl_grupo_i, 0.90),
            self._to_doc(art45, 0.88),
            self._to_doc(art49, 0.86),
            self._to_doc(anexo_p1, 0.70),
            self._to_doc(tbl_pluses, 0.60),
            *aleh_docs,
            *et_docs,
        ]
        sel_51 = store.rerank_and_select_by_territory(
            candidates=pool_51,
            query="Trabajo como cocinero en un hotel de 4 estrellas en Zaragoza en 2026. ¿Cuál es mi nivel retributivo, salario base mensual y salario anual en 2026, cuántas pagas extraordinarias me corresponden (incluyendo la paga de octubre) y cuánto cobro al mes por plus de transporte y mantenimiento de ropa?",
            territorios=["zaragoza"],
            use_cohere_rerank=False,
            role_context="Cocinero (Grupo profesional II, Área funcional Segunda)",
        )
        ids_51 = {d.chunk_id for d in sel_51}
        self.assertIn(tbl_grupo_ii.chunk_id, ids_51)
        self.assertNotIn(tbl_grupo_iv.chunk_id, ids_51)
        self.assertIn(tbl_pluses.chunk_id, ids_51)
        self.assertIn(anexo_p1.chunk_id, ids_51)
        self.assertIn(art45.chunk_id, ids_51)
        self.assertIn(art49.chunk_id, ids_51)

        # Escenario GD_52: restaurante 2 tenedores -> Grupo IV (no Grupo II) + Pluses + Anexo I + Arts. 26/28/30/46/50 + ALEH + ET
        pool_52 = [
            self._to_doc(tbl_grupo_ii, 0.99),
            self._to_doc(tbl_grupo_i, 0.97),
            self._to_doc(art27, 0.94),
            self._to_doc(art26, 0.93),
            self._to_doc(art28, 0.91),
            self._to_doc(art30, 0.89),
            self._to_doc(art46, 0.87),
            self._to_doc(art50, 0.85),
            self._to_doc(tbl_grupo_iv, 0.70),
            self._to_doc(tbl_pluses, 0.65),
            self._to_doc(anexo_p1, 0.60),
            *aleh_docs,
            *et_docs,
        ]
        sel_52 = store.rerank_and_select_by_territory(
            candidates=pool_52,
            query="Soy camarero en un restaurante de 2 tenedores en Calatayud (Zaragoza) en 2026. ¿Cuál es mi salario base mensual y anual, cuál es la jornada anual máxima y descanso semanal mínimo, cuántos días de vacaciones tengo, cómo se retribuyen la nocturnidad y las horas extraordinarias, y qué plus corresponde por trabajar en domingos y festivos?",
            territorios=["zaragoza"],
            use_cohere_rerank=False,
            role_context="Camarero (Grupo profesional II, Área funcional Tercera)",
        )
        ids_52 = {d.chunk_id for d in sel_52}
        self.assertIn(tbl_grupo_iv.chunk_id, ids_52)
        self.assertNotIn(tbl_grupo_ii.chunk_id, ids_52)
        self.assertIn(tbl_pluses.chunk_id, ids_52)
        self.assertIn(anexo_p1.chunk_id, ids_52)
        for art in (art26, art28, art30, art46, art50):
            self.assertIn(art.chunk_id, ids_52, msg=art.articulo)
        self.assertTrue(any(d.capa_normativa == "aleh_estatal" for d in sel_52))
        self.assertTrue(any(d.capa_normativa == "estatuto_trabajadores" for d in sel_52))


class TestNavarraIngestionAndRetrieval(unittest.TestCase):
    """Pruebas unitarias deterministas en CPU para Navarra (BON 211/2023 + Res. 159C/2026)."""

    @staticmethod
    def _to_doc(chunk: LegalChunk, score: float = 0.85) -> RetrievedDocument:
        return RetrievedDocument(
            chunk_id=chunk.chunk_id,
            source_file=chunk.source_file,
            norma_titulo=chunk.norma_titulo,
            capa_normativa=chunk.capa_normativa,
            territorio=chunk.territorio,
            titulo_o_capitulo=chunk.titulo_o_capitulo,
            articulo=chunk.articulo,
            tipo_contenido=chunk.tipo_contenido,
            text=chunk.text,
            score=score,
            rerank_score=score,
        )

    def test_navarra_aliases_and_chunking_are_clean_and_non_ambiguous(self) -> None:
        for raw_loc in (
            "Navarra",
            "Comunidad Foral de Navarra",
            "Nafarroa",
            "Pamplona",
            "Iruña",
            "Tudela",
            "Barañáin",
            "Estella-Lizarra",
            "Tafalla",
            "Burlada",
            "Valle de Egüés",
            "Alsasua",
        ):
            self.assertEqual(_canonicalize_territory(raw_loc), "navarra", msg=raw_loc)
            self.assertEqual(_canonicalize_llm_province(raw_loc), "navarra", msg=raw_loc)

        # Topónimo compartido entre varias provincias: nunca debe forzarse a Navarra
        self.assertNotEqual(_canonicalize_territory("Villafranca"), "navarra")
        self.assertNotEqual(_canonicalize_llm_province("Villafranca"), "navarra")

        nav_base = PROCESSED_DATA_DIR / "convenio_navarra.md"
        nav_2025 = PROCESSED_DATA_DIR / "convenio_navarra_tablas_2025.md"
        if not nav_base.exists() or not nav_2025.exists():
            self.skipTest("Convenio de Navarra no disponible en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        base_chunks = chunk_markdown_document(nav_base, boundaries_cache=cache)
        tbl_chunks = chunk_markdown_document(nav_2025, boundaries_cache=cache)
        self.assertEqual(len(base_chunks), 62)
        self.assertEqual(len(tbl_chunks), 3)
        self.assertTrue(all(c.territorio == "navarra" for c in base_chunks + tbl_chunks))
        self.assertFalse(any(c.articulo == "anexo del presente convenio." for c in base_chunks))

        art27 = next(c for c in base_chunks if c.articulo.startswith("Artículo 27.º"))
        self.assertEqual(art27.tipo_contenido, "articulo")

        raw_base = nav_base.read_text(encoding="utf-8")
        raw_2025 = nav_2025.read_text(encoding="utf-8")
        self.assertNotIn("BON 211,", raw_base)
        self.assertNotIn("F2612957", raw_2025)
        self.assertIn("| GRUPO PROFESIONAL SEGUNDO | Cocinero/a | 3 |", raw_base)
        self.assertIn("| GRUPO PROFESIONAL SEGUNDO | Camarero/a | 3 |", raw_base)
        self.assertIn("| GRUPO PROFESIONAL SEGUNDO | Camarero/a pisos | 4 |", raw_base)
        for val in (
            "1325,03",
            "231,17",
            "140,26",
            "1696,47",
            "23470,06",
            "2,38",
            "32,58",
            "88,19",
            "30,15",
            "51,36",
            "38,40",
            "146,66",
        ):
            self.assertIn(val, raw_2025)

    def test_navarra_retrieval_prefers_definitive_tables_and_first_article_part(self) -> None:
        nav_base = PROCESSED_DATA_DIR / "convenio_navarra.md"
        nav_2025 = PROCESSED_DATA_DIR / "convenio_navarra_tablas_2025.md"
        if not nav_base.exists() or not nav_2025.exists():
            self.skipTest("Convenio de Navarra no disponible en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        base_chunks = chunk_markdown_document(nav_base, boundaries_cache=cache)
        tbl_chunks = chunk_markdown_document(nav_2025, boundaries_cache=cache)

        aleh_docs = [
            RetrievedDocument(
                chunk_id=f"aleh_nav_{i}",
                source_file="aleh_vi_estatal.md",
                norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                titulo_o_capitulo="ALEH",
                articulo=f"Art. {i} ALEH",
                tipo_contenido="articulo",
                text="Normativa estatal.",
                score=0.2,
                rerank_score=0.2,
            )
            for i in range(1, 3)
        ]
        et_docs = [
            RetrievedDocument(
                chunk_id=f"et_nav_{i}",
                source_file="estatuto_trabajadores_consolidado.md",
                norma_titulo="ET",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                titulo_o_capitulo="ET",
                articulo=f"Art. {i} ET",
                tipo_contenido="articulo",
                text="Normativa básica estatal.",
                score=0.18,
                rerank_score=0.18,
            )
            for i in range(1, 3)
        ]

        tbl_def = next(c for c in tbl_chunks if c.tipo_contenido == "tabla_salarial")
        tbl_pre = next(c for c in tbl_chunks if c.articulo.startswith("Preámbulo"))
        art4_old = next(c for c in base_chunks if c.articulo.startswith("Artículo 4.º"))
        art5 = next(c for c in base_chunks if c.articulo.startswith("Artículo 5.º"))
        art6 = next(c for c in base_chunks if c.articulo.startswith("Artículo 6.º"))
        art14 = next(c for c in base_chunks if c.articulo.startswith("Artículo 14.º"))
        art16_p1 = next(c for c in base_chunks if c.articulo.startswith("Artículo 16.º") and "(Parte 1/4)" in c.articulo)
        art16_p2 = next(c for c in base_chunks if c.articulo.startswith("Artículo 16.º") and "(Parte 2/4)" in c.articulo)
        art25 = next(c for c in base_chunks if c.articulo.startswith("Artículo 25.º"))
        anexo1_p1 = next(c for c in base_chunks if c.articulo.startswith("ANEXO I") and "(Parte 1/3)" in c.articulo)
        anexo1_p2 = next(c for c in base_chunks if c.articulo.startswith("ANEXO I") and "(Parte 2/3)" in c.articulo)

        # Tablas definitivas 2025 deben imponerse a Art. 4 base (2022-2025) tanto sin año como en 2026
        euro_pair = [self._to_doc(art4_old, 0.99), self._to_doc(tbl_def, 0.80)]
        ref = date(2026, 11, 27)
        self.assertEqual(
            AiHorecaVectorStore._select_preferred_monetary_tables(euro_pair, [], reference_date=ref),
            {tbl_def.chunk_id},
        )
        self.assertEqual(
            AiHorecaVectorStore._select_preferred_monetary_tables(euro_pair, [2026], reference_date=ref),
            {tbl_def.chunk_id},
        )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        pool_53 = [
            self._to_doc(art4_old, 0.99),
            self._to_doc(tbl_def, 0.90),
            self._to_doc(tbl_pre, 0.88),
            self._to_doc(art5, 0.84),
            self._to_doc(art6, 0.82),
            self._to_doc(anexo1_p1, 0.70),
            self._to_doc(art14, 0.40),
            self._to_doc(art25, 0.35),
            *aleh_docs,
            *et_docs,
        ]
        sel_53 = store.rerank_and_select_by_territory(
            candidates=pool_53,
            query="Trabajo como cocinero en un hotel de 4 estrellas en Pamplona (Navarra) en 2026. ¿Cuál es mi nivel salarial, salario base mensual, plus convenio, plus de manutención y salario anual, y cuántas pagas extraordinarias tengo?",
            territorios=["navarra"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato, Grupo Profesional II)",
        )
        ids_53 = {d.chunk_id for d in sel_53}
        self.assertIn(tbl_def.chunk_id, ids_53)
        self.assertNotIn(art4_old.chunk_id, ids_53)
        self.assertIn(art6.chunk_id, ids_53)
        self.assertIn(anexo1_p1.chunk_id, ids_53)

        pool_54 = [
            self._to_doc(art4_old, 0.99),
            self._to_doc(art16_p2, 0.95),
            self._to_doc(art14, 0.92),
            self._to_doc(art25, 0.88),
            self._to_doc(art16_p1, 0.70),
            self._to_doc(tbl_def, 0.68),
            self._to_doc(anexo1_p2, 0.62),
            *aleh_docs,
            *et_docs,
        ]
        sel_54 = store.rerank_and_select_by_territory(
            candidates=pool_54,
            query="Soy camarero en un restaurante en Tudela (Navarra) en 2026. ¿Cuál es mi salario base mensual y salario anual, cuál es la jornada anual máxima, cuántos días de vacaciones y descanso semanal tengo, cómo se retribuyen la nocturnidad y las horas extraordinarias, y qué plus corresponde por domingos y festivos y ropa de trabajo?",
            territorios=["navarra"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, sala, bar y similares, Grupo Profesional II)",
        )
        ids_54 = {d.chunk_id for d in sel_54}
        self.assertIn(tbl_def.chunk_id, ids_54)
        self.assertNotIn(art4_old.chunk_id, ids_54)
        self.assertIn(art16_p1.chunk_id, ids_54)
        self.assertIn(art16_p2.chunk_id, ids_54)
        self.assertIn(art14.chunk_id, ids_54)
        self.assertIn(art25.chunk_id, ids_54)
        self.assertIn(anexo1_p2.chunk_id, ids_54)


class TestCordobaIngestionAndRetrieval(unittest.TestCase):
    """Pruebas deterministas en CPU para el convenio de Hostelería de Córdoba (BOP 192/2024)."""

    @staticmethod
    def _to_doc(chunk: LegalChunk, score: float = 0.85) -> RetrievedDocument:
        return RetrievedDocument(
            chunk_id=chunk.chunk_id,
            source_file=chunk.source_file,
            norma_titulo=chunk.norma_titulo,
            capa_normativa=chunk.capa_normativa,
            territorio=chunk.territorio,
            titulo_o_capitulo=chunk.titulo_o_capitulo,
            articulo=chunk.articulo,
            tipo_contenido=chunk.tipo_contenido,
            text=chunk.text,
            score=score,
            rerank_score=score,
        )

    def test_cordoba_aliases_and_strict_validation_are_clean(self) -> None:
        for raw_loc in (
            "Córdoba",
            "Lucena",
            "Puente Genil",
            "Montilla",
            "Priego de Córdoba",
            "Cabra",
            "Baena",
            "Palma del Río",
            "Pozoblanco",
            "Peñarroya-Pueblonuevo",
            "Fernán Núñez",
            "Villafranca de Córdoba",
        ):
            self.assertEqual(_canonicalize_territory(raw_loc), "cordoba", msg=raw_loc)
            self.assertEqual(_canonicalize_llm_province(raw_loc), "cordoba", msg=raw_loc)

        # Topónimos compartidos nunca deben forzarse a Córdoba
        self.assertNotEqual(_canonicalize_territory("Palma"), "cordoba")
        self.assertNotEqual(_canonicalize_territory("Villafranca"), "cordoba")
        self.assertNotEqual(_canonicalize_territory("Villanueva"), "cordoba")

        cor_md = PROCESSED_DATA_DIR / "convenio_cordoba.md"
        if not cor_md.exists():
            self.skipTest("Convenio de Córdoba no disponible en data/processed/")

        report = validate_document(cor_md, strict=True)
        self.assertTrue(report.passed, msg=f"convenio_cordoba.md falló validación estricta: {report.issues}")
        self.assertEqual(report.error_count, 0)
        self.assertEqual(report.warning_count, 0)

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(cor_md, boundaries_cache=cache)
        self.assertEqual(len(chunks), 121)
        self.assertTrue(all(c.territorio == "cordoba" for c in chunks))
        self.assertFalse(
            any("Disposición Adicional Segunda, en el que" in c.articulo for c in chunks)
        )

        raw_cor = cor_md.read_text(encoding="utf-8")
        for noise in ("E92AED5E67DC6C37AAA8", "04-10-2024 07:58:38", "Powered by TCPDF", "Nº 192 p."):
            self.assertNotIn(noise, raw_cor)
        for val in ("1.270,34 €", "1.259,65 €", "39,64 €", "96,65 €", "18,39 €"):
            self.assertIn(val, raw_cor)

    def test_cordoba_retrieval_selection_gd55_and_gd56(self) -> None:
        cor_md = PROCESSED_DATA_DIR / "convenio_cordoba.md"
        if not cor_md.exists():
            self.skipTest("Convenio de Córdoba no disponible en data/processed/")

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(cor_md, boundaries_cache=cache)

        aleh_docs = [
            RetrievedDocument(
                chunk_id=f"aleh_cor_{i}",
                source_file="aleh_vi_estatal.md",
                norma_titulo="VI ALEH",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                titulo_o_capitulo="ALEH",
                articulo=f"Art. {i} ALEH",
                tipo_contenido="articulo",
                text="Normativa estatal.",
                score=0.2,
                rerank_score=0.2,
            )
            for i in range(1, 3)
        ]
        et_docs = [
            RetrievedDocument(
                chunk_id=f"et_cor_{i}",
                source_file="estatuto_trabajadores_consolidado.md",
                norma_titulo="ET",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                titulo_o_capitulo="ET",
                articulo=f"Art. {i} ET",
                tipo_contenido="articulo",
                text="Normativa básica estatal.",
                score=0.18,
                rerank_score=0.18,
            )
            for i in range(1, 3)
        ]

        tbl_2024_coc = next(
            c for c in chunks if c.tipo_contenido == "tabla_salarial" and "2024" in c.articulo and "Cocinero/a" in c.text
        )
        tbl_2025_coc = next(
            c for c in chunks if c.tipo_contenido == "tabla_salarial" and "2025" in c.articulo and "Cocinero/a" in c.text
        )
        tbl_2026_coc = next(
            c for c in chunks if c.tipo_contenido == "tabla_salarial" and "2026" in c.articulo and "Cocinero/a" in c.text
        )
        tbl_2026_cam = next(
            c for c in chunks if c.tipo_contenido == "tabla_salarial" and "2026" in c.articulo and "Camarero/a Bar" in c.text
        )
        tbl_2025_aux = next(
            c for c in chunks if c.articulo.startswith("Art. 44 MANUTENCIÓN") and "2025" in c.titulo_o_capitulo
        )
        tbl_2026_aux = next(
            c for c in chunks if c.articulo.startswith("Art. 44 MANUTENCIÓN") and "2026" in c.titulo_o_capitulo
        )
        art22 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 22."))
        art24 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 24."))
        art27 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 27."))
        art43 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 43."))
        art44 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 44."))
        art45 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 45."))
        art49 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 49."))
        art52 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 52."))
        art56 = next(c for c in chunks if c.articulo.startswith("ARTÍCULO 56."))

        ref = date(2026, 11, 27)
        euro_pair = [self._to_doc(tbl_2024_coc, 0.99), self._to_doc(tbl_2025_coc, 0.95), self._to_doc(tbl_2026_coc, 0.80)]
        self.assertEqual(
            AiHorecaVectorStore._select_preferred_monetary_tables(euro_pair, [], reference_date=ref),
            {tbl_2026_coc.chunk_id},
        )
        self.assertEqual(
            AiHorecaVectorStore._select_preferred_monetary_tables(euro_pair, [2026], reference_date=ref),
            {tbl_2026_coc.chunk_id},
        )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        pool_55 = [
            self._to_doc(tbl_2024_coc, 0.99),
            self._to_doc(tbl_2025_aux, 0.96),
            self._to_doc(tbl_2026_coc, 0.90),
            self._to_doc(art43, 0.85),
            self._to_doc(art45, 0.82),
            self._to_doc(art56, 0.80),
            self._to_doc(art44, 0.78),
            self._to_doc(tbl_2026_aux, 0.55),
            *aleh_docs,
            *et_docs,
        ]
        sel_55 = store.rerank_and_select_by_territory(
            candidates=pool_55,
            query="Trabajo como cocinero en un hotel de 4 estrellas en Córdoba en 2026. ¿Cuál es mi salario base mensual en 2026, cuántas pagas extraordinarias tengo al año y cuánto corresponde por plus de transporte, manutención y ropa de trabajo?",
            territorios=["cordoba"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato, Grupo Profesional II)",
        )
        ids_55 = {d.chunk_id for d in sel_55}
        self.assertIn(tbl_2026_coc.chunk_id, ids_55)
        self.assertNotIn(tbl_2024_coc.chunk_id, ids_55)
        self.assertNotIn(tbl_2025_aux.chunk_id, ids_55)
        self.assertIn(tbl_2026_aux.chunk_id, ids_55)
        self.assertIn(art43.chunk_id, ids_55)

        pool_56 = [
            self._to_doc(tbl_2025_coc, 0.99),
            self._to_doc(tbl_2026_cam, 0.92),
            self._to_doc(art22, 0.88),
            self._to_doc(art24, 0.86),
            self._to_doc(art27, 0.84),
            self._to_doc(art49, 0.82),
            self._to_doc(art52, 0.80),
            *aleh_docs,
            *et_docs,
        ]
        sel_56 = store.rerank_and_select_by_territory(
            candidates=pool_56,
            query="Soy camarero de bar en un restaurante de 2 tenedores en Lucena (Córdoba) en 2026. ¿Cuál es mi salario base mensual, cuál es la jornada semanal máxima y descanso semanal mínimo, cuántos días de vacaciones tengo y cómo se retribuyen la nocturnidad y las horas extraordinarias?",
            territorios=["cordoba"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, sala, bar y similares, Grupo Profesional II)",
        )
        ids_56 = {d.chunk_id for d in sel_56}
        self.assertIn(tbl_2026_cam.chunk_id, ids_56)
        self.assertNotIn(tbl_2025_coc.chunk_id, ids_56)
        for art in (art22, art24, art27, art49, art52):
            self.assertIn(art.chunk_id, ids_56, msg=art.articulo)


class TestAlmeriaIngestionAndRetrieval(unittest.TestCase):
    """Regresión determinista en CPU para la ingesta, chunking, aliases y rescate de Almería."""

    def test_almeria_markdown_and_chunking_structure(self) -> None:
        md_path = PROCESSED_DATA_DIR / "convenio_almeria.md"
        cache_path = PROCESSED_DATA_DIR / "boundaries_cache.json"
        if not md_path.exists():
            self.skipTest("convenio_almeria.md no disponible en workspace")
        md_text = md_path.read_text(encoding="utf-8")
        self.assertNotIn("ov.dipalme.org", md_text)
        self.assertNotIn("Documento firmado electrónicamente", md_text)
        self.assertNotRegex(md_text, r"(?m)^_{10,}$")

        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(md_path, cache)
        self.assertEqual(len(chunks), 83)
        by_art = {c.articulo: c for c in chunks}
        self.assertIn("Artículo 31. Salario base.", by_art)
        self.assertEqual(by_art["Artículo 31. Salario base."].tipo_contenido, "tabla_salarial")
        self.assertIn("1365,70", by_art["Artículo 31. Salario base."].text)
        self.assertIn("1183,64", by_art["Artículo 31. Salario base."].text)

        self.assertIn("Artículo 32. Antigüedad.", by_art)
        self.assertEqual(by_art["Artículo 32. Antigüedad."].tipo_contenido, "tabla_salarial")
        self.assertIn("35,51", by_art["Artículo 32. Antigüedad."].text)
        self.assertIn("449,78", by_art["Artículo 32. Antigüedad."].text)

        self.assertEqual(by_art["Artículo 69. Acoso sexual."].tipo_contenido, "articulo")
        self.assertEqual(by_art["Artículo 70. Formación Continua."].tipo_contenido, "articulo")
        self.assertEqual(by_art["DISPOSICIONES ADICIONALES"].tipo_contenido, "anexo_o_disposicion")
        self.assertEqual(by_art["ANEXO"].tipo_contenido, "anexo_o_disposicion")
        anexo_txt = by_art["ANEXO"].text
        self.assertIn("GRUPO CUARTO", anexo_txt)
        self.assertIn("Cocinero/a", anexo_txt)
        self.assertIn("Camarero/a", anexo_txt)

    def test_almeria_municipality_aliases_and_ambiguity_guards(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Almería",
            "Roquetas de Mar",
            "El Ejido",
            "Níjar",
            "Mojácar",
            "Vera",
            "Huércal-Overa",
        ):
            self.assertEqual(_canonicalize_territory(loc), "almeria", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "almeria", msg=loc)

        for ambig in ("Aguadulce", "Alhama", "Vélez", "San José"):
            self.assertNotEqual(_canonicalize_territory(ambig), "almeria", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "almeria", msg=ambig)


class TestJaenIngestionAndRetrieval(unittest.TestCase):
    """Regresión determinista en CPU para la ingesta, chunking, aliases y rescate de Jaén."""

    def test_jaen_markdown_and_chunking_structure(self) -> None:
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        md_path = PROCESSED_DATA_DIR / "convenio_jaen.md"
        cache_path = PROCESSED_DATA_DIR / "boundaries_cache.json"
        if not md_path.exists():
            self.skipTest("convenio_jaen.md no disponible en workspace")
        md_text = md_path.read_text(encoding="utf-8")
        self.assertNotIn("21.00 €", md_text)
        self.assertIn("22,54 €", md_text)
        self.assertIn("23,22 €", md_text)
        self.assertIn("23,92 €", md_text)

        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(md_path, cache)
        self.assertEqual(len(chunks), 130)
        by_art = {c.articulo: c for c in chunks}

        self.assertIn("Artículo 16.- Vacaciones.", by_art)
        self.assertEqual(by_art["Artículo 16.- Vacaciones."].tipo_contenido, "articulo")
        self.assertEqual(
            by_art["Artículo 16.- Vacaciones."].titulo_o_capitulo,
            "Capítulo II: Organización del trabajo",
        )

        art48_chunks = [c for c in chunks if c.articulo.startswith("Artículo 48.")]
        self.assertTrue(art48_chunks)
        art48_txt = "\n".join(c.text for c in art48_chunks)
        self.assertIn("22,54 €", art48_txt)
        self.assertIn("23,22 €", art48_txt)
        self.assertIn("23,92 €", art48_txt)

        self.assertIn("Tabla salarial 2026", by_art)
        self.assertEqual(by_art["Tabla salarial 2026"].tipo_contenido, "tabla_salarial")
        self.assertIn("1.464,24", by_art["Tabla salarial 2026"].text)
        self.assertIn("1.253,17", by_art["Tabla salarial 2026"].text)

        self.assertIn("Hoteles — Área funcional segunda:", by_art)
        self.assertIn("Restaurantes — Área funcional tercera:", by_art)

        cls_chunks = [c for c in chunks if "ANEXO 6" in c.titulo_o_capitulo and c.tipo_contenido == "tabla_salarial"]
        self.assertGreaterEqual(len(cls_chunks), 36)
        docs_by_art: dict[str, RetrievedDocument] = {}
        for c in cls_chunks:
            doc = RetrievedDocument(
                chunk_id=c.chunk_id,
                score=1.0,
                text=c.text,
                source_file=c.source_file,
                capa_normativa=c.capa_normativa,
                territorio=c.territorio,
                subsector=c.subsector,
                norma_titulo=c.norma_titulo,
                tipo_contenido=c.tipo_contenido,
                articulo=c.articulo,
                titulo_o_capitulo=c.titulo_o_capitulo,
            )
            docs_by_art[c.articulo] = doc
            self.assertFalse(AiHorecaVectorStore._is_monetary_table(doc), msg=c.articulo)
            self.assertTrue(AiHorecaVectorStore._is_classification_level_table(doc), msg=c.articulo)

        doc_hoteles_cocina = docs_by_art["Hoteles — Área funcional segunda:"]
        self.assertTrue(AiHorecaVectorStore._doc_matches_establishment_subsector(doc_hoteles_cocina, "hospedaje"))
        self.assertTrue(AiHorecaVectorStore._matches_primary_role_stem(doc_hoteles_cocina, ["cociner"]))

        doc_rest_sala = docs_by_art["Restaurantes — Área funcional tercera:"]
        self.assertTrue(AiHorecaVectorStore._doc_matches_establishment_subsector(doc_rest_sala, "restauracion"))
        self.assertTrue(AiHorecaVectorStore._matches_primary_role_stem(doc_rest_sala, ["camarer"]))

    def test_jaen_municipality_aliases_and_ambiguity_guards(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Jaén",
            "Linares",
            "Andújar",
            "Úbeda",
            "Baeza",
            "Martos",
            "Alcalá la Real",
            "Bailén",
            "La Carolina",
            "Cazorla",
        ):
            self.assertEqual(_canonicalize_territory(loc), "jaen", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "jaen", msg=loc)

        # Carboneras pertenece al alias previo de Almería; Espiel a Córdoba; ambiguos sin colisión
        self.assertEqual(_canonicalize_territory("Carboneras"), "almeria")
        self.assertEqual(_canonicalize_territory("Espiel"), "cordoba")
        for ambig in ("Castellar", "Torres", "Santo Tomé", "Santa Elena", "Jimena"):
            self.assertNotEqual(_canonicalize_territory(ambig), "jaen", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "jaen", msg=ambig)


class TestHuelvaIngestionAndRetrieval(unittest.TestCase):
    """Regresión determinista en CPU para la ingesta, chunking, aliases y rescate de Huelva."""

    def test_huelva_markdown_and_chunking_structure(self) -> None:
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        md_path = PROCESSED_DATA_DIR / "convenio_huelva.md"
        cache_path = PROCESSED_DATA_DIR / "boundaries_cache.json"
        if not md_path.exists():
            self.skipTest("convenio_huelva.md no disponible en workspace")
        md_text = md_path.read_text(encoding="utf-8")
        self.assertNotIn("Convenio Colectivo Provincial HOSTELERIA HUELVA", md_text)

        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        chunks = chunk_markdown_document(md_path, cache)
        self.assertEqual(len(chunks), 56)
        self.assertTrue(all(c.territorio == "huelva" for c in chunks))
        by_art = {c.articulo: c for c in chunks}

        self.assertIn("Tabla salarial 2026", by_art)
        tabla_2026_chunk = by_art["Tabla salarial 2026"]
        self.assertEqual(tabla_2026_chunk.tipo_contenido, "tabla_salarial")
        self.assertIn("1.413,04", tabla_2026_chunk.text)
        self.assertIn("1.285,99", tabla_2026_chunk.text)

        def _to_doc(chunk, score: float = 1.0) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        doc_2026 = _to_doc(tabla_2026_chunk)
        self.assertTrue(AiHorecaVectorStore._is_monetary_table(doc_2026))
        self.assertFalse(AiHorecaVectorStore._is_classification_level_table(doc_2026))
        self.assertEqual(AiHorecaVectorStore._extract_chunk_year(doc_2026), 2026)

        anexo_ii_key = "ANEXO II — CLASIFICACIÓN DE LOS ESTABLECIMIENTOS HOTELEROS Y SIMILARES.-"
        self.assertIn(anexo_ii_key, by_art)
        self.assertIn("CLASE A", by_art[anexo_ii_key].text)
        self.assertIn("CLASE C", by_art[anexo_ii_key].text)
        doc_anexo_ii = _to_doc(by_art[anexo_ii_key])
        self.assertTrue(AiHorecaVectorStore._is_classification_level_table(doc_anexo_ii))
        self.assertFalse(AiHorecaVectorStore._is_monetary_table(doc_anexo_ii))

        area2_key = "Área Funcional 2: Cocina y economato"
        area3_key = (
            "Área Funcional 3: Restaurante, Sala, Bar y similares, Colectividades y Pistas para Catering (Parte 1/2)"
        )
        self.assertIn(area2_key, by_art)
        self.assertIn(area3_key, by_art)
        doc_area2 = _to_doc(by_art[area2_key])
        doc_area3 = _to_doc(by_art[area3_key])
        self.assertTrue(AiHorecaVectorStore._is_classification_level_table(doc_area2))
        self.assertFalse(AiHorecaVectorStore._is_monetary_table(doc_area2))
        self.assertTrue(AiHorecaVectorStore._matches_primary_role_stem(doc_area2, ["cociner"]))

        self.assertTrue(AiHorecaVectorStore._is_classification_level_table(doc_area3))
        self.assertFalse(AiHorecaVectorStore._is_monetary_table(doc_area3))
        self.assertTrue(AiHorecaVectorStore._matches_primary_role_stem(doc_area3, ["camarer"]))

        # Selección determinista CPU multi-tema (incluyendo Art. 17º desplazamiento y Art. 19º Parte 2/2)
        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        aleh_stub = RetrievedDocument(
            chunk_id="aleh_stub_huelva",
            score=0.5,
            rerank_score=0.5,
            text="VI ALEH áreas funcionales y grupos profesionales",
            source_file="aleh_vi_base_2023.md",
            capa_normativa="aleh_estatal",
            territorio="estatal",
            subsector="hosteleria",
            norma_titulo="VI ALEH",
            tipo_contenido="articulo",
            articulo="Artículo 12. Grupos profesionales.",
            titulo_o_capitulo="ALEH",
        )
        et_stub = RetrievedDocument(
            chunk_id="et_stub_huelva",
            score=0.5,
            rerank_score=0.5,
            text="Estatuto de los Trabajadores jornada y salario",
            source_file="estatuto_trabajadores_consolidado.md",
            capa_normativa="estatuto_trabajadores",
            territorio="estatal",
            subsector="general",
            norma_titulo="ET",
            tipo_contenido="articulo",
            articulo="Artículo 34. Jornada.",
            titulo_o_capitulo="ET",
        )
        huelva_pool = [_to_doc(c, 0.85) for c in chunks] + [aleh_stub, et_stub]

        sel_61 = store.rerank_and_select_by_territory(
            candidates=huelva_pool,
            query="Trabajo como cocinero en un hotel de 4 estrellas en Punta Umbría (Huelva) en 2026. ¿Cuál es mi salario base garantizado mensual en 2026, cuántas pagas extraordinarias tengo al año y qué importes corresponden en 2026 por manutención sustitutoria, desgaste de herramientas y plus de desplazamiento?",
            territorios=["huelva"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y economato)",
        )
        arts_61 = {d.articulo for d in sel_61}
        self.assertIn("Tabla salarial 2026", arts_61)
        self.assertIn(anexo_ii_key, arts_61)
        self.assertIn(area2_key, arts_61)
        self.assertIn("ARTÍCULO 12º.- GRATIFICACIONES EXTRAORDINARIAS.", arts_61)
        self.assertIn("ARTÍCULO 15º.- COMPLEMENTO EN ESPECIE", arts_61)
        self.assertIn("ARTÍCULO 16º.- DESGASTE DE HERRAMIENTAS.-", arts_61)
        self.assertIn("ARTÍCULO 17º.- PLUS DE DESPLAZAMIENTO.-", arts_61)

        sel_62 = store.rerank_and_select_by_territory(
            candidates=huelva_pool,
            query="Soy camarero en un restaurante de 2 tenedores en Lepe (Huelva) en 2026. ¿Cuál es mi salario base garantizado mensual, cuál es la jornada anual máxima y el descanso semanal, cuántos días de vacaciones y qué bolsa de vacaciones corresponden en 2026, y cómo se retribuyen la nocturnidad y las horas extraordinarias?",
            territorios=["huelva"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Sala, Bar y similares)",
        )
        arts_62 = {d.articulo for d in sel_62}
        self.assertIn("Tabla salarial 2026", arts_62)
        self.assertIn(anexo_ii_key, arts_62)
        self.assertIn(area3_key, arts_62)
        self.assertIn("ARTÍCULO 18º.- TRABAJOS NOCTURNOS.-", arts_62)
        self.assertIn("ARTÍCULO 19º.- JORNADA DE TRABAJO.- (Parte 1/2)", arts_62)
        self.assertIn("ARTÍCULO 19º.- JORNADA DE TRABAJO.- (Parte 2/2)", arts_62)
        self.assertIn("ARTÍCULO 20º.- VACACIONES.-", arts_62)

    def test_huelva_municipality_aliases_and_recitation_helper(self) -> None:
        from types import SimpleNamespace
        from src.graph.nodes import _canonicalize_llm_province
        from src.ingestion.pdf_ingestor import _has_recitation_finish_reason

        for loc in (
            "Huelva",
            "Lepe",
            "Punta Umbría",
            "Ayamonte",
            "Isla Cristina",
            "Almonte",
            "Aracena",
            "Islantilla",
            "Matalascañas",
        ):
            self.assertEqual(_canonicalize_territory(loc), "huelva", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "huelva", msg=loc)

        for ambig in ("Rosal", "Cumbres", "Santa Bárbara", "San Silvestre"):
            self.assertNotEqual(_canonicalize_territory(ambig), "huelva", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "huelva", msg=ambig)

        mock_recitation = SimpleNamespace(candidates=[SimpleNamespace(finish_reason="RECITATION")])
        mock_stop = SimpleNamespace(candidates=[SimpleNamespace(finish_reason="STOP")])
        self.assertTrue(_has_recitation_finish_reason(mock_recitation))
        self.assertFalse(_has_recitation_finish_reason(mock_stop))


class TestCastellonIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para ingesta, validación, aliases y recuperación de Castellón."""

    def test_castellon_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        base_report = validate_document(PROCESSED_DATA_DIR / "convenio_castellon.md", strict=True)
        tablas_report = validate_document(
            PROCESSED_DATA_DIR / "convenio_castellon_tablas_2026.md", strict=True
        )
        self.assertTrue(base_report.passed, msg=base_report.model_dump_json(indent=2))
        self.assertEqual(base_report.error_count, 0)
        self.assertEqual(base_report.warning_count, 0)
        self.assertEqual(base_report.chunks_count, 99)

        self.assertTrue(tablas_report.passed, msg=tablas_report.model_dump_json(indent=2))
        self.assertEqual(tablas_report.error_count, 0)
        self.assertEqual(tablas_report.warning_count, 0)
        self.assertEqual(tablas_report.chunks_count, 23)
        self.assertEqual(tablas_report.pdf_decimals_count, 1971)
        self.assertEqual(tablas_report.md_decimals_count, 1971)

    def test_castellon_chunks_and_retriever_flags_2026(self) -> None:
        from src.retrieval.schemas import RetrievedDocument
        from src.retrieval.vector_store import AiHorecaVectorStore

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        base_chunks = chunk_markdown_document(
            PROCESSED_DATA_DIR / "convenio_castellon.md", boundaries_cache=cache
        )
        tablas_chunks = chunk_markdown_document(
            PROCESSED_DATA_DIR / "convenio_castellon_tablas_2026.md", boundaries_cache=cache
        )
        self.assertTrue(all(c.territorio == "castellon" for c in base_chunks + tablas_chunks))

        def _to_doc(chunk, score: float = 1.0) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        monetary_2026 = [
            _to_doc(c)
            for c in tablas_chunks
            if AiHorecaVectorStore._is_monetary_table(_to_doc(c))
        ]
        self.assertGreaterEqual(len(monetary_2026), 15)
        for doc in monetary_2026:
            self.assertEqual(AiHorecaVectorStore._extract_chunk_year(doc), 2026, msg=doc.articulo)

        all_2026_text = "\n".join(c.text for c in tablas_chunks)
        for val in ("1.268,85", "19.032,82", "1.267,31", "19.009,68", "44,42", "42,30", "42,31", "25,67", "18,65", "10,23"):
            self.assertIn(val, all_2026_text)

        base_arts = {c.articulo for c in base_chunks}
        for required_art in (
            "ARTÍCULO 10. JORNADA SEMANAL.",
            "ARTÍCULO 13. DESCANSO SEMANAL.",
            "ARTÍCULO 16. VACACIONES.",
            "ARTÍCULO 19. COMPLEMENTO NOCTURNO.",
            "ARTÍCULO 20.º PAGAS EXTRAORDINARIAS. –",
        ):
            self.assertTrue(
                any(a.startswith(required_art) for a in base_arts),
                msg=f"No encontrado {required_art} en {sorted(base_arts)[:10]}",
            )

        # Simulación determinista CPU de recuperación multi-tema (GD_63 y GD_64)
        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        aleh_stub = RetrievedDocument(
            chunk_id="aleh_stub_cs",
            score=0.5,
            rerank_score=0.5,
            text="VI ALEH áreas funcionales y grupos profesionales",
            source_file="aleh_vi_base_2023.md",
            capa_normativa="aleh_estatal",
            territorio="estatal",
            subsector="hosteleria",
            norma_titulo="VI ALEH",
            tipo_contenido="articulo",
            articulo="Artículo 12. Grupos profesionales.",
            titulo_o_capitulo="ALEH",
        )
        et_stub = RetrievedDocument(
            chunk_id="et_stub_cs",
            score=0.5,
            rerank_score=0.5,
            text="Estatuto de los Trabajadores jornada y salario",
            source_file="estatuto_trabajadores_consolidado.md",
            capa_normativa="estatuto_trabajadores",
            territorio="estatal",
            subsector="general",
            norma_titulo="ET",
            tipo_contenido="articulo",
            articulo="Artículo 34. Jornada.",
            titulo_o_capitulo="ET",
        )
        cs_pool = [_to_doc(c, 0.85) for c in (base_chunks + tablas_chunks)] + [aleh_stub, et_stub]

        sel_63 = store.rerank_and_select_by_territory(
            candidates=cs_pool,
            query="Trabajo como cocinero en un hotel de 4 estrellas en Benicàssim (Castellón) en 2026. ¿Cuál es mi salario base mensual y anual en 2026, cuántas pagas extraordinarias tengo al año y cuándo se abonan, y qué importes mensuales corresponden en 2026 por plus de transporte, manutención, plus de idiomas y ropa de trabajo?",
            territorios=["castellon"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina)",
        )
        arts_63 = {d.articulo for d in sel_63}
        txt_63 = "\n".join(d.text for d in sel_63)
        self.assertIn("ARTÍCULO 20.º PAGAS EXTRAORDINARIAS. –", arts_63)
        self.assertIn("ARTÍCULO 21. MANUTENCIÓN, PLUS DE TRANSPORTE, IDIOMAS Y ALOJAMIENTO. (Parte 1/2)", arts_63)
        self.assertIn("ARTÍCULO 28. ROPA DE TRABAJO.", arts_63)
        self.assertIn("CONCEPTOS RETRIBUTIVOS DEL CONVENIO (MENSUAL)", arts_63)
        for val in ("1.268,85", "19.032,82", "44,42", "42,30", "42,31", "25,67"):
            self.assertIn(val, txt_63)

        sel_64 = store.rerank_and_select_by_territory(
            candidates=cs_pool,
            query="Soy camarero en un restaurante de 2 tenedores en Peñíscola (Castellón) en 2026. ¿Cuál es mi salario base mensual y anual en 2026, cuál es la jornada anual máxima y el descanso semanal, cuántos días de vacaciones tengo, y cómo se retribuyen y a cuánto ascienden en 2026 el complemento nocturno y las horas extraordinarias?",
            territorios=["castellon"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Sala, Bar)",
        )
        arts_64 = {d.articulo for d in sel_64}
        txt_64 = "\n".join(d.text for d in sel_64)
        self.assertIn("ARTÍCULO 13. DESCANSO SEMANAL.", arts_64)
        self.assertIn("ARTÍCULO 19. COMPLEMENTO NOCTURNO.", arts_64)
        self.assertTrue(any(a.startswith("ARTÍCULO 10. JORNADA SEMANAL.") for a in arts_64))
        self.assertTrue(any(a.startswith("ARTÍCULO 14. HORAS EXTRAORDINARIAS.") for a in arts_64))
        self.assertTrue(any(a.startswith("ARTÍCULO 16. VACACIONES.") for a in arts_64))
        for val in ("1.267,31", "19.009,68", "1.784", "18,65", "10,23"):
            self.assertIn(val, txt_64)

    def test_castellon_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Castellón",
            "Castellón de la Plana",
            "Benicàssim",
            "Peñíscola",
            "Vila-real",
            "Burriana",
            "Vinaròs",
            "Benicarló",
            "Oropesa del Mar",
            "Morella",
        ):
            self.assertEqual(_canonicalize_territory(loc), "castellon", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "castellon", msg=loc)

        for ambig in ("Oropesa", "Altura", "Navajas", "San Jorge"):
            self.assertNotEqual(_canonicalize_territory(ambig), "castellon", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "castellon", msg=ambig)


class TestLugoIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para ingesta, validación, aliases y recuperación de Lugo."""

    def test_lugo_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        base_report = validate_document(PROCESSED_DATA_DIR / "convenio_lugo.md", strict=True)
        tablas_report = validate_document(
            PROCESSED_DATA_DIR / "convenio_lugo_tablas_2024.md", strict=True
        )
        self.assertTrue(base_report.passed, msg=base_report.model_dump_json(indent=2))
        self.assertEqual(base_report.error_count, 0)
        self.assertEqual(base_report.warning_count, 0)
        self.assertEqual(base_report.chunks_count, 53)

        self.assertTrue(tablas_report.passed, msg=tablas_report.model_dump_json(indent=2))
        self.assertEqual(tablas_report.error_count, 0)
        self.assertEqual(tablas_report.warning_count, 0)
        self.assertEqual(tablas_report.chunks_count, 17)
        self.assertEqual(tablas_report.pdf_decimals_count, 538)
        self.assertEqual(tablas_report.md_decimals_count, 538)

    def test_lugo_chunks_and_retriever_flags_2025(self) -> None:
        from src.retrieval.schemas import RetrievedDocument
        from src.retrieval.vector_store import AiHorecaVectorStore

        cache = json.loads(BOUNDARIES_CACHE_PATH.read_text(encoding="utf-8"))
        base_chunks = chunk_markdown_document(
            PROCESSED_DATA_DIR / "convenio_lugo.md", boundaries_cache=cache
        )
        tablas_chunks = chunk_markdown_document(
            PROCESSED_DATA_DIR / "convenio_lugo_tablas_2024.md", boundaries_cache=cache
        )
        self.assertTrue(all(c.territorio == "lugo" for c in base_chunks + tablas_chunks))

        def _to_doc(chunk, score: float = 1.0) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        monetary_tabs = [
            _to_doc(c)
            for c in tablas_chunks
            if AiHorecaVectorStore._is_monetary_table(_to_doc(c))
        ]
        self.assertEqual(len(monetary_tabs), 16)
        for doc in monetary_tabs:
            self.assertEqual(AiHorecaVectorStore._extract_chunk_year(doc), 2025, msg=doc.articulo)

        all_tables_text = "\n".join(c.text for c in tablas_chunks)
        for val in ("1.196,83", "62,92", "1.194,10", "32,40"):
            self.assertIn(val, all_tables_text)
        self.assertIn("3 y 2 Tazas/1ª y 2ª (Sal Base)", all_tables_text)

        base_text = "\n".join(c.text for c in base_chunks)
        for expected_snippet in ("1.800 horas", "30 dias naturais", "25%", "Santa Marta"):
            self.assertIn(expected_snippet, base_text)

        # Simulación determinista CPU de recuperación multi-tema (GD_65 y GD_66)
        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        aleh_stub = RetrievedDocument(
            chunk_id="aleh_stub_lu",
            score=0.5,
            rerank_score=0.5,
            text="VI ALEH áreas funcionales y grupos profesionales",
            source_file="aleh_vi_base_2023.md",
            capa_normativa="aleh_estatal",
            territorio="estatal",
            subsector="hosteleria",
            norma_titulo="VI ALEH",
            tipo_contenido="articulo",
            articulo="Artículo 12. Grupos profesionales.",
            titulo_o_capitulo="ALEH",
        )
        et_stub = RetrievedDocument(
            chunk_id="et_stub_lu",
            score=0.5,
            rerank_score=0.5,
            text="Estatuto de los Trabajadores jornada y salario",
            source_file="estatuto_trabajadores_consolidado.md",
            capa_normativa="estatuto_trabajadores",
            territorio="estatal",
            subsector="general",
            norma_titulo="ET",
            tipo_contenido="articulo",
            articulo="Artículo 34. Jornada.",
            titulo_o_capitulo="ET",
        )
        lu_pool = [_to_doc(c, 0.85) for c in (base_chunks + tablas_chunks)] + [aleh_stub, et_stub]

        sel_65 = store.rerank_and_select_by_territory(
            candidates=lu_pool,
            query="Trabajo como cocinero en un hotel de 4 estrellas en Ribadeo (Lugo) en 2026. ¿Qué convenio se aplica, cuál es mi salario base mensual y plus de convenio vigentes, y cuántas pagas extraordinarias anuales tengo (incluyendo Santa Marta)?",
            territorios=["lugo"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina)",
        )
        arts_65 = {d.articulo for d in sel_65}
        txt_65 = "\n".join(d.text for d in sel_65)
        self.assertIn("Personal de cocina", arts_65)
        self.assertTrue(any(a.startswith("Art. 3º.-") for a in arts_65))
        self.assertTrue(any(a.startswith("Art. 11º.-") for a in arts_65))
        self.assertTrue(any(a.startswith("Art. 12º.-") for a in arts_65))
        for val in ("1.196,83", "62,92", "Santa Marta"):
            self.assertIn(val, txt_65)

        sel_66 = store.rerank_and_select_by_territory(
            candidates=lu_pool,
            query="Soy camarero en un restaurante de 2 tenedores en Viveiro (Lugo). ¿Cuál es mi salario base mensual y plus de convenio vigentes, cuál es la jornada laboral anual y el descanso semanal, cuántos días de vacaciones me corresponden, y cómo se retribuyen el trabajo nocturno y los días festivos?",
            territorios=["lugo"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Sala, Bar)",
        )
        arts_66 = {d.articulo for d in sel_66}
        txt_66 = "\n".join(d.text for d in sel_66)
        self.assertTrue(any(a.startswith("Art. 15º.-") for a in arts_66))
        self.assertTrue(any(a.startswith("Art. 17º.-") for a in arts_66))
        self.assertTrue(any(a.startswith("Art. 18º.-") for a in arts_66))
        self.assertTrue(any(a.startswith("Art. 20º.-") for a in arts_66))
        for val in ("1.194,10", "32,40", "1.800", "25%"):
            self.assertIn(val, txt_66)

    def test_lugo_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Lugo",
            "Ribadeo",
            "Viveiro",
            "Vilalba",
            "Monforte de Lemos",
            "Burela",
            "Foz",
            "Chantada",
            "Guitiriz",
            "Mondoñedo",
        ):
            self.assertEqual(_canonicalize_territory(loc), "lugo", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "lugo", msg=loc)

        for ambig in ("Monforte", "Villalba", "Vivero", "Sarria", "Pol", "Cervo"):
            self.assertNotEqual(_canonicalize_territory(ambig), "lugo", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "lugo", msg=ambig)


class TestOurenseIngestionAndRetrieval(unittest.TestCase):
    """Regresión de ingesta, validación --strict, aliases y recuperación multi-tema para Ourense (#29)."""

    def test_ourense_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        base_report = validate_document(PROCESSED_DATA_DIR / "convenio_ourense.md", strict=True)
        tablas_report = validate_document(
            PROCESSED_DATA_DIR / "convenio_ourense_tablas_2026.md", strict=True
        )
        self.assertTrue(base_report.passed, msg=base_report.model_dump_json(indent=2))
        self.assertEqual(base_report.error_count, 0)
        self.assertEqual(base_report.warning_count, 0)
        self.assertEqual(base_report.chunks_count, 53)

        self.assertTrue(tablas_report.passed, msg=tablas_report.model_dump_json(indent=2))
        self.assertEqual(tablas_report.error_count, 0)
        self.assertEqual(tablas_report.warning_count, 0)
        self.assertEqual(tablas_report.chunks_count, 3)
        self.assertEqual(tablas_report.pdf_decimals_count, 48)
        self.assertEqual(tablas_report.md_decimals_count, 48)

    def test_ourense_chunks_and_retriever_flags_2026(self) -> None:
        root = Path(__file__).resolve().parents[1]
        processed_dir = root / "data" / "processed"
        boundaries = json.loads((processed_dir / "boundaries_cache.json").read_text(encoding="utf-8"))
        base_chunks = chunk_markdown_document(processed_dir / "convenio_ourense.md", boundaries_cache=boundaries)
        tablas_chunks = chunk_markdown_document(processed_dir / "convenio_ourense_tablas_2026.md", boundaries_cache=boundaries)

        self.assertGreaterEqual(len(base_chunks), 50)
        self.assertGreaterEqual(len(tablas_chunks), 3)
        for ch in base_chunks + tablas_chunks:
            self.assertEqual(ch.territorio, "ourense")
            self.assertEqual(ch.provincias_aplicables, ["ourense"])

        tablas_txt = "\n".join(c.text for c in tablas_chunks)
        for expected in ("1340,17", "1300,01", "1768,38", "1345,51"):
            self.assertIn(expected, tablas_txt)
        anexo_txt = "\n".join(c.text for c in base_chunks if "Anexo" in c.articulo or "Área funcional" in c.articulo)
        self.assertIn("Ayudante de camarero/a", anexo_txt)

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)

        def _to_doc(c, score: float = 0.85) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=c.chunk_id,
                score=score,
                rerank_score=score,
                text=c.text,
                source_file=c.source_file,
                capa_normativa=c.capa_normativa,
                territorio=c.territorio,
                subsector=c.subsector,
                norma_titulo=c.norma_titulo,
                tipo_contenido=c.tipo_contenido,
                articulo=c.articulo,
                titulo_o_capitulo=c.titulo_o_capitulo,
            )

        estatal_stubs = [
            RetrievedDocument(
                chunk_id="ou-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH funciones básicas",
                source_file="aleh_vi_estatal.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="ou-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]
        ou_pool = [_to_doc(c, 0.85) for c in (base_chunks + tablas_chunks)] + estatal_stubs

        sel_67 = store.rerank_and_select_by_territory(
            candidates=ou_pool,
            query="Trabajo como cocinero en un hotel de 4 estrellas en Verín (Ourense) en 2026. ¿Cuál es mi salario base mensual en 2026, cuántas pagas extraordinarias anuales tengo, y qué importes corresponden por plus compensatorio de formación y por manutención?",
            territorios=["ourense"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina)",
        )
        txt_67 = "\n".join(d.text for d in sel_67)
        for val in ("1340,17", "25 euros", "32,00", "Anexo IV"):
            self.assertIn(val, txt_67)

        sel_68 = store.rerank_and_select_by_territory(
            candidates=ou_pool,
            query="Soy camarero en un restaurante de 2 tenedores en O Barco de Valdeorras (Ourense) en 2026. ¿Cuál es mi salario base mensual en 2026, cuál es la jornada semanal y el descanso semanal, cuántos días de vacaciones tengo, y cómo se retribuyen el trabajo nocturno y las horas extraordinarias?",
            territorios=["ourense"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Sala, Bar)",
        )
        txt_68 = "\n".join(d.text for d in sel_68)
        for val in ("1300,01", "40 horas semanales", "30 días naturales", "25%", "100%"):
            self.assertIn(val, txt_68)

    def test_ourense_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Ourense",
            "Orense",
            "Verín",
            "O Barco de Valdeorras",
            "O Carballiño",
            "Xinzo de Limia",
            "Barbadás",
            "Allariz",
            "Celanova",
            "Ribadavia",
        ):
            self.assertEqual(_canonicalize_territory(loc), "ourense", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "ourense", msg=loc)

        for ambig in ("Viana", "A Rúa", "Cea"):
            self.assertNotEqual(_canonicalize_territory(ambig), "ourense", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "ourense", msg=ambig)


class TestHuescaIngestionAndRetrieval(unittest.TestCase):
    """Regresión de ingesta, validación --strict, aliases y recuperación multi-tema para Huesca (#30)."""

    def test_huesca_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        report = validate_document(PROCESSED_DATA_DIR / "convenio_huesca.md", strict=True)
        self.assertTrue(report.passed, msg=report.model_dump_json(indent=2))
        self.assertEqual(report.error_count, 0)
        self.assertEqual(report.warning_count, 0)
        self.assertEqual(report.chunks_count, 78)
        self.assertEqual(report.pdf_decimals_count, 171)
        self.assertEqual(report.md_decimals_count, 171)

    def test_huesca_chunks_and_retriever_flags_2026(self) -> None:
        root = Path(__file__).resolve().parents[1]
        processed_dir = root / "data" / "processed"
        boundaries = json.loads((processed_dir / "boundaries_cache.json").read_text(encoding="utf-8"))
        hu_chunks = chunk_markdown_document(processed_dir / "convenio_huesca.md", boundaries_cache=boundaries)

        self.assertGreaterEqual(len(hu_chunks), 75)
        for ch in hu_chunks:
            self.assertEqual(ch.territorio, "huesca")
            self.assertEqual(ch.provincias_aplicables, ["huesca"])

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)

        def _to_doc(c, score: float = 0.85) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=c.chunk_id,
                score=score,
                rerank_score=score,
                text=c.text,
                source_file=c.source_file,
                capa_normativa=c.capa_normativa,
                territorio=c.territorio,
                subsector=c.subsector,
                norma_titulo=c.norma_titulo,
                tipo_contenido=c.tipo_contenido,
                articulo=c.articulo,
                titulo_o_capitulo=c.titulo_o_capitulo,
            )

        estatal_stubs = [
            RetrievedDocument(
                chunk_id="hu-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH funciones básicas",
                source_file="aleh_vi_estatal.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="hu-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]
        hu_pool = [_to_doc(c, 0.85) for c in hu_chunks] + estatal_stubs

        sel_69 = store.rerank_and_select_by_territory(
            candidates=hu_pool,
            query="Trabajo como cocinero en un hotel en Jaca (Huesca) en 2026. ¿Cuál es mi salario base mensual y anual en 2026, cuántas pagas extraordinarias anuales tengo, y qué importes corresponden en 2026 por plus de transporte, plus de puntualidad y productividad, y manutención?",
            territorios=["huesca"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_69 = "\n".join(d.text for d in sel_69)
        for val in ("1.298,39", "19.475,85", "3,72", "12,44", "22,90", "45,93"):
            self.assertIn(val, txt_69)

        sel_70 = store.rerank_and_select_by_territory(
            candidates=hu_pool,
            query="Soy camarero en un restaurante en Barbastro (Huesca) en 2026. ¿Cuál es mi salario base mensual y anual en 2026, cuál es la jornada anual y el descanso semanal, cuántos días de vacaciones tengo, y cómo se retribuyen la nocturnidad y las horas extraordinarias?",
            territorios=["huesca"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Sala, Bar)",
        )
        txt_70 = "\n".join(d.text for d in sel_70)
        for val in ("1.298,39", "19.475,85", "1.790", "25 %", "65 por 100"):
            self.assertIn(val, txt_70)

    def test_huesca_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Huesca",
            "Jaca",
            "Barbastro",
            "Monzón",
            "Fraga",
            "Sabiñánigo",
            "Binéfar",
            "Benasque",
            "Formigal",
            "Aínsa",
        ):
            self.assertEqual(_canonicalize_territory(loc), "huesca", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "huesca", msg=loc)

        for ambig in ("Campo", "Hecho", "Fiscal", "Casa"):
            self.assertNotEqual(_canonicalize_territory(ambig), "huesca", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "huesca", msg=ambig)


class TestTeruelIngestionAndRetrieval(unittest.TestCase):
    """Regresión de ingesta, validación --strict, aliases y recuperación multi-tema para Teruel (#31)."""

    def test_teruel_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        report = validate_document(PROCESSED_DATA_DIR / "convenio_teruel.md", strict=True)
        self.assertTrue(report.passed, msg=report.model_dump_json(indent=2))
        self.assertEqual(report.error_count, 0)
        self.assertEqual(report.warning_count, 0)
        self.assertEqual(report.chunks_count, 73)
        self.assertEqual(report.pdf_decimals_count, 25)
        self.assertEqual(report.md_decimals_count, 25)

    def test_teruel_chunks_and_retriever_flags_2025(self) -> None:
        root = Path(__file__).resolve().parents[1]
        processed_dir = root / "data" / "processed"
        boundaries = json.loads((processed_dir / "boundaries_cache.json").read_text(encoding="utf-8"))
        te_chunks = chunk_markdown_document(processed_dir / "convenio_teruel.md", boundaries_cache=boundaries)

        self.assertEqual(len(te_chunks), 73)
        for ch in te_chunks:
            self.assertEqual(ch.territorio, "teruel")
            self.assertEqual(ch.provincias_aplicables, ["teruel"])

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)

        def _to_doc(c, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=c.chunk_id,
                score=score,
                rerank_score=score,
                text=c.text,
                source_file=c.source_file,
                capa_normativa=c.capa_normativa,
                territorio=c.territorio,
                subsector=c.subsector,
                norma_titulo=c.norma_titulo,
                tipo_contenido=c.tipo_contenido,
                articulo=c.articulo,
                titulo_o_capitulo=c.titulo_o_capitulo,
            )

        estatal_stubs = [
            RetrievedDocument(
                chunk_id="te-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH funciones básicas",
                source_file="aleh_vi_estatal.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="te-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]
        te_pool = [
            _to_doc(
                c,
                0.90
                if "Artículo 14" in c.articulo
                else (
                    0.25
                    if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                    else 0.85
                ),
            )
            for c in te_chunks
        ] + estatal_stubs

        sel_71 = store.rerank_and_select_by_territory(
            candidates=te_pool,
            query="Trabajo como cocinero en un hotel en Alcañiz (Teruel). Según el convenio vigente publicado, ¿cuál es el salario base mensual en 2025, cuál es la jornada anual y el descanso semanal desde 2026, cuántas pagas extraordinarias anuales tengo y qué importes corresponden en 2025 por manutención y plus de transporte?",
            territorios=["teruel"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_71 = "\n".join(d.text for d in sel_71)
        for val in ("1084,80", "1.796", "dos días", "72,35", "2,67"):
            self.assertIn(val, txt_71)

        sel_72 = store.rerank_and_select_by_territory(
            candidates=te_pool,
            query="Soy camarero en un restaurante en Calamocha (Teruel). Según el convenio vigente publicado, ¿cuál es mi salario base mensual en 2025, cuántos días de vacaciones, asuntos propios y descanso adicionales tengo y cómo se retribuyen las horas extraordinarias, la nocturnidad y los domingos y festivos en 2025?",
            territorios=["teruel"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_72 = "\n".join(d.text for d in sel_72)
        for val in ("1084,80", "30 días", "asuntos propios", "12,27", "30%", "0,44"):
            self.assertIn(val, txt_72)

    def test_teruel_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Teruel",
            "Alcañiz",
            "Calamocha",
            "Calanda",
            "Utrillas",
            "Valderrobres",
            "Mora de Rubielos",
            "Albarracín",
            "Monreal del Campo",
            "Alfambra",
        ):
            self.assertEqual(_canonicalize_territory(loc), "teruel", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "teruel", msg=loc)

        for ambig in ("Andorra", "Mora", "Campo"):
            self.assertNotEqual(_canonicalize_territory(ambig), "teruel", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "teruel", msg=ambig)


class TestValladolidIngestionAndRetrieval(unittest.TestCase):
    """Regresión de ingesta, validación --strict, aliases y recuperación multi-tema para Valladolid (#32)."""

    def test_valladolid_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        base_report = validate_document(PROCESSED_DATA_DIR / "convenio_valladolid.md", strict=True)
        mod_report = validate_document(
            PROCESSED_DATA_DIR / "convenio_valladolid_modificacion_2025.md", strict=True
        )
        self.assertTrue(base_report.passed, msg=base_report.model_dump_json(indent=2))
        self.assertEqual(base_report.error_count, 0)
        self.assertEqual(base_report.warning_count, 0)
        self.assertEqual(base_report.chunks_count, 100)
        self.assertEqual(base_report.pdf_decimals_count, 78)
        self.assertEqual(base_report.md_decimals_count, 79)

        self.assertTrue(mod_report.passed, msg=mod_report.model_dump_json(indent=2))
        self.assertEqual(mod_report.error_count, 0)
        self.assertEqual(mod_report.warning_count, 0)
        self.assertEqual(mod_report.chunks_count, 16)
        self.assertEqual(mod_report.pdf_decimals_count, 4)
        self.assertEqual(mod_report.md_decimals_count, 4)

    def test_valladolid_chunks_and_retriever_flags_2026(self) -> None:
        root = Path(__file__).resolve().parents[1]
        processed_dir = root / "data" / "processed"
        boundaries = json.loads((processed_dir / "boundaries_cache.json").read_text(encoding="utf-8"))
        va_chunks = chunk_markdown_document(processed_dir / "convenio_valladolid.md", boundaries_cache=boundaries)
        mod_chunks = chunk_markdown_document(
            processed_dir / "convenio_valladolid_modificacion_2025.md", boundaries_cache=boundaries
        )

        self.assertEqual(len(va_chunks), 100)
        self.assertEqual(len(mod_chunks), 16)
        for ch in va_chunks + mod_chunks:
            self.assertEqual(ch.territorio, "valladolid")
            self.assertEqual(ch.provincias_aplicables, ["valladolid"])

        table_arts = [c.articulo for c in va_chunks if c.tipo_contenido == "tabla_salarial"]
        for expected_area in (
            "AREA FUNCIONAL PRIMERA",
            "AREA FUNCIONAL SEGUNDA",
            "AREA FUNCIONAL TERCERA",
            "AREA FUNCIONAL CUARTA",
            "AREA FUNCIONAL QUINTA",
            "AREA FUNCIONAL SEXTA",
            "SALARIO Otros puestos",
            "PLUS DE MANUTENCIÓN",
        ):
            self.assertTrue(any(expected_area in a for a in table_arts), msg=expected_area)

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)

        def _to_doc(c, score: float = 0.85) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=c.chunk_id,
                score=score,
                rerank_score=score,
                text=c.text,
                source_file=c.source_file,
                capa_normativa=c.capa_normativa,
                territorio=c.territorio,
                subsector=c.subsector,
                norma_titulo=c.norma_titulo,
                tipo_contenido=c.tipo_contenido,
                articulo=c.articulo,
                titulo_o_capitulo=c.titulo_o_capitulo,
            )

        estatal_stubs = [
            RetrievedDocument(
                chunk_id="va-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH funciones básicas",
                source_file="aleh_vi_estatal.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="va-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]
        va_pool = [_to_doc(c, 0.85) for c in (va_chunks + mod_chunks)] + estatal_stubs

        sel_73 = store.rerank_and_select_by_territory(
            candidates=va_pool,
            query="Trabajo como cocinero en un hotel en Laguna de Duero (Valladolid). Para 2026, ¿cuál es el salario base mensual y anual, cuál es la jornada máxima anual, cuántos días de vacaciones me corresponden, cuántas pagas extraordinarias hay y cómo se calcula la hora extraordinaria?",
            territorios=["valladolid"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_73 = "\n".join(d.text for d in sel_73)
        for val in ("1.206,26", "16.887,64", "1.782", "40%", "Artículo 6"):
            self.assertIn(val, txt_73)

        sel_74 = store.rerank_and_select_by_territory(
            candidates=va_pool,
            query="Soy camarero en un restaurante en Medina del Campo (Valladolid). Para 2026, ¿qué salario base mensual y anual me corresponde, cuántos días de descanso semanal tengo, cuánto es el plus de manutención corregido y cómo se retribuye la nocturnidad?",
            territorios=["valladolid"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_74 = "\n".join(d.text for d in sel_74)
        for val in ("1.206,26", "16.887,64", "dos días ininterrumpidos", "600,00", "25%", "50,70"):
            self.assertIn(val, txt_74)

    def test_valladolid_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Valladolid",
            "Laguna de Duero",
            "Arroyo de la Encomienda",
            "Medina del Campo",
            "Tordesillas",
            "Peñafiel",
            "Olmedo",
            "Simancas",
            "Zaratán",
            "Medina de Rioseco",
        ):
            self.assertEqual(_canonicalize_territory(loc), "valladolid", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "valladolid", msg=loc)

        for ambig in ("Tudela", "Medina", "Portillo", "Laguna", "Arroyo", "Rueda", "Viana"):
            self.assertNotEqual(_canonicalize_territory(ambig), "valladolid", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "valladolid", msg=ambig)


class TestSalamancaIngestionAndRetrieval(unittest.TestCase):
    """Regresión de ingesta, validación --strict, aliases y recuperación multi-tema para Salamanca (#33)."""

    def test_salamanca_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        base_report = validate_document(PROCESSED_DATA_DIR / "convenio_salamanca.md", strict=True)
        tablas_report = validate_document(
            PROCESSED_DATA_DIR / "convenio_salamanca_tablas_2026.md", strict=True
        )
        self.assertTrue(base_report.passed, msg=base_report.model_dump_json(indent=2))
        self.assertEqual(base_report.error_count, 0)
        self.assertEqual(base_report.warning_count, 0)
        self.assertEqual(base_report.chunks_count, 84)
        self.assertEqual(base_report.pdf_decimals_count, 13)
        self.assertEqual(base_report.md_decimals_count, 13)

        self.assertTrue(tablas_report.passed, msg=tablas_report.model_dump_json(indent=2))
        self.assertEqual(tablas_report.error_count, 0)
        self.assertEqual(tablas_report.warning_count, 0)
        self.assertEqual(tablas_report.chunks_count, 8)
        self.assertEqual(tablas_report.pdf_decimals_count, 0)
        self.assertEqual(tablas_report.md_decimals_count, 52)

    def test_salamanca_chunks_and_retriever_flags_2026(self) -> None:
        root = Path(__file__).resolve().parents[1]
        processed_dir = root / "data" / "processed"
        boundaries = json.loads((processed_dir / "boundaries_cache.json").read_text(encoding="utf-8"))
        sa_chunks = chunk_markdown_document(processed_dir / "convenio_salamanca.md", boundaries_cache=boundaries)
        tablas_chunks = chunk_markdown_document(
            processed_dir / "convenio_salamanca_tablas_2026.md", boundaries_cache=boundaries
        )

        self.assertEqual(len(sa_chunks), 84)
        self.assertEqual(len(tablas_chunks), 8)
        for ch in sa_chunks + tablas_chunks:
            self.assertEqual(ch.territorio, "salamanca")
            self.assertEqual(ch.provincias_aplicables, ["salamanca"])

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)

        def _to_doc(c, score: float = 0.85) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=c.chunk_id,
                score=score,
                rerank_score=score,
                text=c.text,
                source_file=c.source_file,
                capa_normativa=c.capa_normativa,
                territorio=c.territorio,
                subsector=c.subsector,
                norma_titulo=c.norma_titulo,
                tipo_contenido=c.tipo_contenido,
                articulo=c.articulo,
                titulo_o_capitulo=c.titulo_o_capitulo,
            )

        estatal_stubs = [
            RetrievedDocument(
                chunk_id="sa-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH funciones básicas",
                source_file="aleh_vi_estatal.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="sa-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]
        sa_pool = [
            _to_doc(c, 0.25 if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3.")) else 0.85)
            for c in (sa_chunks + tablas_chunks)
        ] + estatal_stubs

        sel_75 = store.rerank_and_select_by_territory(
            candidates=sa_pool,
            query="Trabajo como cocinero en un hotel de 4 estrellas en Béjar (Salamanca). En 2026, ¿cuál es el salario base mensual provisional con la subida del 2,9% a cuenta, cuántas pagas extraordinarias tengo, qué importes corresponden por plus de transporte y manutención en 2026 y cuál es el plus mensual si se reduce el descanso semanal en centros de hasta 12 trabajadores?",
            territorios=["salamanca"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_75 = "\n".join(d.text for d in sel_75)
        for val in ("1265,67", "15 de junio", "44,25", "25,15", "36,02", "CATEGORÍA 4"):
            self.assertIn(val, txt_75)

        sel_76 = store.rerank_and_select_by_territory(
            candidates=sa_pool,
            query="Soy camarero en un restaurante de 2 tenedores en Santa Marta de Tormes (Salamanca). En 2026, ¿cuál es mi salario base mensual provisional, cuál es la jornada anual y los días de vacaciones, y cómo se retribuyen las horas extraordinarias y el plus de nocturnidad?",
            territorios=["salamanca"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_76 = "\n".join(d.text for d in sel_76)
        for val in ("1255,38", "1.784", "30 días naturales", "80 por 100", "25 por 100", "CATEGORÍA 2"):
            self.assertIn(val, txt_76)

    def test_salamanca_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Salamanca",
            "Béjar",
            "Ciudad Rodrigo",
            "Santa Marta de Tormes",
            "Villamayor",
            "Carbajosa de la Sagrada",
            "Peñaranda de Bracamonte",
            "Guijuelo",
            "Alba de Tormes",
            "La Alberca",
        ):
            self.assertEqual(_canonicalize_territory(loc), "salamanca", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "salamanca", msg=loc)

        for ambig in ("Santa Marta", "Alba", "Alberca", "Fuentes", "Villares", "Sierra"):
            self.assertNotEqual(_canonicalize_territory(ambig), "salamanca", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "salamanca", msg=ambig)


class TestBurgosIngestionAndRetrieval(unittest.TestCase):
    """Regresión de ingesta, validación --strict, aliases y recuperación multi-tema para Burgos (#34)."""

    def test_burgos_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        base_report = validate_document(PROCESSED_DATA_DIR / "convenio_burgos.md", strict=True)
        mod_report = validate_document(
            PROCESSED_DATA_DIR / "convenio_burgos_modificacion_2025.md", strict=True
        )
        tablas_report = validate_document(
            PROCESSED_DATA_DIR / "convenio_burgos_tablas_2026.md", strict=True
        )
        for rep, exp_chunks, exp_pdf, exp_md in (
            (base_report, 54, 23, 23),
            (mod_report, 1, 1, 1),
            (tablas_report, 8, 3, 57),
        ):
            self.assertTrue(rep.passed, msg=rep.model_dump_json(indent=2))
            self.assertEqual(rep.error_count, 0)
            self.assertEqual(rep.warning_count, 0)
            self.assertEqual(rep.chunks_count, exp_chunks)
            self.assertEqual(rep.pdf_decimals_count, exp_pdf)
            self.assertEqual(rep.md_decimals_count, exp_md)

    def test_burgos_chunks_and_retriever_flags_2026(self) -> None:
        root = Path(__file__).resolve().parents[1]
        processed_dir = root / "data" / "processed"
        boundaries = json.loads((processed_dir / "boundaries_cache.json").read_text(encoding="utf-8"))
        bu_chunks = chunk_markdown_document(processed_dir / "convenio_burgos.md", boundaries_cache=boundaries)
        mod_chunks = chunk_markdown_document(
            processed_dir / "convenio_burgos_modificacion_2025.md", boundaries_cache=boundaries
        )
        tablas_chunks = chunk_markdown_document(
            processed_dir / "convenio_burgos_tablas_2026.md", boundaries_cache=boundaries
        )

        self.assertEqual(len(bu_chunks), 54)
        self.assertEqual(len(mod_chunks), 1)
        self.assertEqual(len(tablas_chunks), 8)
        for ch in bu_chunks + mod_chunks + tablas_chunks:
            self.assertEqual(ch.territorio, "burgos")
            self.assertEqual(ch.provincias_aplicables, ["burgos"])

        table_arts = [c.articulo for c in tablas_chunks if c.tipo_contenido == "tabla_salarial"]
        for expected_area in (
            "ÁREA FUNCIONAL PRIMERA",
            "ÁREA FUNCIONAL SEGUNDA",
            "ÁREA FUNCIONAL TERCERA",
            "ÁREA FUNCIONAL CUARTA",
            "ÁREA FUNCIONAL QUINTA",
            "ÁREA FUNCIONAL SEXTA",
        ):
            self.assertTrue(any(expected_area in a for a in table_arts), msg=expected_area)

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)

        def _to_doc(c, score: float = 0.85) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=c.chunk_id,
                score=score,
                rerank_score=score,
                text=c.text,
                source_file=c.source_file,
                capa_normativa=c.capa_normativa,
                territorio=c.territorio,
                subsector=c.subsector,
                norma_titulo=c.norma_titulo,
                tipo_contenido=c.tipo_contenido,
                articulo=c.articulo,
                titulo_o_capitulo=c.titulo_o_capitulo,
            )

        estatal_stubs = [
            RetrievedDocument(
                chunk_id="bu-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH funciones básicas",
                source_file="aleh_vi_estatal.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="bu-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]
        bu_pool = [
            _to_doc(c, 0.25 if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3.")) else 0.85)
            for c in (bu_chunks + mod_chunks + tablas_chunks)
        ] + estatal_stubs

        sel_77 = store.rerank_and_select_by_territory(
            candidates=bu_pool,
            query="Trabajo como cocinero en un hotel en Aranda de Duero (Burgos). En 2026, ¿cuál es mi salario base mensual y anual, cuánto importa la paga del sector, el plus de transporte mensual, cuántas pagas extraordinarias anuales tengo y cuál es el suplemento por manutención o gastos de locomoción en 2026?",
            territorios=["burgos"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_77 = "\n".join(d.text for d in sel_77)
        for val in ("1.310,33", "18.344,62", "1.201,45", "61,42", "0,27"):
            self.assertIn(val, txt_77)

        sel_78 = store.rerank_and_select_by_territory(
            candidates=bu_pool,
            query="Soy camarero en un restaurante en Miranda de Ebro (Burgos). En 2026, ¿qué salario base mensual y anual me corresponde, cuál es la jornada anual, el descanso semanal y los días de vacaciones, y cómo se retribuyen las horas extraordinarias y la nocturnidad?",
            territorios=["burgos"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_78 = "\n".join(d.text for d in sel_78)
        for val in ("1.310,33", "18.344,62", "1.774", "día y medio", "31", "75%", "25%"):
            self.assertIn(val, txt_78)

    def test_burgos_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Burgos",
            "Miranda de Ebro",
            "Aranda de Duero",
            "Briviesca",
            "Medina de Pomar",
            "Villarcayo",
            "Valle de Mena",
            "Lerma",
            "Roa",
            "Salas de los Infantes",
        ):
            self.assertEqual(_canonicalize_territory(loc), "burgos", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "burgos", msg=loc)

        for ambig in ("Medina", "Miranda", "Aranda", "Silos", "Sierra", "Oña"):
            self.assertNotEqual(_canonicalize_territory(ambig), "burgos", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "burgos", msg=ambig)


class TestAvilaIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Ávila (BOP 158/2026)."""

    def test_avila_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        rep = validate_document(PROCESSED_DATA_DIR / "convenio_avila.md", strict=True)
        self.assertTrue(rep.passed, msg=rep.model_dump_json(indent=2))
        self.assertEqual(rep.error_count, 0)
        self.assertEqual(rep.warning_count, 0)
        self.assertEqual(rep.chunks_count, 78)
        self.assertEqual(rep.pdf_decimals_count, 56)
        self.assertEqual(rep.md_decimals_count, 56)

    def test_avila_chunks_and_retriever_selection(self) -> None:
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        chunks = [c for c in chunk_all_processed_documents() if c.source_file == "convenio_avila.md"]
        self.assertEqual(len(chunks), 78)

        def _to_doc(chunk, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        estatal_stubs = [
            RetrievedDocument(
                chunk_id="av-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH áreas funcionales y grupos profesionales",
                source_file="aleh_vi_base_2023.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="av-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]
        av_pool = [
            _to_doc(c, 0.25 if any(k in c.articulo for k in ("Preámbulo", "Articulo 1.", "Artículo 2.", "Artículo 3.")) else 0.85)
            for c in chunks
        ] + estatal_stubs

        sel_81 = store.rerank_and_select_by_territory(
            candidates=av_pool,
            query="Trabajo como cocinero en un hotel en Arévalo (Ávila). En 2026, ¿cuál es mi salario base mensual y anual, cuántas pagas extraordinarias tengo al año y cuándo se abonan, qué importe corresponde por manutención en especie y cuál es la cuantía anual de cada cuatrienio de antigüedad?",
            territorios=["avila"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_81 = "\n".join(d.text for d in sel_81)
        for val in ("1.270,51", "17.787,14", "dos gratificaciones extraordinarias", "2,55", "301,23"):
            self.assertIn(val, txt_81)

        sel_82 = store.rerank_and_select_by_territory(
            candidates=av_pool,
            query="Soy camarero en un restaurante en Arenas de San Pedro (Ávila). En 2026, ¿qué salario base mensual y anual me corresponde, cuál es la jornada máxima anual, el descanso semanal y los días de vacaciones, y cómo se retribuyen las horas extraordinarias y el plus de nocturnidad?",
            territorios=["avila"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_82 = "\n".join(d.text for d in sel_82)
        for val in ("1.270,51", "17.787,14", "1.792", "día y medio", "treinta días naturales", "25%"):
            self.assertIn(val, txt_82)

        from src.graph.nodes import AiHorecaGraphNodes, LegalCitation, LegalSynthesisSchema

        aud_rep = AiHorecaGraphNodes._audit_numerical_and_citation_fidelity(
            LegalSynthesisSchema(
                jerarquia_normativa_aplicada="Convenio Colectivo de Hostelería de Ávila",
                respuesta_final_markdown=(
                    "Según el Art. 23.º y el Anexo I (17.787,14 € / 1.792 horas), "
                    "el valor mínimo de la hora ordinaria/extra es 9,93 € brutos/hora."
                ),
                citas_normativas=[
                    LegalCitation(
                        capa_normativa="convenio_provincial",
                        norma="Convenio Ávila",
                        articulo_o_tabla="Art. 23.º",
                        extracto_clave="1.792 horas",
                    )
                ],
            ),
            sel_82,
            user_query="hora extra",
            expected_territorio="avila",
        )
        self.assertEqual(aud_rep.unverified_numbers, [], msg=aud_rep.model_dump())
        self.assertTrue(aud_rep.passed, msg=aud_rep.model_dump())

    def test_avila_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Ávila",
            "Arévalo",
            "Arenas de San Pedro",
            "Las Navas del Marqués",
            "Candeleda",
            "Sotillo de la Adrada",
            "El Tiemblo",
            "Cebreros",
            "El Barco de Ávila",
            "Piedrahíta",
        ):
            self.assertEqual(_canonicalize_territory(loc), "avila", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "avila", msg=loc)

        for ambig in ("Sotillo", "Casillas", "Burguillos", "Navas", "Arenas"):
            self.assertNotEqual(_canonicalize_territory(ambig), "avila", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "avila", msg=ambig)


class TestSegoviaIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Segovia (BOP 29/2023)."""

    def test_segovia_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        rep = validate_document(PROCESSED_DATA_DIR / "convenio_segovia.md", strict=True)
        self.assertTrue(rep.passed, msg=rep.model_dump_json(indent=2))
        self.assertEqual(rep.error_count, 0)
        self.assertEqual(rep.warning_count, 0)
        self.assertEqual(rep.chunks_count, 111)
        self.assertEqual(rep.pdf_decimals_count, 55)
        self.assertEqual(rep.md_decimals_count, 55)

    def test_segovia_chunks_and_retriever_selection(self) -> None:
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        chunks = [c for c in chunk_all_processed_documents() if c.source_file == "convenio_segovia.md"]
        self.assertEqual(len(chunks), 111)

        def _to_doc(chunk, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        estatal_stubs = [
            RetrievedDocument(
                chunk_id="sg-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH áreas funcionales y grupos profesionales",
                source_file="aleh_vi_base_2023.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="sg-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]
        sg_pool = [
            _to_doc(c, 0.25 if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Art. 2.", "Art. 3.")) else 0.85)
            for c in chunks
        ] + estatal_stubs

        sel_79 = store.rerank_and_select_by_territory(
            candidates=sg_pool,
            query="Trabajo como cocinero en un hotel en Cuéllar (Segovia). En 2026, ¿cuál es mi salario base mensual y anual, cuántas pagas extraordinarias tengo al año y cuándo se abonan, qué importe mensual en metálico corresponde por manutención y alojamiento y cuánto importa la paga por cumplir 10 años de antigüedad?",
            territorios=["segovia"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_79 = "\n".join(d.text for d in sel_79)
        for val in ("1.274,58", "17.844,16", "15 de julio", "47 euros", "15 euros", "10 años"):
            self.assertIn(val, txt_79)

        sel_80 = store.rerank_and_select_by_territory(
            candidates=sg_pool,
            query="Soy camarero en un restaurante en El Espinar (Segovia). En 2026, ¿qué salario base mensual y anual me corresponde, cuál es la jornada anual máxima, el descanso semanal y los días de vacaciones, y cómo se retribuyen las horas extraordinarias y la nocturnidad?",
            territorios=["segovia"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_80 = "\n".join(d.text for d in sel_80)
        for val in ("1.274,58", "17.844,16", "1.792", "día y medio", "treinta y un días naturales", "75%", "25%"):
            self.assertIn(val, txt_80)

    def test_segovia_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Segovia",
            "Cuéllar",
            "El Espinar",
            "Real Sitio de San Ildefonso",
            "Palazuelos de Eresma",
            "Cantalejo",
            "Nava de la Asunción",
            "Carbonero el Mayor",
            "Riaza",
            "Sepúlveda",
            "Pedraza",
            "Coca",
        ):
            self.assertEqual(_canonicalize_territory(loc), "segovia", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "segovia", msg=loc)

        for ambig in ("San Rafael", "La Granja", "San Ildefonso", "Nava", "Sierra"):
            self.assertNotEqual(_canonicalize_territory(ambig), "segovia", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "segovia", msg=ambig)


class TestZamoraIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Zamora (BOP 67/2022)."""

    def test_zamora_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        rep = validate_document(PROCESSED_DATA_DIR / "convenio_zamora.md", strict=True)
        self.assertTrue(rep.passed, msg=rep.model_dump_json(indent=2))
        self.assertEqual(rep.error_count, 0)
        self.assertEqual(rep.warning_count, 0)
        self.assertEqual(rep.chunks_count, 56)
        self.assertEqual(rep.pdf_decimals_count, 4)
        self.assertEqual(rep.md_decimals_count, 52)

    def test_zamora_chunks_and_retriever_selection(self) -> None:
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        chunks = [c for c in chunk_all_processed_documents() if c.source_file == "convenio_zamora.md"]
        self.assertEqual(len(chunks), 56)

        def _to_doc(chunk, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        estatal_stubs = [
            RetrievedDocument(
                chunk_id="za-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH áreas funcionales y grupos profesionales",
                source_file="aleh_vi_base_2023.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="za-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]
        za_pool = [
            _to_doc(c, 0.25 if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Art. 2.", "Art. 3.")) else 0.85)
            for c in chunks
        ] + estatal_stubs

        sel_83 = store.rerank_and_select_by_territory(
            candidates=za_pool,
            query="Trabajo como cocinero en un hotel en Benavente (Zamora). En 2026, ¿cuál es mi salario base mensual y anual, cuántas pagas extraordinarias tengo al año y cuándo se abonan, cómo se calcula la antigüedad para contratados desde agosto de 2014 y cómo funciona la manutención?",
            territorios=["zamora"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_83 = "\n".join(d.text for d in sel_83)
        for val in ("1.212,31", "16.972,34", "15 de Julio", "1 de agosto de 2014", "14,00 a 16,00"):
            self.assertIn(val, txt_83)

        sel_84 = store.rerank_and_select_by_territory(
            candidates=za_pool,
            query="Soy camarero en un restaurante en Puebla de Sanabria (Zamora). En 2026, ¿qué salario base mensual y anual me corresponde, cuál es la jornada laboral semanal, el descanso semanal, los días de vacaciones y asuntos propios para fijos, y cómo se compensan los festivos trabajados y la nocturnidad?",
            territorios=["zamora"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_84 = "\n".join(d.text for d in sel_84)
        for val in ("1.212,31", "16.972,34", "cuarenta", "día y medio", "34 días naturales", "3 días", "75 por", "25 por"):
            self.assertIn(val, txt_84)

    def test_zamora_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Zamora",
            "Benavente",
            "Morales del Vino",
            "Villaralbo",
            "Villalpando",
            "Puebla de Sanabria",
            "Fermoselle",
            "Bermillo de Sayago",
            "Alcañices",
            "Fuentesaúco",
        ):
            self.assertEqual(_canonicalize_territory(loc), "zamora", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "zamora", msg=loc)

        for ambig in ("Toro", "Morales", "Sanabria", "Vega", "Fuentes"):
            self.assertNotEqual(_canonicalize_territory(ambig), "zamora", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "zamora", msg=ambig)


class TestPalenciaIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Palencia (BOP 6/2023 + BOP 32/2026)."""

    def test_palencia_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        for fn, expected_chunks, expected_pdf_dec, expected_md_dec in (
            ("convenio_palencia.md", 67, 10, 84),
            ("convenio_palencia_modificacion_2026.md", 6, 21, 21),
        ):
            rep = validate_document(PROCESSED_DATA_DIR / fn, strict=True)
            self.assertTrue(rep.passed, msg=f"{fn}: {rep.model_dump_json(indent=2)}")
            self.assertEqual(rep.error_count, 0, msg=fn)
            self.assertEqual(rep.warning_count, 0, msg=fn)
            self.assertEqual(rep.chunks_count, expected_chunks, msg=fn)
            self.assertEqual(rep.pdf_decimals_count, expected_pdf_dec, msg=fn)
            self.assertEqual(rep.md_decimals_count, expected_md_dec, msg=fn)

    def test_palencia_chunks_and_retriever_selection(self) -> None:
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        all_chunks = chunk_all_processed_documents()
        pa_chunks = [
            c
            for c in all_chunks
            if c.source_file in {"convenio_palencia.md", "convenio_palencia_modificacion_2026.md"}
        ]
        self.assertEqual(len(pa_chunks), 73)

        def _to_doc(chunk, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        estatal_stubs = [
            RetrievedDocument(
                chunk_id="pa-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH áreas funcionales y grupos profesionales",
                source_file="aleh_vi_base_2023.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="pa-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]
        pa_pool = [
            _to_doc(c, 0.25 if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Art. 2.", "Art. 3.")) else 0.85)
            for c in pa_chunks
        ] + estatal_stubs

        sel_85 = store.rerank_and_select_by_territory(
            candidates=pa_pool,
            query="Trabajo como cocinero en un hotel en Aguilar de Campoo (Palencia). En 2026, ¿qué salario base mensual y anual me corresponde (y aplica distinción por categoría de establecimiento?), cuántas pagas extraordinarias hay y cuándo se pagan, cuánto es el plus de manutención en 2026 y qué plus compensatorio de formación existe?",
            territorios=["palencia"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_85 = "\n".join(d.text for d in sel_85)
        for val in ("1.385,21", "19.392,94", "15 de julio", "49,50", "25 euros"):
            self.assertIn(val, txt_85)

        sel_86 = store.rerank_and_select_by_territory(
            candidates=pa_pool,
            query="Soy camarero en un restaurante en Venta de Baños (Palencia). En 2026, ¿cuál es mi salario base mensual y anual, la jornada anual y semanal (incluyendo el descanso de bocadillo), los días de vacaciones, cómo se pagan los festivos no disfrutados y la nocturnidad, y si el convenio incorpora medidas LGTBI?",
            territorios=["palencia"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_86 = "\n".join(d.text for d in sel_86)
        for val in ("1.256,06", "17.584,87", "1.796 horas", "20 minutos", "treinta y un días", "85,00", "25%", "LGTBI"):
            self.assertIn(val, txt_86)

    def test_palencia_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Palencia",
            "Aguilar de Campoo",
            "Guardo",
            "Venta de Baños",
            "Villamuriel de Cerrato",
            "Saldaña",
            "Carrión de los Condes",
            "Cervera de Pisuerga",
            "Herrera de Pisuerga",
            "Frómista",
        ):
            self.assertEqual(_canonicalize_territory(loc), "palencia", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "palencia", msg=loc)

        for ambig in ("Dueñas", "Herrera", "Cervera", "Paredes", "Cisneros"):
            self.assertNotEqual(_canonicalize_territory(ambig), "palencia", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "palencia", msg=ambig)


class TestSoriaIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Soria 2026-2029 (BOP 105/2026)."""

    def test_soria_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        rep = validate_document(PROCESSED_DATA_DIR / "convenio_soria.md", strict=True)
        self.assertTrue(rep.passed, msg=f"convenio_soria.md: {rep.model_dump_json(indent=2)}")
        self.assertEqual(rep.error_count, 0)
        self.assertEqual(rep.warning_count, 0)
        self.assertEqual(rep.chunks_count, 64)
        self.assertEqual(rep.pdf_decimals_count, 238)
        self.assertEqual(rep.md_decimals_count, 238)

    def test_soria_chunks_and_retriever_selection(self) -> None:
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        all_chunks = chunk_all_processed_documents()
        so_chunks = [c for c in all_chunks if c.source_file == "convenio_soria.md"]
        self.assertEqual(len(so_chunks), 64)

        so_full_text = "\n".join(c.text for c in so_chunks)
        for val in ("1.298,44", "18.178,16", "39,24", "28,60"):
            self.assertIn(val, so_full_text)

        def _to_doc(chunk, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        estatal_stubs = [
            RetrievedDocument(
                chunk_id="so-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH áreas funcionales y grupos profesionales",
                source_file="aleh_vi_base_2023.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="so-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]

        q87 = "Trabajo como cocinero en un hotel en Almazán (Soria). En 2026, ¿qué salario base mensual y anual me corresponde, cuántas pagas extraordinarias hay y cuándo se abonan, cómo se calcula la antigüedad para contratados desde 2015, cuánto es la manutención en 2026 y qué plus compensatorio de formación existe?"
        q87_targets = ("Artículo 12.", "Artículo 15.", "Artículo 16.", "Artículo 31.", "Artículo 39.")
        so_pool_87 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (0.90 if any(k in c.articulo for k in q87_targets) else 0.80),
            )
            for c in so_chunks
        ] + estatal_stubs

        sel_87 = store.rerank_and_select_by_territory(
            candidates=so_pool_87,
            query=q87,
            territorios=["soria"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_87 = "\n".join(d.text for d in sel_87)
        for val in ("1.298,44", "18.178,16", "1 de julio", "23 de diciembre", "39,24", "20 euros", "25%"):
            self.assertIn(val, txt_87)

        q88 = "Soy camarero en un restaurante en El Burgo de Osma (Soria). En 2026, ¿cuál es mi salario base mensual y anual, la jornada anual y semanal, el descanso semanal, los días de vacaciones, cómo se compensan los festivos trabajados, la nocturnidad y cuánto es la indemnización por ropa de trabajo en 2026?"
        q88_targets = ("Artículo 6.", "Artículo 7.", "Artículo 8.", "Artículo 18.", "Artículo 27.", "ÁREA FUNCIONAL TERCERA")
        so_pool_88 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (0.90 if any(k in c.articulo for k in q88_targets) else 0.80),
            )
            for c in so_chunks
        ] + estatal_stubs

        sel_88 = store.rerank_and_select_by_territory(
            candidates=so_pool_88,
            query=q88,
            territorios=["soria"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_88 = "\n".join(d.text for d in sel_88)
        for val in ("1.298,44", "18.178,16", "1.780", "31 días", "25%", "28,60"):
            self.assertIn(val, txt_88)

    def test_soria_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Soria",
            "Almazán",
            "El Burgo de Osma",
            "Ólvega",
            "Ágreda",
            "San Esteban de Gormaz",
            "San Leonardo de Yagüe",
            "Covaleda",
            "Golmayo",
            "Medinaceli",
        ):
            self.assertEqual(_canonicalize_territory(loc), "soria", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "soria", msg=loc)

        for ambig in ("El Burgo", "San Esteban", "San Leonardo", "Arcos", "Berlanga"):
            self.assertNotEqual(_canonicalize_territory(ambig), "soria", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "soria", msg=ambig)


class TestToledoIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Toledo 2026-2027 (BOP 196/2026)."""

    def test_toledo_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        rep = validate_document(PROCESSED_DATA_DIR / "convenio_toledo.md", strict=True)
        self.assertTrue(rep.passed, msg=f"convenio_toledo.md: {rep.model_dump_json(indent=2)}")
        self.assertEqual(rep.error_count, 0)
        self.assertEqual(rep.warning_count, 0)
        self.assertEqual(rep.chunks_count, 96)
        self.assertEqual(rep.pdf_decimals_count, 555)
        self.assertEqual(rep.md_decimals_count, 555)

    def test_toledo_chunks_and_retriever_selection(self) -> None:
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        all_chunks = chunk_all_processed_documents()
        to_chunks = [c for c in all_chunks if c.source_file == "convenio_toledo.md"]
        self.assertEqual(len(to_chunks), 96)

        anexo_v_chunks = [c for c in to_chunks if "ANEXO V —" in c.titulo_o_capitulo]
        self.assertTrue(anexo_v_chunks)
        anexo_v_text = "\n".join(c.text for c in anexo_v_chunks)
        for val in ("1.289,89", "1.278,74", "33,50", "4,18", "80,01", "8,77"):
            self.assertIn(val, anexo_v_text)
        for c in anexo_v_chunks:
            self.assertNotIn("ANEXO IV", c.titulo_o_capitulo)
            self.assertNotIn("ANEXO VI", c.titulo_o_capitulo)

        def _to_doc(chunk, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        estatal_stubs = [
            RetrievedDocument(
                chunk_id="to-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH áreas funcionales y grupos profesionales",
                source_file="aleh_vi_base_2023.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="to-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]

        q89 = "Trabajo como cocinero en un hotel de 4 estrellas en Talavera de la Reina (Toledo). En el segundo semestre de 2026 (diciembre 2026), ¿qué grupo de establecimiento y nivel salarial me corresponde, cuál es mi salario base mensual, el plus convenio y el plus de transporte, cuántas pagas extraordinarias tengo y cómo funciona la manutención?"
        to_pool_89 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(
                        k in c.articulo
                        for k in ("Artículo 41.", "Artículo 42.", "Artículo 45.", "Artículo 47.")
                    )
                    else 0.85
                ),
            )
            for c in to_chunks
        ] + estatal_stubs

        sel_89 = store.rerank_and_select_by_territory(
            candidates=to_pool_89,
            query=q89,
            territorios=["toledo"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_89 = "\n".join(d.text for d in sel_89)
        for val in ("1.289,89", "33,50", "4,18", "Hoteles de 4 estrellas", "Cocinero"):
            self.assertIn(val, txt_89)

        q90 = "Soy camarero en un restaurante de 2 tenedores en Illescas (Toledo). En diciembre de 2026, ¿qué grupo de establecimiento, nivel salarial y salario base mensual me corresponden, cuál es la jornada anual, cómo se compensan los festivos trabajados y la nocturnidad, y si el convenio incorpora protocolo LGTBI?"
        to_pool_90 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(
                        k in c.articulo
                        for k in (
                            "Artículo 26.",
                            "Artículo 32.",
                            "Artículo 43.",
                            "Artículo 62.",
                        )
                    )
                    else 0.85
                ),
            )
            for c in to_chunks
        ] + estatal_stubs

        sel_90 = store.rerank_and_select_by_territory(
            candidates=to_pool_90,
            query=q90,
            territorios=["toledo"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_90 = "\n".join(d.text for d in sel_90)
        for val in ("1.278,74", "1.788", "80,01", "8,77", "LGTBI", "Restaurantes de 3 y 2 tenedores"):
            self.assertIn(val, txt_90)

    def test_toledo_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Toledo",
            "Talavera de la Reina",
            "Illescas",
            "Seseña",
            "Torrijos",
            "Ocaña",
            "Fuensalida",
            "Sonseca",
            "Quintanar de la Orden",
            "Bargas",
        ):
            self.assertEqual(_canonicalize_territory(loc), "toledo", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "toledo", msg=loc)

        for ambig in ("Quintanar", "Talavera", "Puebla", "Corral", "Mora"):
            self.assertNotEqual(_canonicalize_territory(ambig), "toledo", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "toledo", msg=ambig)


class TestCiudadRealIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Ciudad Real 2025-2027 (BOP 133 y 157/2026)."""

    def test_ciudad_real_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        rep = validate_document(PROCESSED_DATA_DIR / "convenio_ciudad_real.md", strict=True)
        self.assertTrue(rep.passed, msg=f"convenio_ciudad_real.md: {rep.model_dump_json(indent=2)}")
        self.assertEqual(rep.error_count, 0)
        self.assertEqual(rep.warning_count, 0)
        self.assertEqual(rep.chunks_count, 85)
        self.assertEqual(rep.pdf_decimals_count, 36)
        self.assertEqual(rep.md_decimals_count, 36)

    def test_ciudad_real_chunks_and_retriever_selection(self) -> None:
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        all_chunks = chunk_all_processed_documents()
        cr_chunks = [c for c in all_chunks if c.source_file == "convenio_ciudad_real.md"]
        self.assertEqual(len(cr_chunks), 85)
        self.assertEqual({c.territorio for c in cr_chunks}, {"ciudad_real"})

        cr_text = "\n".join(c.text for c in cr_chunks)
        for val in ("1.194,41", "95,12", "84,24", "225,00", "6,44"):
            self.assertIn(val, cr_text)

        def _to_doc(chunk, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        estatal_stubs = [
            RetrievedDocument(
                chunk_id="cr-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH áreas funcionales y grupos profesionales",
                source_file="aleh_vi_base_2023.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="cr-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]

        q91 = "Trabajo como cocinero en un hotel en Puertollano (Ciudad Real). En 2026, ¿qué nivel salarial y salario base mensual me corresponden, cuánto es el plus de permanencia a jornada completa (31 a 40 horas), cuántas pagas extraordinarias tengo al año y cuándo se pagan, cuánto es la manutención en 2026 y qué plus de formación existe?"
        cr_pool_91 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(
                        k in c.articulo
                        for k in ("Artículo 41.", "Artículo 43.", "Artículo 45.", "Artículo 48.")
                    )
                    else 0.85
                ),
            )
            for c in cr_chunks
        ] + estatal_stubs

        sel_91 = store.rerank_and_select_by_territory(
            candidates=cr_pool_91,
            query=q91,
            territorios=["ciudad_real"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_91 = "\n".join(d.text for d in sel_91)
        for val in ("1.194,41", "95,12", "84,24", "225,00", "tres pagas", "Cocinero"):
            self.assertIn(val, txt_91)
        self.assertNotIn("1.154,02", txt_91)

        q92 = "Soy camarero en un restaurante en Tomelloso (Ciudad Real). En 2026, ¿qué nivel salarial y salario base mensual me corresponden, cuál es la jornada anual, cómo se compensan los festivos trabajados y la nocturnidad, y si el convenio incorpora protocolo LGTBI?"
        cr_pool_92 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(
                        k in c.articulo
                        for k in ("Artículo 15.", "Artículo 19.", "Artículo 42.", "LGTBI")
                    )
                    else 0.85
                ),
            )
            for c in cr_chunks
        ] + estatal_stubs

        sel_92 = store.rerank_and_select_by_territory(
            candidates=cr_pool_92,
            query=q92,
            territorios=["ciudad_real"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_92 = "\n".join(d.text for d in sel_92)
        for val in ("1.194,41", "1798 horas", "85%", "6,44", "LGTBI", "Camarero/a"):
            self.assertIn(val, txt_92)

    def test_ciudad_real_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Ciudad Real",
            "Puertollano",
            "Tomelloso",
            "Alcázar de San Juan",
            "Valdepeñas",
            "Manzanares",
            "Daimiel",
            "La Solana",
            "Miguelturra",
            "Bolaños de Calatrava",
        ):
            self.assertEqual(_canonicalize_territory(loc), "ciudad_real", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "ciudad_real", msg=loc)

        for ambig in ("Solana", "Alcázar", "Argamasilla", "Calatrava", "Infantes"):
            self.assertNotEqual(_canonicalize_territory(ambig), "ciudad_real", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "ciudad_real", msg=ambig)


class TestAlbaceteIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Albacete (BOP 109/2025 + erratas + BOP 38/2026)."""

    def test_albacete_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        for fn, expected_chunks, expected_pdf_dec, expected_md_dec in (
            ("convenio_albacete.md", 96, 34, 40),
            ("convenio_albacete_tablas_2025.md", 3, 19, 22),
        ):
            rep = validate_document(PROCESSED_DATA_DIR / fn, strict=True)
            self.assertTrue(rep.passed, msg=f"{fn}: {rep.model_dump_json(indent=2)}")
            self.assertEqual(rep.error_count, 0, msg=fn)
            self.assertEqual(rep.warning_count, 0, msg=fn)
            self.assertEqual(rep.chunks_count, expected_chunks, msg=fn)
            self.assertEqual(rep.pdf_decimals_count, expected_pdf_dec, msg=fn)
            self.assertEqual(rep.md_decimals_count, expected_md_dec, msg=fn)

    def test_albacete_chunks_and_retriever_selection(self) -> None:
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        all_chunks = chunk_all_processed_documents()
        ab_chunks = [
            c
            for c in all_chunks
            if c.source_file in {"convenio_albacete.md", "convenio_albacete_tablas_2025.md"}
        ]
        self.assertEqual(len(ab_chunks), 99)
        self.assertEqual({c.territorio for c in ab_chunks}, {"albacete"})

        ab_text = "\n".join(c.text for c in ab_chunks)
        for val in ("1.206,91", "1.157,54", "100,04", "78,26", "5,36"):
            self.assertIn(val, ab_text)

        def _to_doc(chunk, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        estatal_stubs = [
            RetrievedDocument(
                chunk_id="ab-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH áreas funcionales y grupos profesionales",
                source_file="aleh_vi_base_2023.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="ab-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]

        q93 = "Trabajo como cocinero en un hotel de 4 estrellas en Hellín (Albacete). Con las tablas definitivas más recientes vigentes en ultraactividad en 2026, ¿qué grupo de establecimiento y nivel salarial me corresponden, cuál es el salario base mensual y en cuántas pagas anuales, cuánto es el plus convenio, la bolsa de vacaciones y el plus de locomoción?"
        ab_pool_93 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(
                        k in c.articulo
                        for k in ("Artículo 62.", "Artículo 63.", "Artículo 64.", "Artículo 65.")
                    )
                    else 0.85
                ),
            )
            for c in ab_chunks
        ] + estatal_stubs

        sel_93 = store.rerank_and_select_by_territory(
            candidates=ab_pool_93,
            query=q93,
            territorios=["albacete"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_93 = "\n".join(d.text for d in sel_93)
        for val in ("1.206,91", "100,04", "78,26", "5,36", "Grupo A", "Cocinero/a", "tres pagas"):
            self.assertIn(val, txt_93)
        self.assertNotIn("1.205,10", txt_93)

        q94 = "Soy camarero en un restaurante de 2 tenedores en Villarrobledo (Albacete). Con el convenio vigente en ultraactividad en 2026, ¿qué grupo de establecimiento, nivel salarial y salario base mensual me corresponden, cuál es la jornada anual, cómo se compensan los festivos trabajados y la nocturnidad, y si el convenio incorpora protocolo LGTBI?"
        ab_pool_94 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(
                        k in c.articulo
                        for k in ("Artículo 44.", "Artículo 50.", "Artículo 51.", "Artículo 68.")
                    )
                    or "LGTBI" in c.titulo_o_capitulo
                    else 0.85
                ),
            )
            for c in ab_chunks
        ] + estatal_stubs

        sel_94 = store.rerank_and_select_by_territory(
            candidates=ab_pool_94,
            query=q94,
            territorios=["albacete"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_94 = "\n".join(d.text for d in sel_94)
        for val in ("1.157,54", "1.794", "75 %", "15 %", "LGTBI", "Camarero/a", "Grupo B"):
            self.assertIn(val, txt_94)

    def test_albacete_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Albacete",
            "Hellín",
            "Villarrobledo",
            "Almansa",
            "La Roda",
            "Caudete",
            "Tobarra",
            "Madrigueras",
            "Alcaraz",
            "Alcalá del Júcar",
        ):
            self.assertEqual(_canonicalize_territory(loc), "albacete", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "albacete", msg=loc)

        for ambig in ("Tarazona", "Elche", "Casas", "Alcalá", "Fuente"):
            self.assertNotEqual(_canonicalize_territory(ambig), "albacete", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "albacete", msg=ambig)


class TestCuencaIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Cuenca (BOP n.º 126 de 04/11/2026)."""

    def test_cuenca_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        rep = validate_document(PROCESSED_DATA_DIR / "convenio_cuenca.md", strict=True)
        self.assertTrue(rep.passed, msg=rep.model_dump_json(indent=2))
        self.assertEqual(rep.error_count, 0)
        self.assertEqual(rep.warning_count, 0)
        self.assertEqual(rep.chunks_count, 93)
        self.assertEqual(rep.pdf_decimals_count, 58)
        self.assertEqual(rep.md_decimals_count, 58)

    def test_cuenca_chunks_and_retriever_selection(self) -> None:
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        cu_chunks = [c for c in chunk_all_processed_documents() if c.source_file == "convenio_cuenca.md"]
        self.assertEqual(len(cu_chunks), 93)
        cu_text = "\n".join(c.text for c in cu_chunks)
        for val in ("16.444,51", "16.364,55", "1.438,79", "1.007,45", "1.800 horas", "1,25", "1,75", "175%", "LGTBI"):
            self.assertIn(val, cu_text)

        def _to_doc(chunk, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        estatal_stubs = [
            RetrievedDocument(
                chunk_id="cu-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH áreas funcionales y grupos profesionales",
                source_file="aleh_vi_base_2023.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="cu-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]

        q96 = "Trabajo como cocinero en un hotel de 4 estrellas en Tarancón (Cuenca). En 2026, ¿qué grupo de establecimiento y nivel salarial me corresponden, cuál es el salario base anual y en cuántas pagas se abona, cuánto es el plus compensatorio, el complemento lineal de convenio y el complemento de calzado?"
        cu_pool_96 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(k in c.articulo for k in ("Artículo 52.", "Artículo 54.", "Artículo 55.", "Artículo 56."))
                    else 0.85
                ),
            )
            for c in cu_chunks
        ] + estatal_stubs

        sel_96 = store.rerank_and_select_by_territory(
            candidates=cu_pool_96,
            query=q96,
            territorios=["cuenca"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_96 = "\n".join(d.text for d in sel_96)
        for val in ("16.444,51", "1.438,79", "1.007,45", "47,43", "Cocinero", "grupo A"):
            self.assertIn(val, txt_96)
        self.assertNotIn("16.175,05", txt_96)

        q97 = "Soy camarero en un restaurante de 2 tenedores en Motilla del Palancar (Cuenca). En 2026, ¿qué grupo de establecimiento, nivel retributivo y salario base anual tengo, cuál es la jornada anual, cómo se computan el trabajo nocturno y los festivos, a qué porcentaje se pagan las horas extraordinarias no compensadas y si existe protocolo LGTBI?"
        cu_pool_97 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(k in c.articulo for k in ("Artículo 38", "Artículo 42.", "Artículo 43.", "Artículo 60.", "LGTBI"))
                    else 0.85
                ),
            )
            for c in cu_chunks
        ] + estatal_stubs

        sel_97 = store.rerank_and_select_by_territory(
            candidates=cu_pool_97,
            query=q97,
            territorios=["cuenca"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_97 = "\n".join(d.text for d in sel_97)
        for val in ("16.364,55", "1.800 horas", "1,25", "1,75", "175%", "LGTBI", "Camarero"):
            self.assertIn(val, txt_97)

    def test_cuenca_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Cuenca",
            "Tarancón",
            "Quintanar del Rey",
            "Las Pedroñeras",
            "San Clemente",
            "Mota del Cuervo",
            "Motilla del Palancar",
            "Iniesta",
            "Horcajo de Santiago",
            "Huete",
        ):
            self.assertEqual(_canonicalize_territory(loc), "cuenca", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "cuenca", msg=loc)

        for ambig in ("Priego", "Belmonte", "Cañete", "Mira", "Villanueva"):
            self.assertNotEqual(_canonicalize_territory(ambig), "cuenca", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "cuenca", msg=ambig)


class TestGuadalajaraIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Guadalajara (BOP 140/2025 + BOP 34/2026)."""

    def test_guadalajara_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        for fn, expected_chunks, expected_pdf_dec, expected_md_dec in (
            ("convenio_guadalajara.md", 82, 0, 0),
            ("convenio_guadalajara_tablas_2026.md", 4, 70, 70),
        ):
            rep = validate_document(PROCESSED_DATA_DIR / fn, strict=True)
            self.assertTrue(rep.passed, msg=f"{fn}: {rep.model_dump_json(indent=2)}")
            self.assertEqual(rep.error_count, 0, msg=fn)
            self.assertEqual(rep.warning_count, 0, msg=fn)
            self.assertEqual(rep.chunks_count, expected_chunks, msg=fn)
            self.assertEqual(rep.pdf_decimals_count, expected_pdf_dec, msg=fn)
            self.assertEqual(rep.md_decimals_count, expected_md_dec, msg=fn)

    def test_guadalajara_chunks_and_retriever_selection(self) -> None:
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        gu_chunks = [
            c
            for c in chunk_all_processed_documents()
            if c.source_file in ("convenio_guadalajara.md", "convenio_guadalajara_tablas_2026.md")
        ]
        self.assertEqual(len(gu_chunks), 86)
        gu_text = "\n".join(c.text for c in gu_chunks)
        for val in ("1.467,64", "21.081,09", "1.408,47", "20.248,67", "1784 horas", "32 días", "110%", "25%", "LGTBI"):
            self.assertIn(val, gu_text)

        def _to_doc(chunk, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        estatal_stubs = [
            RetrievedDocument(
                chunk_id="gu-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH áreas funcionales y grupos profesionales",
                source_file="aleh_vi_base_2023.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="gu-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]

        q98 = "Trabajo como cocinero en un hotel de 4 estrellas en Azuqueca de Henares (Guadalajara). Con las tablas provisionales de 2026, ¿qué grupo de establecimiento y nivel retributivo me corresponden, cuál es el salario base mensual, el importe de la paga extra de septiembre y el salario anual con las tres pagas extras, y cuánto son los pluses de manutención, ropa de trabajo e idiomas?"
        gu_pool_98 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(k in c.articulo for k in ("Artículo 28.", "Artículo 30."))
                    else 0.85
                ),
            )
            for c in gu_chunks
        ] + estatal_stubs

        sel_98 = store.rerank_and_select_by_territory(
            candidates=gu_pool_98,
            query=q98,
            territorios=["guadalajara"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_98 = "\n".join(d.text for d in sel_98)
        for val in ("1.467,64", "534,20", "21.081,09", "27,72", "27,22", "26,11", "Cocinero/a", "columna «A»"):
            self.assertIn(val, txt_98)
        self.assertNotIn("1.438,86", txt_98)

        q99 = "Soy camarero en un restaurante de 2 tenedores en Sigüenza (Guadalajara). En 2026, ¿qué grupo de establecimiento, nivel retributivo y salario base mensual y anual me corresponden, cuál es la jornada anual y los días de vacaciones, cómo se compensan los festivos trabajados y el plus de nocturnidad, y qué medidas LGTBI recoge el convenio?"
        gu_pool_99 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(k in c.articulo for k in ("Artículo 12.", "Artículo 13.", "Artículo 15.", "Artículo 29.", "LGTBI"))
                    else 0.85
                ),
            )
            for c in gu_chunks
        ] + estatal_stubs

        sel_99 = store.rerank_and_select_by_territory(
            candidates=gu_pool_99,
            query=q99,
            territorios=["guadalajara"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_99 = "\n".join(d.text for d in sel_99)
        for val in ("1.408,47", "20.248,67", "1784 horas", "32 días", "110%", "25%", "LGTBI", "Camarero/a"):
            self.assertIn(val, txt_99)

    def test_guadalajara_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Guadalajara",
            "Azuqueca de Henares",
            "Alovera",
            "El Casar",
            "Cabanillas del Campo",
            "Marchamalo",
            "Villanueva de la Torre",
            "Sigüenza",
            "Molina de Aragón",
            "Brihuega",
        ):
            self.assertEqual(_canonicalize_territory(loc), "guadalajara", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "guadalajara", msg=loc)

        for ambig in ("Humanes", "Villanueva", "Quer", "Galápagos", "Molina"):
            self.assertNotEqual(_canonicalize_territory(ambig), "guadalajara", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "guadalajara", msg=ambig)


class TestBadajozIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Badajoz (DOE 17/2025 + DOE 95/2026)."""

    def test_badajoz_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        for fn, expected_chunks, expected_pdf_dec, expected_md_dec in (
            ("convenio_badajoz.md", 70, 31, 43),
            ("convenio_badajoz_tablas_2026.md", 9, 33, 88),
        ):
            rep = validate_document(PROCESSED_DATA_DIR / fn, strict=True)
            self.assertTrue(rep.passed, msg=f"{fn}: {rep.model_dump_json(indent=2)}")
            self.assertEqual(rep.error_count, 0, msg=fn)
            self.assertEqual(rep.warning_count, 0, msg=fn)
            self.assertEqual(rep.chunks_count, expected_chunks, msg=fn)
            self.assertEqual(rep.pdf_decimals_count, expected_pdf_dec, msg=fn)
            self.assertEqual(rep.md_decimals_count, expected_md_dec, msg=fn)

    def test_badajoz_chunks_and_retriever_selection(self) -> None:
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        ba_chunks = [
            c
            for c in chunk_all_processed_documents()
            if c.source_file in ("convenio_badajoz.md", "convenio_badajoz_tablas_2026.md")
        ]
        self.assertEqual(len(ba_chunks), 79)
        ba_text = "\n".join(c.text for c in ba_chunks)
        for val in ("1.066,61", "90,73", "998,05", "36,99", "20,17", "2,56", "1.784 horas", "LGTBI"):
            self.assertIn(val, ba_text)

        def _to_doc(chunk, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        estatal_stubs = [
            RetrievedDocument(
                chunk_id="ba-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH áreas funcionales y grupos profesionales",
                source_file="aleh_vi_base_2023.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="ba-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada y salario mínimo",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]

        q100 = "Trabajo como cocinero en un hotel de 4 estrellas en Mérida (Badajoz). En 2026, ¿qué grupo profesional y salario base mensual tengo, cuántas pagas extraordinarias corresponden al año y en qué meses se pagan, cuánto son el plus de transporte, el salario en especie y la compensación por ropa de trabajo, y qué garantía existe respecto al SMI?"
        ba_pool_100 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(k in c.articulo for k in ("Artículo 26.", "Artículo 28.", "Artículo 32.", "Artículo 33.", "Tercera"))
                    else 0.85
                ),
            )
            for c in ba_chunks
        ] + estatal_stubs

        sel_100 = store.rerank_and_select_by_territory(
            candidates=ba_pool_100,
            query=q100,
            territorios=["badajoz"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_100 = "\n".join(d.text for d in sel_100)
        for val in ("1.066,61", "90,73", "998,05", "36,99", "20,17", "Cocinero", "octubre"):
            self.assertIn(val, txt_100)

        q101 = "Soy camarero en un restaurante de 2 tenedores en Don Benito (Badajoz). En 2026, ¿qué grupo profesional y salario base mensual me corresponden, cuál es la jornada anual y los días de vacaciones, cómo se compensan los festivos trabajados y las horas nocturnas, y si el convenio incorpora medidas LGTBI?"
        ba_pool_101 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Preámbulo", "Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(k in c.articulo for k in ("Artículo 11.", "Artículo 14.", "Artículo 16.", "Artículo 29.", "LGTBI"))
                    else 0.85
                ),
            )
            for c in ba_chunks
        ] + estatal_stubs

        sel_101 = store.rerank_and_select_by_territory(
            candidates=ba_pool_101,
            query=q101,
            territorios=["badajoz"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_101 = "\n".join(d.text for d in sel_101)
        for val in ("1.066,61", "1.784 horas", "treinta y un días", "2,56", "205%", "LGTBI", "Camarero"):
            self.assertIn(val, txt_101)

    def test_badajoz_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Badajoz",
            "Mérida",
            "Don Benito",
            "Almendralejo",
            "Villanueva de la Serena",
            "Zafra",
            "Montijo",
            "Olivenza",
            "Jerez de los Caballeros",
            "Llerena",
        ):
            self.assertEqual(_canonicalize_territory(loc), "badajoz", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "badajoz", msg=loc)

        for ambig in ("Jerez", "Talavera", "Oliva", "Villanueva", "Puebla"):
            self.assertNotEqual(_canonicalize_territory(ambig), "badajoz", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "badajoz", msg=ambig)


class TestCaceresIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para el convenio colectivo de Cáceres 2026-2028 (DOE 152/2026)."""

    def test_caceres_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        rep = validate_document(PROCESSED_DATA_DIR / "convenio_caceres.md", strict=True)
        self.assertTrue(rep.passed, msg=rep.model_dump_json(indent=2))
        self.assertEqual(rep.error_count, 0)
        self.assertEqual(rep.warning_count, 0)
        self.assertEqual(rep.chunks_count, 64)
        self.assertEqual(rep.pdf_decimals_count, 14)
        self.assertEqual(rep.md_decimals_count, 20)

    def test_caceres_chunks_and_retriever_selection(self) -> None:
        from src.retrieval.chunker import chunk_all_processed_documents
        from src.retrieval.vector_store import AiHorecaVectorStore, RetrievedDocument

        cc_chunks = [
            c
            for c in chunk_all_processed_documents()
            if c.source_file == "convenio_caceres.md"
        ]
        self.assertEqual(len(cc_chunks), 64)
        cc_text = "\n".join(c.text for c in cc_chunks)
        for val in ("1.094,04", "168,66", "1.786 horas y 27 minutos", "30 días naturales", "56,52", "LGTBI", "Ley 9/2025"):
            self.assertIn(val, cc_text)

        def _to_doc(chunk, score: float) -> RetrievedDocument:
            return RetrievedDocument(
                chunk_id=chunk.chunk_id,
                score=score,
                rerank_score=score,
                text=chunk.text,
                source_file=chunk.source_file,
                capa_normativa=chunk.capa_normativa,
                territorio=chunk.territorio,
                subsector=chunk.subsector,
                norma_titulo=chunk.norma_titulo,
                tipo_contenido=chunk.tipo_contenido,
                articulo=chunk.articulo,
                titulo_o_capitulo=chunk.titulo_o_capitulo,
            )

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        estatal_stubs = [
            RetrievedDocument(
                chunk_id="cc-aleh-stub",
                score=0.5,
                rerank_score=0.5,
                text="VI ALEH áreas funcionales y grupos profesionales",
                source_file="aleh_vi_base_2023.md",
                capa_normativa="aleh_estatal",
                territorio="estatal",
                subsector="general",
                norma_titulo="ALEH VI",
                tipo_contenido="articulo",
                articulo="Artículo 17.",
                titulo_o_capitulo="ALEH",
            ),
            RetrievedDocument(
                chunk_id="cc-et-stub",
                score=0.5,
                rerank_score=0.5,
                text="Estatuto de los Trabajadores jornada",
                source_file="estatuto_trabajadores_consolidado.md",
                capa_normativa="estatuto_trabajadores",
                territorio="estatal",
                subsector="general",
                norma_titulo="ET",
                tipo_contenido="articulo",
                articulo="Artículo 34. Jornada.",
                titulo_o_capitulo="ET",
            ),
        ]

        q102 = "Trabajo como cocinero en un hotel de 4 estrellas en Plasencia (Cáceres). En 2026, ¿qué grupo profesional y salario base mensual me corresponden, cuántas pagas extraordinarias hay al año, cuánto es el plus único extrasalarial, cómo se calcula el complemento de antigüedad y qué garantía existe respecto al SMI?"
        cc_pool_102 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(k in c.articulo for k in ("Artículo 11.", "Artículo 14.", "Artículo 34.", "adicional"))
                    else 0.85
                ),
            )
            for c in cc_chunks
        ] + estatal_stubs

        sel_102 = store.rerank_and_select_by_territory(
            candidates=cc_pool_102,
            query=q102,
            territorios=["caceres"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_102 = "\n".join(d.text for d in sel_102)
        for val in ("1.094,04", "168,66", "Beneficios", "40%", "Cocinero"):
            self.assertIn(val, txt_102)

        q103 = "Soy camarero en un restaurante de 2 tenedores en Trujillo (Cáceres). En 2026, ¿qué grupo profesional y salario base mensual me corresponden, cuál es la jornada anual, el descanso semanal y los días de vacaciones, cómo se retribuye el trabajo nocturno y qué medidas LGTBI y de movilidad sostenible contempla el convenio?"
        cc_pool_103 = [
            _to_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if (
                        "Artículo 24." in c.articulo
                        or ("Artículo 19." in c.articulo and "Parte 1/4" in c.articulo)
                        or ("Artículo 40." in c.articulo and "Parte 1/3" in c.articulo)
                        or ("Artículo 41." in c.articulo and "Parte 1/3" in c.articulo)
                    )
                    else 0.85
                ),
            )
            for c in cc_chunks
        ] + estatal_stubs

        sel_103 = store.rerank_and_select_by_territory(
            candidates=cc_pool_103,
            query=q103,
            territorios=["caceres"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_103 = "\n".join(d.text for d in sel_103)
        for val in ("1.094,04", "1.786 horas y 27 minutos", "30 días naturales", "56,52", "LGTBI", "9/2025", "Camarero"):
            self.assertIn(val, txt_103)

    def test_caceres_municipality_aliases(self) -> None:
        from src.graph.nodes import _canonicalize_llm_province

        for loc in (
            "Cáceres",
            "Plasencia",
            "Navalmoral de la Mata",
            "Miajadas",
            "Trujillo",
            "Jaraíz de la Vera",
            "Valencia de Alcántara",
            "Guadalupe",
            "Hervás",
            "Valle del Jerte",
        ):
            self.assertEqual(_canonicalize_territory(loc), "caceres", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "caceres", msg=loc)

        for ambig in ("Coria", "Valencia", "Moraleja", "Sierra", "Vera"):
            self.assertNotEqual(_canonicalize_territory(ambig), "caceres", msg=ambig)
            self.assertNotEqual(_canonicalize_llm_province(ambig), "caceres", msg=ambig)


def _chunk_to_retrieved_doc(chunk: LegalChunk, score: float) -> RetrievedDocument:
    """Convierte un LegalChunk local en RetrievedDocument para pruebas CPU sin Qdrant."""
    return RetrievedDocument(
        chunk_id=chunk.chunk_id,
        score=score,
        rerank_score=score,
        text=chunk.text,
        source_file=chunk.source_file,
        capa_normativa=chunk.capa_normativa,
        territorio=chunk.territorio,
        subsector=chunk.subsector,
        norma_titulo=chunk.norma_titulo,
        tipo_contenido=chunk.tipo_contenido,
        articulo=chunk.articulo,
        titulo_o_capitulo=chunk.titulo_o_capitulo,
    )


def _estatal_retrieval_stubs(prefix: str) -> list[RetrievedDocument]:
    """Genera stubs mínimos de ALEH VI y ET para pruebas de selección multiterreno."""
    return [
        RetrievedDocument(
            chunk_id=f"{prefix}-aleh-stub",
            score=0.5,
            rerank_score=0.5,
            text="VI ALEH áreas funcionales y grupos profesionales",
            source_file="aleh_vi_base_2023.md",
            capa_normativa="aleh_estatal",
            territorio="estatal",
            subsector="general",
            norma_titulo="ALEH VI",
            tipo_contenido="articulo",
            articulo="Artículo 17.",
            titulo_o_capitulo="ALEH",
        ),
        RetrievedDocument(
            chunk_id=f"{prefix}-et-stub",
            score=0.5,
            rerank_score=0.5,
            text="Estatuto de los Trabajadores jornada",
            source_file="estatuto_trabajadores_consolidado.md",
            capa_normativa="estatuto_trabajadores",
            territorio="estatal",
            subsector="general",
            norma_titulo="ET",
            tipo_contenido="articulo",
            articulo="Artículo 34. Jornada.",
            titulo_o_capitulo="ET",
        ),
    ]


class TestLaRiojaIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para La Rioja (Alojamientos 2026-2028 y Restauración en ultraactividad)."""

    def test_la_rioja_unicode_normalization_and_split_routing(self) -> None:
        self.assertEqual(
            _normalize_unicode_spaces("Nivel\uffffProfesional\uffffII"),
            "Nivel Profesional II",
        )
        split = AiHorecaVectorStore.get_split_subsector_territories()
        self.assertTrue({"guipuzcoa", "la_rioja"}.issubset(split), msg=f"split={split}")

        self.assertEqual(
            AiHorecaVectorStore._extract_query_agreement_subsector(
                "Trabajo como cocinero en un hotel de 4 estrellas en Logroño."
            ),
            "alojamiento",
        )
        self.assertEqual(
            AiHorecaVectorStore._extract_query_agreement_subsector(
                "Soy camarero en un restaurante en Calahorra (La Rioja)."
            ),
            "restauracion",
        )

        flt_aloj = AiHorecaVectorStore._build_filter(
            capa_normativa="convenio_provincial",
            provincia="la_rioja",
            subsector="alojamiento",
        )
        self.assertIsNotNone(flt_aloj)
        keys_aloj = {c.key: getattr(c.match, "value", None) for c in (flt_aloj.must or [])}
        self.assertEqual(keys_aloj.get("provincias_aplicables"), "la_rioja")
        self.assertEqual(keys_aloj.get("subsector"), "alojamiento")

        flt_rest = AiHorecaVectorStore._build_filter(
            capa_normativa="convenio_provincial",
            provincia="Logroño",
            subsector="restauracion",
        )
        self.assertIsNotNone(flt_rest)
        keys_rest = {c.key: getattr(c.match, "value", None) for c in (flt_rest.must or [])}
        self.assertEqual(keys_rest.get("provincias_aplicables"), "la_rioja")
        self.assertEqual(keys_rest.get("subsector"), "restauracion")

    def test_la_rioja_md_validates_strict_with_zero_errors_and_warnings(self) -> None:
        for fn, expected_chunks in (
            ("convenio_la_rioja_alojamientos.md", 57),
            ("convenio_la_rioja_restauracion.md", 47),
        ):
            rep = validate_document(PROCESSED_DATA_DIR / fn, strict=True)
            self.assertTrue(rep.passed, msg=f"{fn}: {rep.model_dump_json(indent=2)}")
            self.assertEqual(rep.error_count, 0, msg=fn)
            self.assertEqual(rep.warning_count, 0, msg=fn)
            self.assertEqual(rep.chunks_count, expected_chunks, msg=fn)

    def test_la_rioja_chunks_and_retriever_selection(self) -> None:
        all_chunks = chunk_all_processed_documents()
        aloj_chunks = [c for c in all_chunks if c.source_file == "convenio_la_rioja_alojamientos.md"]
        rest_chunks = [c for c in all_chunks if c.source_file == "convenio_la_rioja_restauracion.md"]
        self.assertEqual(len(aloj_chunks), 57)
        self.assertEqual(len(rest_chunks), 47)

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        stubs = _estatal_retrieval_stubs("lr")

        q104 = "Trabajo como cocinero en un hotel de 4 estrellas en Logroño (La Rioja). En 2026, ¿qué nivel profesional y salario base mensual y anual me corresponden, cuántas pagas extraordinarias hay al año, cuál es la jornada anual y los días de vacaciones, cuánto se paga por nocturnidad y festivos trabajados, y qué prevé el convenio sobre Plan LGTBI?"
        pool_104 = [
            _chunk_to_retrieved_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(k in c.articulo for k in ("Artículo 9.", "Artículo 11.", "Artículo 13.", "Artículo 14.", "Artículo 17.", "Artículo 35."))
                    else 0.85
                ),
            )
            for c in aloj_chunks
        ] + stubs
        sel_104 = store.rerank_and_select_by_territory(
            candidates=pool_104,
            query=q104,
            territorios=["la_rioja"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_104 = "\n".join(d.text for d in sel_104)
        for val in ("1.758,95", "24.625,30", "1.760", "70", "10,00", "LGTBI"):
            self.assertIn(val, txt_104)

        q105 = "Soy camarero en un restaurante en Calahorra (La Rioja). Con el convenio vigente en ultraactividad en 2026, ¿qué nivel profesional y salario base mensual y anual me corresponden, en cuántas pagas se abona, cuál es la jornada laboral anual, los días de vacaciones, el complemento de nocturnidad y el plus de transporte?"
        pool_105 = [
            _chunk_to_retrieved_doc(
                c,
                0.25
                if any(k in c.articulo for k in ("Artículo 1.", "Artículo 2.", "Artículo 3."))
                else (
                    0.90
                    if any(k in c.articulo for k in ("Artículo 10.", "Artículo 13.", "Artículo 14.", "Artículo 15.", "Artículo 18."))
                    else 0.85
                ),
            )
            for c in rest_chunks
        ] + stubs
        sel_105 = store.rerank_and_select_by_territory(
            candidates=pool_105,
            query=q105,
            territorios=["la_rioja"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_105 = "\n".join(d.text for d in sel_105)
        for val in ("1.341,84", "18.785,76", "1.780", "20%", "2,05", "1,61"):
            self.assertIn(val, txt_105)

    def test_la_rioja_municipality_aliases(self) -> None:
        for loc in (
            "La Rioja",
            "Logroño",
            "Calahorra",
            "Arnedo",
            "Haro",
            "Alfaro",
            "Nájera",
            "Santo Domingo de la Calzada",
            "Lardero",
        ):
            self.assertEqual(_canonicalize_territory(loc), "la_rioja", msg=loc)
            self.assertEqual(_canonicalize_llm_province(loc), "la_rioja", msg=loc)


class TestCeutaAndMelillaIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para Ceuta (2025-2029) y Melilla (hasta 2028)."""

    def test_ceuta_and_melilla_md_validate_strict_with_zero_errors(self) -> None:
        for fn, expected_chunks in (
            ("convenio_ceuta.md", 74),
            ("convenio_melilla.md", 71),
        ):
            rep = validate_document(PROCESSED_DATA_DIR / fn, strict=True)
            self.assertTrue(rep.passed, msg=f"{fn}: {rep.model_dump_json(indent=2)}")
            self.assertEqual(rep.error_count, 0, msg=fn)
            self.assertEqual(rep.warning_count, 0, msg=fn)
            self.assertEqual(rep.chunks_count, expected_chunks, msg=fn)

    def test_ceuta_and_melilla_chunks_and_retriever_selection(self) -> None:
        all_chunks = chunk_all_processed_documents()
        ce_chunks = [c for c in all_chunks if c.source_file == "convenio_ceuta.md"]
        ml_chunks = [c for c in all_chunks if c.source_file == "convenio_melilla.md"]
        self.assertEqual(len(ce_chunks), 74)
        self.assertEqual(len(ml_chunks), 71)

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        stubs = _estatal_retrieval_stubs("cm")

        q106 = "Trabajo como cocinero en un hotel en Ceuta. En 2026, ¿qué nivel salarial me corresponde, cuánto es el salario base mensual, el plus de residencia, el plus de transporte y el plus de vinculación, cuántas pagas extraordinarias se perciben al año y cuánto es la bolsa de vacaciones?"
        pool_ce = [
            _chunk_to_retrieved_doc(
                c,
                0.25 if any(k in c.articulo for k in ("Artículo 1.", "Artículo 2.", "Artículo 3.")) else 0.88,
            )
            for c in ce_chunks
        ] + stubs
        sel_106 = store.rerank_and_select_by_territory(
            candidates=pool_ce,
            query=q106,
            territorios=["ceuta"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_106 = "\n".join(d.text for d in sel_106)
        for val in ("928,20", "232,05", "34,29", "74,26", "75,16"):
            self.assertIn(val, txt_106)

        q107 = "Soy camarero en un restaurante en Ceuta. En 2026, ¿qué nivel y retribución mensual me corresponden, cuál es la jornada semanal y las vacaciones anuales, cómo se compensan los festivos y domingos trabajados, a qué recargo se pagan las horas extraordinarias y qué prevé el convenio sobre igualdad LGTBI?"
        sel_107 = store.rerank_and_select_by_territory(
            candidates=pool_ce,
            query=q107,
            territorios=["ceuta"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_107 = " ".join("\n".join(d.text for d in sel_107).split())
        for val in ("40 horas semanales", "30 días", "100 por 100", "75 por ciento", "4,93", "LGTBI"):
            self.assertIn(val, txt_107)

        q108 = "Trabajo como cocinero en un hotel de 4 estrellas en Melilla. En 2026, ¿qué salario base mensual, plus de residencia, plus de transporte y pagas extraordinarias me corresponden, cuántas horas anuales de jornada máxima fija el convenio, cuántos días de vacaciones y cómo se retribuye el trabajo nocturno en hoteles?"
        pool_ml = [
            _chunk_to_retrieved_doc(
                c,
                0.25 if any(k in c.articulo for k in ("Artículo 1.", "Artículo 2.", "Artículo 3.")) else 0.88,
            )
            for c in ml_chunks
        ] + stubs
        sel_108 = store.rerank_and_select_by_territory(
            candidates=pool_ml,
            query=q108,
            territorios=["melilla"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_108 = "\n".join(d.text for d in sel_108)
        for val in ("956,89", "239,22", "79,74", "78,21", "1.800 horas", "15%"):
            self.assertIn(val, txt_108)

        q109 = "Soy camarero en un restaurante en Melilla. En 2026, ¿qué salario base mensual, plus de residencia y pagas extraordinarias tengo, cuál es el descanso semanal mínimo, qué opciones existen para los festivos trabajados y cómo se paga la nocturnidad en restaurantes frente a hoteles?"
        sel_109 = store.rerank_and_select_by_territory(
            candidates=pool_ml,
            query=q109,
            territorios=["melilla"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_109 = "\n".join(d.text for d in sel_109)
        for val in ("956,89", "1,5 días", "10 euros", "35%"):
            self.assertIn(val, txt_109)

    def test_ceuta_melilla_aliases_and_ceuti_disambiguation(self) -> None:
        self.assertEqual(_canonicalize_territory("Ceuta"), "ceuta")
        self.assertEqual(_canonicalize_llm_province("Ciudad Autónoma de Ceuta"), "ceuta")
        self.assertEqual(_canonicalize_territory("Melilla"), "melilla")
        self.assertEqual(_canonicalize_llm_province("Ciudad Autónoma de Melilla"), "melilla")
        self.assertNotIn(_canonicalize_territory("Ceutí"), ("ceuta", "murcia"))
        self.assertNotIn(_canonicalize_llm_province("Ceutí"), ("ceuta", "murcia"))


class TestValenciaVizcayaMurciaIngestionAndRetrieval(unittest.TestCase):
    """Tests deterministas en CPU para Valencia, Vizcaya y Murcia."""

    def test_valencia_vizcaya_murcia_validate_strict_with_zero_errors(self) -> None:
        for fn, expected_chunks in (
            ("convenio_valencia.md", 107),
            ("convenio_vizcaya.md", 60),
            ("convenio_vizcaya_tablas_2026.md", 2),
            ("convenio_murcia.md", 57),
            ("convenio_murcia_tablas_2024_errata.md", 19),
        ):
            rep = validate_document(PROCESSED_DATA_DIR / fn, strict=True)
            self.assertTrue(rep.passed, msg=f"{fn}: {rep.model_dump_json(indent=2)}")
            self.assertEqual(rep.error_count, 0, msg=fn)
            self.assertEqual(rep.warning_count, 0, msg=fn)
            self.assertEqual(rep.chunks_count, expected_chunks, msg=fn)

    def test_valencia_vizcaya_murcia_chunks_and_retriever_selection(self) -> None:
        all_chunks = chunk_all_processed_documents()
        va_chunks = [c for c in all_chunks if c.source_file == "convenio_valencia.md"]
        vi_chunks = [c for c in all_chunks if c.source_file in ("convenio_vizcaya.md", "convenio_vizcaya_tablas_2026.md")]
        mu_chunks = [c for c in all_chunks if c.source_file in ("convenio_murcia.md", "convenio_murcia_tablas_2024_errata.md")]
        self.assertEqual(len(va_chunks), 107)
        self.assertEqual(len(vi_chunks), 62)
        self.assertEqual(len(mu_chunks), 76)

        store = AiHorecaVectorStore.__new__(AiHorecaVectorStore)
        stubs = _estatal_retrieval_stubs("vvm")

        pool_va = [
            _chunk_to_retrieved_doc(
                c,
                0.25 if any(k in c.articulo for k in ("ARTÍCULO 1.", "ARTÍCULO 2.", "ARTÍCULO 3.")) else 0.88,
            )
            for c in va_chunks
        ] + stubs
        q110 = "Trabajo como cocinero en un hotel de 4 estrellas en Gandia (Valencia). Con las tablas salariales de 2025 vigentes, ¿qué nivel retributivo y salario base mensual me corresponden, a cuánto se paga la hora extra y cada festivo abonable, cuántas pagas extraordinarias hay al año, y cuánto es el plus de transporte, la manutención y el complemento de útiles y herramientas?"
        sel_110 = store.rerank_and_select_by_territory(
            candidates=pool_va,
            query=q110,
            territorios=["valencia"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_110 = "\n".join(d.text for d in sel_110)
        for val in ("1.284,43", "15,20", "112,47", "55,81", "27,51", "9,18"):
            self.assertIn(val, txt_110)

        q111 = "Soy camarero en un restaurante de 2 tenedores en Torrent (Valencia). Con las tablas de 2025 vigentes, ¿qué nivel retributivo, salario base mensual y valor de hora extra me corresponden, cuál es la jornada anual y los días de vacaciones, cómo se retribuye el trabajo nocturno y qué opciones existen para compensar los festivos trabajados?"
        sel_111 = store.rerank_and_select_by_territory(
            candidates=pool_va,
            query=q111,
            territorios=["valencia"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_111 = "\n".join(d.text for d in sel_111)
        for val in ("1214,84", "14,21", "105,27", "1.794", "20 por ciento"):
            self.assertIn(val, txt_111)

        pool_vi = [
            _chunk_to_retrieved_doc(
                c,
                0.25 if any(k in c.articulo for k in ("Artículo 1.", "Artículo 2.", "Artículo 3.")) else 0.88,
            )
            for c in vi_chunks
        ] + stubs
        q112 = "Trabajo como cocinero en un hotel en Bilbao (Bizkaia). Con las tablas salariales de 2026 aprobadas en el BOB, ¿qué calificación profesional me corresponde, cuál es mi salario base mensual, complementos, salario garantizado y valor de hora extra normal y festiva, cuántas pagas extraordinarias hay al año y cuánto es el plus de desgaste de herramientas?"
        sel_112 = store.rerank_and_select_by_territory(
            candidates=pool_vi,
            query=q112,
            territorios=["vizcaya"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_112 = "\n".join(d.text for d in sel_112)
        for val in ("647,57", "1047,17", "1694,74", "29,12", "36,40", "45,46"):
            self.assertIn(val, txt_112)

        q113 = "Soy camarero en un restaurante en Getxo (Bizkaia). En 2026, ¿qué calificación profesional, salario garantizado mensual y plus de hora nocturna tengo, cuál es la jornada anual y el descanso semanal, cuántos días de vacaciones corresponden, cómo se compensa trabajar 8 o 10 festivos al año y en qué consiste la compensación por vinculación a la empresa?"
        sel_113 = store.rerank_and_select_by_territory(
            candidates=pool_vi,
            query=q113,
            territorios=["vizcaya"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_113 = "\n".join(d.text for d in sel_113)
        for val in ("1694,74", "1,11", "1.746", "18 años", "59 años"):
            self.assertIn(val, txt_113)

        pool_mu = [
            _chunk_to_retrieved_doc(
                c,
                0.25 if any(k in c.articulo for k in ("Artículo 1.", "Artículo 2.", "Artículo 3.")) else 0.88,
            )
            for c in mu_chunks
        ] + stubs
        q114 = "Trabajo como cocinero en un hotel de 4 estrellas en Cartagena (Región de Murcia). Según las tablas publicadas de 2024 (y teniendo en cuenta la revisión del convenio para 2025), ¿qué grupo profesional y salario base mensual tengo en tabla, cuántas pagas extraordinarias hay al año, qué es el premio de vinculación en el servicio y en qué consiste el Plus SMI del artículo 14?"
        sel_114 = store.rerank_and_select_by_territory(
            candidates=pool_mu,
            query=q114,
            territorios=["murcia"],
            use_cohere_rerank=False,
            role_context="Cocinero/a (Área Funcional 2ª Cocina y Economato)",
        )
        txt_114 = "\n".join(d.text for d in sel_114)
        for val in ("1.129,96", "Plus SMI", "30 días", "15 de septiembre"):
            self.assertIn(val, txt_114)

        q115 = "Soy camarero en un restaurante de 2 tenedores en Lorca (Murcia). Según las tablas de 2024 del BORM 176 y el texto del convenio vigente en ultraactividad, ¿qué salario base mensual corresponde en tabla, cuál es la jornada anual, el descanso semanal y los días de vacaciones, cómo se paga el recargo de nocturnidad por franjas horarias y cuánto es el complemento de manutención?"
        sel_115 = store.rerank_and_select_by_territory(
            candidates=pool_mu,
            query=q115,
            territorios=["murcia"],
            use_cohere_rerank=False,
            role_context="Camarero/a (Área Funcional 3ª Restaurante, Bar y Similares)",
        )
        txt_115 = "\n".join(d.text for d in sel_115)
        for val in ("1.017,36", "1.822", "31 días", "25%", "7,20"):
            self.assertIn(val, txt_115)

    def test_valencia_vizcaya_murcia_municipality_aliases(self) -> None:
        cases = {
            "valencia": ("Valencia", "Gandia", "Torrent", "Sagunto", "Paterna", "Alzira", "Xàtiva", "Cullera", "Ontinyent"),
            "vizcaya": ("Bilbao", "Bizkaia", "Vizcaya", "Barakaldo", "Getxo", "Portugalete", "Santurtzi", "Basauri", "Durango", "Gernika"),
            "murcia": ("Murcia", "Cartagena", "Lorca", "Molina de Segura", "Yecla", "Jumilla", "Águilas", "Mazarrón", "San Javier", "Torre-Pacheco"),
        }
        for canon, locs in cases.items():
            for loc in locs:
                self.assertEqual(_canonicalize_territory(loc), canon, msg=loc)
                self.assertEqual(_canonicalize_llm_province(loc), canon, msg=loc)
        self.assertEqual(_canonicalize_territory("Valencia de Alcántara"), "caceres")
        self.assertEqual(_canonicalize_llm_province("Valencia de Alcántara"), "caceres")


if __name__ == "__main__":
    unittest.main()
