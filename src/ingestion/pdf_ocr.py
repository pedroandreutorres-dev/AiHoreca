"""Red de seguridad OCR multiplataforma en CPU para recortes de PDF bloqueados por RECITATION."""

from __future__ import annotations

import logging

import pymupdf

from src.ingestion.pdf_text import _format_plain_page_to_markdown

logger = logging.getLogger(__name__)


def _ocr_clip_with_local_cpu(page: pymupdf.Page, clip: pymupdf.Rect) -> str:
    """Ejecuta OCR local en CPU mediante `rapidocr_onnxruntime` (opcional y portable)."""
    png_bytes = page.get_pixmap(dpi=300, clip=clip, colorspace=pymupdf.csGRAY).tobytes("png")
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
    except ImportError:
        logger.debug("rapidocr_onnxruntime no está instalado; se omite el OCR local en CPU.")
        return ""

    try:
        ocr_engine = RapidOCR()
        result, _ = ocr_engine(png_bytes)
        if not result:
            return ""
        raw_lines = [
            str(item[1]).strip()
            for item in result
            if len(item) >= 2 and str(item[1]).strip()
        ]
        return _format_plain_page_to_markdown("\n".join(raw_lines)) if raw_lines else ""
    except Exception as exc:
        logger.warning("  -> Falló OCR local en CPU (%s).", exc)
        return ""
