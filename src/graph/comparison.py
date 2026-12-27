"""Síntesis Map-Reduce paralela para comparativas masivas multi-territorio sin tope."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
import logging
import re
import time
from typing import Any, Callable, Optional

from src.config import GEMINI_LITE_MODEL, MASSIVE_COMPARISON_BATCH_SIZE
from src.domain.territories import (
    canonicalize_territory,
    format_territory_scope_label,
    normalize_text,
    pretty_territory_label,
)
from src.graph.cross_refs import doc_matches_territory_key
from src.graph.prompts import build_map_reduce_batch_system_instruction
from src.graph.state import (
    BatchComparisonExtractionSchema,
    DerivedCalculation,
    LegalCitation,
    LegalGraphState,
    LegalSynthesisSchema,
    MassiveComparisonSummarySchema,
    RoutePlan,
    TerritoryComparisonRow,
    TurnTelemetry,
)
from src.retrieval.schemas import RetrievedDocument

logger = logging.getLogger(__name__)


def run_massive_comparison_map_batches(
    *,
    unique_terrs: list[str],
    docs: list[RetrievedDocument],
    state_ctx_str: str,
    raw_query: str,
    effective_query: str,
    cat_aleh: Optional[str],
    area_aleh: Optional[str],
    condiciones_activas: dict[str, Any],
    aspectos_a_resolver: list[str],
    today: date,
    current_year: int,
    retry_count: int,
    retry_note: str,
    preferred_synth_model: str,
    synth_fallbacks: list[str],
    call_llm: Callable[..., tuple[Any, str]],
) -> tuple[dict[str, TerritoryComparisonRow], list[dict[str, Any]], list[str], int]:
    """Ejecuta en paralelo los lotes Map por territorio y alinea filas resultantes."""
    batches = [
        unique_terrs[i : i + MASSIVE_COMPARISON_BATCH_SIZE]
        for i in range(0, len(unique_terrs), MASSIVE_COMPARISON_BATCH_SIZE)
    ]
    batch_system_instruction = build_map_reduce_batch_system_instruction(current_year)

    def _process_batch(batch_idx: int, batch_terrs: list[str]):
        terr_blocks: list[str] = []
        for t_key in batch_terrs:
            t_docs = [d for d in docs if doc_matches_territory_key(d, t_key)]
            if not t_docs:
                terr_blocks.append(f"=== TERRITORIO: {t_key} ({pretty_territory_label(t_key)}) ===\n(Sin fragmentos provinciales recuperados)")
                continue
            frag_lines = [
                f"-- Fragmento {idx_d} | NORMA: {d.norma_titulo} | SECCIÓN: {d.titulo_o_capitulo} | ARTÍCULO/TABLA: {d.articulo} | TIPO: {d.tipo_contenido} --\n{d.text}"
                for idx_d, d in enumerate(t_docs, start=1)
            ]
            terr_blocks.append(f"=== TERRITORIO: {t_key} ({pretty_territory_label(t_key)}) ===\n" + "\n\n".join(frag_lines))

        prompt = (
            f"FECHA ACTUAL DEL SISTEMA: {today.strftime('%d/%m/%Y')} (AÑO EN CURSO: {current_year})\n"
            f"CONSULTA OBJETIVO: {effective_query}\nMENSAJE ORIGINAL: {raw_query}\n"
            f"PUESTO / CATEGORÍA VI ALEH: {cat_aleh or 'No especificado (reglas generales)'} | Área: {area_aleh or 'N/A'}\n"
            f"CONDICIONES ACTIVAS: {json.dumps(condiciones_activas, ensure_ascii=False)}\n"
            f"ASPECTOS A RESOLVER: {json.dumps(aspectos_a_resolver, ensure_ascii=False)}\n"
            f"TERRITORIOS DE ESTE LOTE ({len(batch_terrs)}): {json.dumps(batch_terrs, ensure_ascii=False)}\n\n"
            f"SUELO ESTATAL DE REFERENCIA (ET / VI ALEH):\n{state_ctx_str}\n\n"
            f"FRAGMENTOS POR TERRITORIO DEL LOTE:\n" + "\n\n".join(terr_blocks) + retry_note
        )
        local_usage: list[dict[str, Any]] = []
        step_lbl = f"synthesize_map_batch_{batch_idx}_retry_{retry_count}" if retry_count > 0 else f"synthesize_map_batch_{batch_idx}"
        try:
            parsed, m_used = call_llm(
                prompt=prompt,
                schema=BatchComparisonExtractionSchema,
                preferred_model=preferred_synth_model,
                system_instruction=batch_system_instruction,
                temperature=0.0,
                usage_out=local_usage,
                step_name=step_lbl,
                timeout_ms=15000,
                thinking_level="low",
                fallback_models=synth_fallbacks,
            )
            return batch_idx, batch_terrs, list(parsed.filas or []), m_used, local_usage
        except Exception as exc:
            logger.warning("Fallo en lote Map #%d (%s): %s", batch_idx, batch_terrs, exc)
            fallback_rows = [
                TerritoryComparisonRow(
                    territorio=t_key,
                    norma=f"Convenio de {pretty_territory_label(t_key)}",
                    articulo_o_tabla="No disponible",
                    resumen_regla_o_calculo="No se pudo extraer la síntesis de este lote por indisponibilidad temporal del modelo.",
                )
                for t_key in batch_terrs
            ]
            return batch_idx, batch_terrs, fallback_rows, f"{preferred_synth_model}:error", local_usage

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(batches)))) as pool:
        batch_results = sorted(
            [fut.result() for fut in [pool.submit(_process_batch, i + 1, b) for i, b in enumerate(batches)]],
            key=lambda item: item[0],
        )

    rows_by_terr: dict[str, TerritoryComparisonRow] = {}
    all_usage: list[dict[str, Any]] = []
    models_seen: list[str] = []
    for _, batch_terrs, batch_rows, b_model, b_usage in batch_results:
        all_usage.extend(b_usage)
        if b_model and b_model not in models_seen:
            models_seen.append(b_model)
        batch_set = set(batch_terrs)
        for row in batch_rows:
            raw_t = normalize_text(row.territorio).strip()
            canon_t = canonicalize_territory(raw_t) or raw_t.replace(" ", "_")
            matched_key = canon_t if canon_t in batch_set else next(
                (c for c in batch_terrs if c == raw_t or normalize_text(pretty_territory_label(c)) in raw_t or c in raw_t),
                None,
            )
            if matched_key and matched_key not in rows_by_terr:
                rows_by_terr[matched_key] = row
    return rows_by_terr, all_usage, models_seen, len(batches)


def assemble_massive_comparison_markdown_and_citations(
    ordered_terrs: list[str],
    rows_by_terr: dict[str, TerritoryComparisonRow],
) -> tuple[list[str], list[LegalCitation], list[DerivedCalculation]]:
    """Construye la tabla Markdown determinista y consolida citas y cálculos."""
    def _clean_cell(val: str) -> str:
        return re.sub(r"\s+", " ", (val or "").replace("|", "/")).strip()

    md_rows: list[str] = []
    citas_list: list[LegalCitation] = []
    seen_citas: set[tuple[str, str]] = set()
    calcs_list: list[DerivedCalculation] = []

    for t_key in ordered_terrs:
        row = rows_by_terr.get(t_key) or TerritoryComparisonRow(
            territorio=t_key,
            norma=f"Convenio de {pretty_territory_label(t_key)}",
            articulo_o_tabla="Fragmentos recuperados",
            resumen_regla_o_calculo="No consta regulación específica en los fragmentos recuperados para este criterio.",
        )
        t_label = pretty_territory_label(t_key)
        norma_clean = _clean_cell(row.norma) or f"Convenio de {t_label}"
        art_clean = _clean_cell(row.articulo_o_tabla) or "Articulado"
        res_clean = _clean_cell(row.resumen_regla_o_calculo)
        md_rows.append(f"| **{t_label}** | {norma_clean} ({art_clean}) | {res_clean} |")

        cite_key = (norma_clean, art_clean)
        if cite_key not in seen_citas:
            seen_citas.add(cite_key)
            citas_list.append(
                LegalCitation(
                    norma=norma_clean,
                    capa_normativa="convenio_provincial",
                    articulo_o_tabla=art_clean,
                    extracto_clave=res_clean[:120],
                )
            )
        calcs_list.extend(row.calculos_derivados or [])
    return md_rows, citas_list, calcs_list


def reduce_massive_comparison_summary(
    raw_query: str,
    effective_query: str,
    ordered_terrs: list[str],
    md_rows: list[str],
    preferred_model: str,
    usage_out: list[dict[str, Any]],
    call_llm: Callable[..., tuple[Any, str]],
) -> Optional[str]:
    """Fase Reduce en comparativas masivas: síntesis ejecutiva sobre las filas comparadas."""
    if not md_rows:
        return None
    reduce_prompt = (
        f"PREGUNTA ORIGINAL DEL USUARIO: {raw_query}\n"
        f"CONSULTA RESUELTA: {effective_query}\n"
        f"TOTAL CONVENIOS COMPARADOS: {len(ordered_terrs)}\n\n"
        "TABLA COMPARATIVA EXTRAÍDA:\n" + "\n".join(md_rows)
    )
    reduce_sys = (
        "Eres un Analista Jurídico-Laboral Senior. Redacta una síntesis ejecutiva breve en Markdown que responda directamente la pregunta analítica del usuario "
        "(máximos, mínimos, empates, rangos o diferencias entre territorios) apoyándote EXCLUSIVAMENTE en la tabla adjunta, distinguiendo unidades. "
        "Si la pregunta original solicita además un formato visual o archivo no soportado (gráfica/gráfico, imagen, PDF, Excel, Word), empieza con una única frase breve "
        "aclarando que no se generan imágenes ni archivos descargables directamente, pero que la tabla inferior está lista para copiar a una hoja de cálculo. "
        "Evita jerga interna como «fragmentos recuperados» o «chunks»."
    )
    try:
        summary_obj, _ = call_llm(
            prompt=reduce_prompt,
            schema=MassiveComparisonSummarySchema,
            preferred_model=preferred_model,
            system_instruction=reduce_sys,
            temperature=0.0,
            usage_out=usage_out,
            step_name="synthesize_reduce_summary",
            timeout_ms=15000,
            thinking_level="minimal",
        )
        return (summary_obj.resumen_analitico_markdown or "").strip() or None
    except Exception as exc:
        logger.warning("Fallo en fase Reduce de comparativa masiva (se entrega solo tabla): %s", exc)
        return None


def execute_massive_comparison_map_reduce(
    *,
    indexed_territories: set[str],
    query: str,
    plan: RoutePlan,
    docs: list[RetrievedDocument],
    preferred_synth_model: str,
    synth_fallbacks: list[str],
    today: date,
    current_year: int,
    aviso_geo: str,
    prev_audit_dict: dict[str, Any],
    telemetry: TurnTelemetry,
    t0: float,
    call_llm: Callable[..., tuple[Any, str]],
) -> LegalGraphState:
    """Síntesis Map-Reduce paralela por lotes para comparativas de N territorios sin tope."""
    effective_query = plan.effective_query or query
    cat_aleh = plan.categoria_aleh if plan.requiere_puesto is not False else None
    area_aleh = plan.area_aleh if plan.requiere_puesto is not False else None
    unique_terrs = list(dict.fromkeys(t.strip().lower() for t in plan.territorios if t and t.strip()))
    state_docs = [d for d in docs if d.capa_normativa in ("estatuto_trabajadores", "aleh_estatal")]
    state_ctx_str = (
        "\n\n".join(f"[{d.norma_titulo} | {d.articulo}]\n{d.text[:1400]}" for d in state_docs[:3])
        or "Sin fragmentos estatales adjuntos."
    )

    retry_count = int(telemetry.audit_retries or 0)
    retry_note = (
        f"\n⚠️ REINTENTO TRAS AUDITORÍA: elimina cualquier cifra no respaldada literalmente (no verificadas previas: {prev_audit_dict.get('unverified_numbers') or []})."
        if retry_count > 0 and prev_audit_dict and not prev_audit_dict.get("passed", True)
        else ""
    )

    rows_by_terr, all_usage, models_seen, n_batches = run_massive_comparison_map_batches(
        unique_terrs=unique_terrs,
        docs=docs,
        state_ctx_str=state_ctx_str,
        raw_query=query,
        effective_query=effective_query,
        cat_aleh=cat_aleh,
        area_aleh=area_aleh,
        condiciones_activas=plan.condiciones_activas,
        aspectos_a_resolver=plan.aspectos,
        today=today,
        current_year=current_year,
        retry_count=retry_count,
        retry_note=retry_note,
        preferred_synth_model=preferred_synth_model,
        synth_fallbacks=synth_fallbacks,
        call_llm=call_llm,
    )

    ordered_terrs = sorted(unique_terrs, key=lambda t: normalize_text(pretty_territory_label(t)))
    md_rows, citas_list, calcs_list = assemble_massive_comparison_markdown_and_citations(ordered_terrs, rows_by_terr)
    scope_title = format_territory_scope_label(plan.territorio_label, ordered_terrs, indexed_territories)
    reduce_summary = reduce_massive_comparison_summary(
        query, effective_query, ordered_terrs, md_rows, GEMINI_LITE_MODEL, all_usage, call_llm
    )

    role_header = f"**Puesto / Categoría de referencia:** {cat_aleh}\n\n" if cat_aleh else ""
    reduce_block = f"{reduce_summary}\n\n" if reduce_summary else ""
    final_md = (
        f"{reduce_block}### Comparativa Interprovincial ({len(ordered_terrs)} convenios — {scope_title})\n\n"
        f"{role_header}| Territorio | Norma y Artículo/Tabla | Regla / Cuantía Aplicable |\n| :--- | :--- | :--- |\n"
        + "\n".join(md_rows)
        + f"\n\n*Nota de cobertura:* Comparativa generada directamente sobre los **{len(ordered_terrs)}** convenios colectivos indexados; cuando figuran cuantías económicas, corresponden a importes **brutos** según texto oficial citado."
    )
    if aviso_geo:
        final_md = f"> **Nota de desambiguación territorial:** {aviso_geo}\n\n{final_md}"

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    telemetry.node_timings_ms["synthesize_response"] = round(
        float(telemetry.node_timings_ms.get("synthesize_response", 0.0)) + elapsed_ms, 1
    )
    telemetry.models_used["synthesize_response"] = f"map_reduce({n_batches}x):{'|'.join(models_seen) or preferred_synth_model}"
    telemetry.usage_events.extend(all_usage)

    synthesis = LegalSynthesisSchema(
        citas_normativas=citas_list,
        calculos_derivados=calcs_list,
        respuesta_final_markdown=final_md,
    )
    return {"synthesis": synthesis, "final_response": final_md, "telemetry": telemetry}
