"""Síntesis jurídica estructurada (`N4 · synthesize_response`) y auditoría (`N5 · audit_output`)."""

from __future__ import annotations

from datetime import date
import logging
import re
import time
from typing import Any, Callable

from src.config import (
    GEMINI_AUDIT_RETRY_MODEL,
    GEMINI_FALLBACK_MODELS,
    GEMINI_LITE_MODEL,
    GEMINI_REASONING_MODEL,
    MASSIVE_COMPARISON_BATCH_THRESHOLD,
)
from src.domain.territories import normalize_text
from src.graph.auditor import audit_numerical_and_citation_fidelity
from src.graph.comparison import execute_massive_comparison_map_reduce
from src.graph.prompts import (
    build_synthesis_system_instruction,
    build_synthesis_user_prompt,
)
from src.graph.router import clone_telemetry
from src.graph.state import (
    LegalGraphState,
    LegalSynthesisSchema,
    RoutePlan,
    SessionContext,
)
from src.retrieval.schemas import RetrievedDocument

logger = logging.getLogger(__name__)


def normalize_markdown_layout(md: str) -> str:
    """Normaliza saltos de línea básicos en Markdown generado por LLM (p. ej. encabezados pegados a texto)."""
    if not md:
        return ""
    cleaned = re.sub(r"([.)!?:;»\"])(\s*)(#{1,6}\s+)", r"\1\n\n\3", md)
    return cleaned.strip()


def validate_synthesis_response(parsed_obj: Any, model_name: str) -> None:
    """Valida que la síntesis jurídica no esté vacía ni truncada prematuramente."""
    md_body = (getattr(parsed_obj, "respuesta_final_markdown", "") or "").strip()
    if len(md_body) < 300 or md_body.endswith("(") or md_body.endswith(":"):
        raise ValueError(
            f"Generación truncada prematuramente en {model_name} (len={len(md_body)})."
        )


def execute_synthesize_response(
    state: LegalGraphState,
    *,
    indexed_territories: set[str],
    call_llm: Callable[..., tuple[Any, str]],
) -> LegalGraphState:
    """Nodo N4 (`synthesize_response`): síntesis jurídica estructurada con soporte de autocorrección."""
    t0 = time.perf_counter()
    plan = state.get("plan") or RoutePlan()
    docs: list[RetrievedDocument] = list(state.get("docs") or [])
    session = state.get("session") or SessionContext()
    telemetry = clone_telemetry(state)
    prev_audit = state.get("audit")
    prev_audit_dict = prev_audit.model_dump() if hasattr(prev_audit, "model_dump") else (prev_audit or {})
    retry_count = int(telemetry.audit_retries or 0)
    today = date.today()
    current_year = today.year

    preferred_synth_model = GEMINI_REASONING_MODEL
    if retry_count > 0 and prev_audit_dict and not prev_audit_dict.get("passed", True):
        warnings_joined = " ".join(str(w) for w in (prev_audit_dict.get("warnings") or []))
        if prev_audit_dict.get("unverified_numbers") or any(
            k in warnings_joined for k in ("Error aritmético", "Inconsistencia", "Columnas comparativas", "cifras")
        ):
            preferred_synth_model = GEMINI_AUDIT_RETRY_MODEL

    raw_fallbacks = (
        (
            GEMINI_AUDIT_RETRY_MODEL,
            *(x for x in GEMINI_FALLBACK_MODELS if x not in (GEMINI_LITE_MODEL, GEMINI_AUDIT_RETRY_MODEL)),
            GEMINI_LITE_MODEL,
        )
        if preferred_synth_model == GEMINI_AUDIT_RETRY_MODEL
        else (
            *(x for x in GEMINI_FALLBACK_MODELS if x not in (GEMINI_LITE_MODEL, GEMINI_REASONING_MODEL, GEMINI_AUDIT_RETRY_MODEL)),
            GEMINI_LITE_MODEL,
            GEMINI_AUDIT_RETRY_MODEL,
        )
    )
    synth_fallbacks = list(dict.fromkeys(m for m in raw_fallbacks if m in GEMINI_FALLBACK_MODELS or m in (GEMINI_AUDIT_RETRY_MODEL, GEMINI_LITE_MODEL)))
    aviso_geo = (plan.aviso_geo or "").strip()

    if len(plan.territorios) > MASSIVE_COMPARISON_BATCH_THRESHOLD:
        return execute_massive_comparison_map_reduce(
            indexed_territories=indexed_territories,
            query=state.get("query", ""),
            plan=plan,
            docs=docs,
            preferred_synth_model=preferred_synth_model,
            synth_fallbacks=synth_fallbacks,
            today=today,
            current_year=current_year,
            aviso_geo=aviso_geo,
            prev_audit_dict=prev_audit_dict,
            telemetry=telemetry,
            t0=t0,
            call_llm=call_llm,
        )

    full_context_str = "\n".join(
        f"--- FRAGMENTO #{idx} ---\n"
        f"NORMA: {doc.norma_titulo}\n"
        f"CAPA_NORMATIVA: {doc.capa_normativa} | TERRITORIO: {doc.territorio}\n"
        f"SECCIÓN: {doc.titulo_o_capitulo} | ARTÍCULO/TABLA: {doc.articulo} | TIPO: {doc.tipo_contenido}\n"
        f"RELEVANCIA_RERANK: {(doc.rerank_score if doc.rerank_score is not None else doc.score):.4f}\n"
        f"CONTENIDO:\n{doc.text}\n"
        for idx, doc in enumerate(docs, start=1)
    )
    prompt = build_synthesis_user_prompt(
        today=today,
        current_year=current_year,
        history=session.history,
        condiciones_activas=plan.condiciones_activas,
        raw_query=state.get("query", ""),
        effective_query=plan.effective_query or state.get("query", ""),
        aspectos_a_resolver=plan.aspectos,
        provincia=plan.territorio_label,
        cat_aleh=plan.categoria_aleh,
        area_aleh=plan.area_aleh,
        aviso_geo=aviso_geo,
        full_context_str=full_context_str,
        retry_count=retry_count,
        prev_audit=prev_audit_dict,
    )

    step_usage: list[dict[str, Any]] = []
    step_name = f"synthesize_retry_{retry_count}" if retry_count > 0 else "synthesize_response"
    synthesis, model_used = call_llm(
        prompt=prompt,
        schema=LegalSynthesisSchema,
        preferred_model=preferred_synth_model,
        system_instruction=build_synthesis_system_instruction(current_year),
        temperature=0.0,
        usage_out=step_usage,
        step_name=step_name,
        timeout_ms=25000,
        fallback_models=synth_fallbacks,
        validator=validate_synthesis_response,
    )

    final_md = normalize_markdown_layout(synthesis.respuesta_final_markdown or "")
    if final_md != (synthesis.respuesta_final_markdown or ""):
        synthesis = synthesis.model_copy(update={"respuesta_final_markdown": final_md})
    if aviso_geo:
        head_norm = normalize_text(final_md[:320])
        aviso_snippet = normalize_text(aviso_geo[:40])
        if not ("desambiguacion territorial" in head_norm or (aviso_snippet and aviso_snippet in head_norm)):
            final_md = f"> **Nota de desambiguación territorial:** {aviso_geo}\n\n{final_md}"
            synthesis = synthesis.model_copy(update={"respuesta_final_markdown": final_md})

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    telemetry.node_timings_ms["synthesize_response"] = round(
        float(telemetry.node_timings_ms.get("synthesize_response", 0.0)) + elapsed_ms, 1
    )
    telemetry.models_used["synthesize_response"] = model_used
    telemetry.usage_events.extend(step_usage)
    return {"synthesis": synthesis, "final_response": final_md, "telemetry": telemetry}


def execute_audit_output(
    state: LegalGraphState,
    *,
    audit_fn: Callable[..., Any] = audit_numerical_and_citation_fidelity,
) -> LegalGraphState:
    """Nodo N5 (`audit_output`): verifica citas/cifras en CPU y programa máx. 1 reintento."""
    t0 = time.perf_counter()
    plan = state.get("plan") or RoutePlan()
    docs: list[RetrievedDocument] = list(state.get("docs") or [])
    telemetry = clone_telemetry(state)
    final_md = state.get("final_response", "")
    synthesis = state.get("synthesis")
    if synthesis is None:
        synthesis = LegalSynthesisSchema(citas_normativas=[], calculos_derivados=[], respuesta_final_markdown=final_md)
    elif isinstance(synthesis, dict):
        synthesis = LegalSynthesisSchema.model_validate(synthesis)

    audit = audit_fn(
        synthesis=synthesis,
        docs=docs,
        user_query=f"{state.get('query', '')} {plan.effective_query}".strip(),
        expected_territorio=plan.territorio_label,
    )

    is_massive_comp = len(plan.territorios) > MASSIVE_COMPARISON_BATCH_THRESHOLD
    if not audit.passed and telemetry.audit_retries == 0 and not is_massive_comp:
        audit.retry_scheduled = True
        telemetry.audit_retries = 1
        logger.warning("Auditoría fallida (warnings=%s). Programando reintento 1/1.", audit.warnings)
    else:
        audit.retry_scheduled = False
        if not audit.passed and audit.warnings:
            final_md = (
                f"{final_md}\n\n"
                f"> ⚠️ **Aviso de verificación automática:** Algunas cifras o citas requieren comprobación directa en el texto oficial citado ({'; '.join(audit.warnings)})."
            )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    telemetry.node_timings_ms["audit_output"] = round(float(telemetry.node_timings_ms.get("audit_output", 0.0)) + elapsed_ms, 2)
    telemetry.models_used["audit_output"] = "deterministic-cpu-auditor"
    return {"audit": audit, "final_response": final_md, "telemetry": telemetry}
