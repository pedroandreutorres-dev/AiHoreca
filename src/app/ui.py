"""Interfaz Interactiva Multi-Sesión y Consola de Auditoría Jurídica en Tiempo Real (`src/app/ui.py`).

Ejecutar con:
    streamlit run src/app/ui.py
"""

from __future__ import annotations

from datetime import date
import html
from pathlib import Path
import sys
import time
from typing import Any, Optional
import uuid

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.service import AiHorecaEngineService, SessionSummary, TurnExecutionPayload
from src.config import (
    CONTACT_EMAIL,
    DEMO_MAX_TURNS_PER_SESSION,
    DEMO_MIN_SECONDS_BETWEEN_TURNS,
    MASSIVE_COMPARISON_BATCH_THRESHOLD,
    SESSION_RETENTION_DAYS,
)
from src.retrieval.table_classifier import extract_chunk_date_span, extract_chunk_year

ASSISTANT_AVATAR_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36">'
    '<circle cx="18" cy="18" r="18" fill="#6B2D38"/>'
    '<text x="18" y="23" text-anchor="middle" fill="#FFFFFF" '
    'font-family="Georgia, serif" font-size="13" font-weight="600">AH</text>'
    "</svg>"
)

USER_AVATAR_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36">'
    '<circle cx="18" cy="18" r="17" fill="#F1EEE8" stroke="#E2DDD5" stroke-width="1.5"/>'
    '<text x="18" y="22.5" text-anchor="middle" fill="#1C242B" '
    'font-family="Segoe UI, system-ui, sans-serif" font-size="12" font-weight="600">Tú</text>'
    "</svg>"
)

STARTER_QUERIES: tuple[tuple[str, str, str], ...] = (
    (
        "Salario base de un cocinero en Valencia",
        "¿Cuál es el salario base de un cocinero en un restaurante en Valencia y cuántos días de vacaciones le corresponden?",
        "Tablas salariales y vacaciones",
    ),
    (
        "Plus de nocturnidad en hoteles de Baleares",
        "¿Cómo se retribuye el plus de nocturnidad en hoteles según el convenio de Baleares?",
        "Recargo horario y jornada nocturna",
    ),
    (
        "Permiso por matrimonio en Madrid",
        "¿Cuántos días de permiso retribuido corresponden por matrimonio en hostelería en Madrid?",
        "Permisos retribuidos y Estatuto",
    ),
)

_EDITORIAL_CSS_PATH = Path(__file__).resolve().parent / "assets" / "editorial.css"


def _load_editorial_theme_css() -> str:
    """Carga la hoja de estilo editorial desde `src/app/assets/editorial.css`."""
    css_body = _EDITORIAL_CSS_PATH.read_text(encoding="utf-8")
    return f"<style>\n{css_body}\n</style>"


def _inject_editorial_theme() -> None:
    """Inyecta la hoja de estilo editorial granate sobre papel algodón."""
    st.markdown(_load_editorial_theme_css(), unsafe_allow_html=True)


@st.cache_resource(show_spinner="Preparando base normativa de convenios...")
def get_engine_service() -> AiHorecaEngineService:
    """Mantiene una única instancia singleton de `AiHorecaEngineService` gestionada por `@st.cache_resource`."""
    return AiHorecaEngineService.get_instance()


def _init_ui_state(service: AiHorecaEngineService) -> None:
    """Inicializa el estado de sesión en la UI con aislamiento estricto por visitante (pestaña de navegador)."""
    if "turn_telemetry_cache" not in st.session_state:
        st.session_state.turn_telemetry_cache = {}

    if "visitor_session_ids" not in st.session_state or not st.session_state.visitor_session_ids:
        initial_sid = f"ses-{uuid.uuid4().hex[:6]}"
        st.session_state.visitor_session_ids = [initial_sid]
        st.session_state.active_session_id = initial_sid
    elif "active_session_id" not in st.session_state:
        st.session_state.active_session_id = st.session_state.visitor_session_ids[0]

    if "technical_audit_mode" not in st.session_state:
        st.session_state.technical_audit_mode = False
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _render_turn_feedback_controls(
    service: AiHorecaEngineService,
    session_id: str,
    turn_index: int,
    current_feedback: str,
) -> None:
    """Renderiza controles discretos de valoración sin emojis bajo la respuesta del asistente."""
    fb = (current_feedback or "SIN_VOTO").upper()
    col_ok, col_ko, col_status = st.columns([1.15, 1.55, 6.3])
    with col_ok:
        if st.button(
            "Útil",
            key=f"fb_ok_{session_id}_{turn_index}",
            type="primary" if fb == "OK" else "secondary",
            use_container_width=True,
        ):
            new_val = "SIN_VOTO" if fb == "OK" else "OK"
            service.record_turn_feedback(session_id=session_id, turn_index=turn_index, feedback=new_val)
            st.rerun()
    with col_ko:
        if st.button(
            "Reportar error",
            key=f"fb_ko_{session_id}_{turn_index}",
            type="primary" if fb == "KO" else "secondary",
            use_container_width=True,
        ):
            new_val = "SIN_VOTO" if fb == "KO" else "KO"
            service.record_turn_feedback(session_id=session_id, turn_index=turn_index, feedback=new_val)
            st.rerun()
    with col_status:
        if fb == "OK":
            st.caption("Valoración registrada: Útil")
        elif fb == "KO":
            st.caption("Anotado para revisión")


def _short_territory_display(
    terr: Optional[str],
    terrs: Optional[list[str]] = None,
) -> str:
    """Formatea de forma compacta ámbitos únicos, multi-territorio o globales para la UI."""
    t_list = [t for t in (terrs or []) if t]
    t_str = (terr or "").strip()
    if t_str.lower() == "todas_las_provincias":
        return f"Todas las provincias ({len(t_list)} convenios)" if t_list else "Todas las provincias"
    if len(t_list) > 5:
        return f"{len(t_list)} territorios"
    if t_list:
        return ", ".join(t_list)
    if t_str and t_str.count(",") >= 5:
        parts = [p.strip(" _") for p in t_str.split(",") if p.strip(" _")]
        return f"{len(parts)} territorios"
    return t_str or "Estatal (ET/ALEH)"


def _format_session_label(summary: Optional[SessionSummary], session_id: str) -> str:
    """Construye un nombre legible en lenguaje natural para el historial de consultas."""
    if summary is None:
        return "Consulta nueva"
    title = (summary.title or "").strip()
    if title and not title.lower().startswith("ses-") and title != session_id:
        return title
    if summary.num_turns == 0:
        return "Consulta nueva"
    turns_lbl = "1 turno" if summary.num_turns == 1 else f"{summary.num_turns} turnos"
    if summary.active_territorio:
        return f"{_short_territory_display(summary.active_territorio)} ({turns_lbl})"
    return f"Consulta laboral ({turns_lbl})"


def _extract_plan_fields(update: dict[str, Any]) -> tuple[str, str, Optional[str], list[str]]:
    """Extrae `(route_decision, intent, territorio_label, territorios)` desde `update['plan']`."""
    plan = update.get("plan")
    if plan is None:
        return "", "OUT_OF_SCOPE", None, []
    if isinstance(plan, dict):
        terrs = list(plan.get("territorios") or [])
        scope = str(plan.get("scope") or "")
        intent = str(plan.get("intent") or "OUT_OF_SCOPE")
        label = plan.get("territorio_label")
        if label is None:
            if scope == "all_territories":
                label = "todas_las_provincias"
            elif terrs:
                label = terrs[0] if len(terrs) == 1 else ",_".join(terrs)
            elif intent == "UNSUPPORTED_PROVINCE":
                label = plan.get("raw_provincia_detectada")
        return str(plan.get("route_decision") or ""), intent, label, terrs
    return (
        str(getattr(plan, "route_decision", "") or ""),
        str(getattr(plan, "intent", "OUT_OF_SCOPE") or "OUT_OF_SCOPE"),
        getattr(plan, "territorio_label", None),
        list(getattr(plan, "territorios", None) or []),
    )


def _format_stream_node_event(
    node_name: str,
    update: dict[str, Any],
    technical_mode: bool = False,
) -> tuple[str, str]:
    """Traduce una actualización del motor de 5 nodos a una descripción legible para Streamlit."""
    if not technical_mode:
        if node_name == "route_turn":
            route, _, terr_label, terrs = _extract_plan_fields(update)
            terr_lbl = _short_territory_display(terr_label, terrs)
            if route == "block_out_of_scope":
                return "Consulta fuera de ámbito laboral de hostelería", "- Verificando alcance de la consulta."
            if route == "ask_clarification":
                return "Se necesita concretar algún dato antes de responder", "- Solicitando aclaración sobre territorio o puesto."
            return (
                f"Identificado ámbito aplicable ({terr_lbl}); consultando normativa...",
                f"- Ámbito detectado: **{terr_lbl}**",
            )
        if node_name == "retrieve_context":
            return (
                "Normativa estatal y territorial contrastada...",
                "- Revisando acuerdo estatal (VI ALEH), Estatuto y convenios aplicables.",
            )
        if node_name == "synthesize_response":
            return (
                "Redactando respuesta con referencias oficiales...",
                "- Estructurando explicación y fuentes citadas.",
            )
        if node_name == "audit_output":
            audit = update.get("audit")
            retry = bool(audit.get("retry_scheduled") if isinstance(audit, dict) else getattr(audit, "retry_scheduled", False))
            if retry:
                return (
                    "Verificando cifras y citas normativas...",
                    "- Recalculando importes y referencias para asegurar exactitud.",
                )
            return (
                "Revisión documental completada",
                "- Citas y cifras contrastadas con los textos oficiales.",
            )
        if node_name == "respond_direct":
            return (
                "Preparando respuesta orientativa...",
                "- Respuesta directa generada.",
            )
        return ("Procesando consulta...", "- Avanzando en el análisis normativo.")

    if node_name == "route_turn":
        route, intent, terr_label, terrs = _extract_plan_fields(update)
        terr_lbl = _short_territory_display(terr_label, terrs)
        if route == "block_out_of_scope":
            return "Guardrail de entrada completado", f"- **Enrutamiento:** Bloqueo determinista (`{intent}`)"
        if route == "ask_clarification":
            return "Clarificación contextual requerida", "- **Gatekeeper HITL:** Faltan datos mínimos antes de recuperar tablas"
        return (
            "Enrutamiento completado; recuperando normativa en paralelo...",
            f"- **Análisis y ruta (`route_turn`):** `{intent}` | Territorios: `{terr_lbl}`",
        )
    if node_name == "retrieve_context":
        docs = update.get("docs") or []
        tel = update.get("telemetry")
        hop = int(tel.get("retrieval_hop", 0) if isinstance(tel, dict) else getattr(tel, "retrieval_hop", 0)) if tel else 0
        hop_note = f" (con 2.º salto `hop={hop}`)" if hop > 0 else ""
        return (
            "Contexto normativo recuperado y reranqueado",
            f"- **Recuperación (`retrieve_context`):** `{len(docs)}` fragmentos finales reranqueados{hop_note}",
        )
    if node_name == "synthesize_response":
        return (
            "Dictamen generado; ejecutando auditoría determinista...",
            "- **Síntesis jurídica (`synthesize_response`):** Redacción estructurada y citas generadas",
        )
    if node_name == "audit_output":
        audit = update.get("audit")
        retry = bool(audit.get("retry_scheduled") if isinstance(audit, dict) else getattr(audit, "retry_scheduled", False))
        if retry:
            return (
                "Auditoría solicitó corrección; reintentando síntesis...",
                "- **Auditoría (`audit_output`):** Detectada cifra/cita revisable; autocorrección (reintento 1/1)",
            )
        passed = bool(audit.get("passed", True) if isinstance(audit, dict) else getattr(audit, "passed", True)) if audit else True
        state_lbl = "PASSED" if passed else "CON AVISO"
        return (
            "Auditoría determinista completada",
            f"- **Auditoría (`audit_output`):** Resultado `{state_lbl}`",
        )
    if node_name == "respond_direct":
        return (
            "Respuesta directa generada (0 tokens extra)",
            "- **Cortocircuito (`respond_direct`):** Respuesta determinista preparada",
        )
    return (f"Ejecutado nodo `{node_name}`", f"- Nodo `{node_name}` completado")


def _collect_turn_source_items(telemetry: TurnExecutionPayload) -> list[tuple[str, str, str]]:
    """Deduplica y formatea las fuentes consultadas `(norma, articulo_o_tabla, extracto)` del turno."""
    citas = telemetry.citas_normativas or []
    docs = telemetry.retrieved_docs or []
    seen: set[tuple[str, str]] = set()
    items: list[tuple[str, str, str]] = []

    if citas:
        for c in citas:
            key = (c.norma.strip(), c.articulo_o_tabla.strip())
            if key in seen:
                continue
            seen.add(key)
            items.append((c.norma.strip(), c.articulo_o_tabla.strip(), c.extracto_clave.strip()))
    else:
        for d in docs:
            key = (d.norma_titulo.strip(), d.articulo.strip())
            if key in seen:
                continue
            seen.add(key)
            excerpt = d.text.strip().replace("\n", " ")
            if len(excerpt) > 220:
                excerpt = excerpt[:217].rstrip() + "..."
            items.append((d.norma_titulo.strip(), d.articulo.strip(), excerpt))
    return items


def _build_source_freshness_notice(
    docs: list[Any],
    current_year: Optional[int] = None,
) -> Optional[tuple[str, bool]]:
    """Calcula `(mensaje_vigencia, es_antigua)` usando el año más reciente de los chunks provinciales."""
    ref_year = current_year if current_year is not None else date.today().year
    prov_docs = [d for d in (docs or []) if getattr(d, "capa_normativa", "") == "convenio_provincial"]
    years: list[int] = []
    for doc in prov_docs:
        yr = 0
        span = extract_chunk_date_span(doc)
        if span is not None:
            yr = span[1].year
        else:
            yr = extract_chunk_year(doc)
        if 0 < yr <= ref_year + 5:
            years.append(yr)
    if not years:
        return None
    max_year = max(years)
    if max_year < ref_year:
        return (
            f"Aviso de vigencia: la fuente provincial más reciente consultada corresponde a {max_year}. "
            f"Comprueba en el boletín oficial (BOP/diario autonómico) si existe revisión posterior para {ref_year}.",
            True,
        )
    return (
        f"Vigencia de fuente provincial consultada: {max_year} (contrasta siempre el boletín oficial vigente).",
        False,
    )


def _build_advisor_export_markdown(
    *,
    user_query: str,
    final_response: str,
    items: list[tuple[str, str, str]],
    territory_label: Optional[str] = None,
    freshness_note: Optional[str] = None,
    exported_at: Optional[date] = None,
) -> str:
    """Construye una ficha Markdown sobria lista para copiar o enviar a asesoría laboral."""
    export_date = exported_at or date.today()
    meta_lines = [f"- **Fecha:** {export_date.strftime('%d/%m/%Y')}"]
    if territory_label:
        meta_lines.append(f"- **Ámbito:** {territory_label}")
    if freshness_note:
        meta_lines.append(f"- **Vigencia:** {freshness_note}")

    if items:
        source_lines = [
            f"{idx}. **{norma}**" + (f" · {ref}" if ref else "")
            for idx, (norma, ref, _) in enumerate(items, start=1)
        ]
        sources_block = "\n".join(source_lines)
    else:
        sources_block = "Ver las referencias normativas citadas en el cuerpo de la respuesta."

    return (
        "# Consulta laboral · AiHoreca (ficha para validar con asesoría)\n\n"
        + "\n".join(meta_lines)
        + "\n\n## Consulta\n"
        + (user_query or "").strip()
        + "\n\n## Respuesta orientativa\n"
        + (final_response or "").strip()
        + "\n\n## Fuentes oficiales citadas\n"
        + sources_block
        + "\n\n---\n"
        + "*Nota: documento orientativo generado por AiHoreca (versión demo). "
        "Puede contener errores; comprueba importes, vigencias y criterios directamente en el boletín oficial vigente (BOE/BOP) "
        "y valida el caso concreto con un profesional laboralista o graduado social.*\n"
    )


def _render_advisor_export_drawer(
    *,
    session_id: str,
    turn_index: int,
    user_query: str,
    final_response: str,
    items: list[tuple[str, str, str]],
    territory_label: Optional[str] = None,
    freshness_note: Optional[str] = None,
) -> None:
    """Renderiza el desplegable para copiar o descargar la ficha de validación con asesoría."""
    if not (final_response or "").strip():
        return
    export_md = _build_advisor_export_markdown(
        user_query=user_query,
        final_response=final_response,
        items=items,
        territory_label=territory_label,
        freshness_note=freshness_note,
    )
    with st.expander("Exportar ficha para asesoría / gestor", expanded=False):
        st.download_button(
            "Descargar ficha (.md)",
            data=export_md,
            file_name=f"consulta_aihoreca_t{turn_index}.md",
            mime="text/markdown",
            key=f"dl_advisor_{session_id}_{turn_index}",
        )
        st.caption("Usa el botón de copia de la esquina del recuadro para pegarla en WhatsApp o correo.")
        st.code(export_md, language="markdown")


def _render_turn_sources_drawer(telemetry: TurnExecutionPayload) -> None:
    """Muestra aviso de vigencia y las fuentes consultadas de forma comprensible para cualquier usuario."""
    freshness = _build_source_freshness_notice(telemetry.retrieved_docs or [])
    if freshness is not None:
        freshness_msg, is_outdated = freshness
        if is_outdated:
            st.warning(freshness_msg)
        else:
            st.caption(freshness_msg)

    items = _collect_turn_source_items(telemetry)
    if not items:
        return

    with st.expander(f"Fuentes consultadas ({len(items)})", expanded=False):
        for idx, (norma, ref, extracto) in enumerate(items, start=1):
            ref_part = f" · {ref}" if ref else ""
            st.markdown(f"**{idx}. {norma}{ref_part}**")
            if extracto:
                st.caption(extracto)


def _render_turn_xray_panel(telemetry: TurnExecutionPayload) -> None:
    """Renderiza el panel desplegable de auditoría técnica (telemetría RAG + Guardrail Nodo 5)."""
    plan = telemetry.plan
    tel = telemetry.telemetry
    route_badge = {
        "parallel_retrieve": "RAG Híbrido 3 Capas + Síntesis",
        "ask_clarification": "Gatekeeper HITL (Falta Contexto)",
        "block_out_of_scope": "Guardrail de Entrada (Bloqueo 0 Tokens)",
    }.get(plan.route_decision, plan.route_decision)

    terr_display = (
        _short_territory_display(plan.territorio_label, plan.territorios)
        if (plan.territorio_label or plan.territorios)
        else (plan.raw_provincia_detectada or "Estatal/N/A")
    )
    audit_status = "PASSED (0 Alucinaciones)" if telemetry.audit_report.passed else "ALERTA DE AUDITORÍA"
    expander_title = (
        f"Auditoría técnica del turno | Ruta: {route_badge} | "
        f"Territorio: {terr_display} | "
        f"Verificación: {audit_status} | Latencia: {telemetry.total_latency_ms:.0f} ms"
    )

    with st.expander(expander_title, expanded=False):
        tab_route, tab_audit, tab_docs, tab_perf = st.tabs(
            [
                "1. Enrutamiento y Correferencia",
                "2. Guardrail Numérico (Nodo 5)",
                f"3. Evidencia Normativa ({len(telemetry.retrieved_docs)} Chunks)",
                "4. Latencias y Modelos",
            ]
        )

        with tab_route:
            c1, c2, c3 = st.columns(3)
            c1.metric("Intención Detectada", plan.intent)
            c2.metric("Decisión de Ruta", plan.route_decision)
            c3.metric("Territorio Activo", terr_display)

            st.markdown(f"**Consulta Original del Turno:** `{telemetry.user_query}`")
            st.markdown(f"**Consulta Autocontenida Resuelta (`effective_query`):** `{plan.effective_query or telemetry.user_query}`")
            st.markdown(
                f"**Encuadramiento VI ALEH:** Oficio=`{plan.oficio or 'N/A'}` | "
                f"Categoría=`{plan.categoria_aleh or 'N/A'}` | "
                f"Área Funcional=`{plan.area_aleh or 'N/A'}`"
            )
            if len(plan.territorios) > 1 or tel.retrieval_hop > 0:
                par_lbl = _short_territory_display(plan.territorio_label, plan.territorios)
                st.caption(
                    f"Territorios paralelos: `{par_lbl}` ({len(plan.territorios)}) | "
                    f"Saltos de expansión (`retrieval_hop`): `{tel.retrieval_hop}`"
                )

        with tab_audit:
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Estado Guardrail Salida", "PASSED" if telemetry.audit_report.passed else "WARN")
            a2.metric("Cifras Literales (Corpus)", len(telemetry.audit_report.verified_numbers))
            a3.metric("Cálculos Derivados", len(telemetry.audit_report.derived_numbers))
            a4.metric("Cifras No Verificadas", len(telemetry.audit_report.unverified_numbers))

            if telemetry.audit_report.verified_numbers:
                st.success(
                    "Importes (€) y porcentajes (%) verificados literalmente contra los fragmentos de Qdrant: "
                    + ", ".join(f"`{n}`" for n in telemetry.audit_report.verified_numbers)
                )
            if telemetry.audit_report.derived_numbers:
                st.info(
                    "Importes calculados mediante fórmulas trazables (operandos verificados en corpus): "
                    + ", ".join(f"`{n}`" for n in telemetry.audit_report.derived_numbers)
                )
            if telemetry.audit_report.unverified_numbers:
                st.error(
                    "Cifras no localizadas literalmente en los chunks: "
                    + ", ".join(f"`{n}`" for n in telemetry.audit_report.unverified_numbers)
                )
            for w in telemetry.audit_report.warnings:
                st.info(w)

            if telemetry.citas_normativas:
                st.markdown("#### Citas Normativas Estructuradas")
                citas_rows = [
                    {
                        "Norma": c.norma,
                        "Capa": c.capa_normativa,
                        "Artículo / Tabla": c.articulo_o_tabla,
                        "Extracto Clave": c.extracto_clave,
                    }
                    for c in telemetry.citas_normativas
                ]
                st.dataframe(citas_rows, use_container_width=True, hide_index=True)

        with tab_docs:
            if not telemetry.retrieved_docs:
                st.info("Este turno se resolvió por cortocircuito determinista (0 llamadas a Qdrant/Cohere).")
            else:
                for idx, doc in enumerate(telemetry.retrieved_docs, start=1):
                    score_val = doc.rerank_score if doc.rerank_score is not None else doc.score
                    st.markdown(
                        f"**#{idx} — [{doc.capa_normativa.upper()}] {doc.norma_titulo}**  \n"
                        f"`Territorio: {doc.territorio}` | `Sección: {doc.titulo_o_capitulo}` | "
                        f"`Ref: {doc.articulo}` | `Tipo: {doc.tipo_contenido}` | "
                        f"**Cohere Rerank Score: `{score_val:.4f}`**"
                    )
                    st.code(doc.text, language="markdown")

        with tab_perf:
            tu = telemetry.token_usage
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Tokens Totales", f"{tu.total_tokens:,}")
            m2.metric("Entrada (Input)", f"{tu.input_tokens:,}")
            m3.metric("Salida (Output)", f"{tu.output_tokens:,}")
            m4.metric("Embeddings (Calls / Hit)", f"{tu.embedding_calls} / {tu.embedding_cache_hits}")
            m5.metric("Cohere Search Units", f"{tu.cohere_search_units} ({tu.cohere_calls} calls)")

            if tu.thoughts_tokens or tu.cached_tokens or tu.llm_failovers:
                st.caption(
                    f"Thoughts: `{tu.thoughts_tokens:,}` tok | "
                    f"Context Cache: `{tu.cached_tokens:,}` tok | "
                    f"Llamadas LLM: `{tu.llm_calls}` | "
                    f"Failovers LLM: `{tu.llm_failovers}` "
                    f"(429=`{tu.error_counts.get('429', 0)}`, 503/504=`{tu.error_counts.get('503_504', 0)}`, trunc=`{tu.error_counts.get('truncated', 0)}`)"
                )

            if tu.steps:
                st.markdown("#### Consumo Paso a Paso por Nodo / Proveedor")
                step_rows = [
                    {
                        "#": idx,
                        "Paso": step.step,
                        "Proveedor": step.provider,
                        "Modelo": step.model,
                        "Estado": step.status,
                        "Input Tok": step.input_tokens,
                        "Output Tok": step.output_tokens,
                        "Thoughts Tok": step.thoughts_tokens,
                        "Total Tok": step.total_tokens,
                        "API Calls": step.api_calls,
                        "Cache Hit": step.cache_hit,
                        "Chars": step.chars,
                        "Cohere Units": step.search_units,
                        "Docs": step.docs_reranked,
                        "Latencia (ms)": step.latency_ms,
                    }
                    for idx, step in enumerate(tu.steps, start=1)
                ]
                st.dataframe(step_rows, use_container_width=True, hide_index=True)

            st.markdown("#### Desglose de Latencia por Nodo (ms)")
            st.json(tel.node_timings_ms)
            st.markdown("#### Modelos Utilizados en cada Etapa")
            st.json(tel.models_used)


def _render_sidebar(service: AiHorecaEngineService) -> str:
    """Renderiza la barra lateral con consultas recientes, contexto detectado, modo técnico y aviso legal."""
    with st.sidebar:
        st.markdown('<div class="ah-sidebar-brand">AiHoreca</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="ah-sidebar-subtitle">Convenios colectivos de España</div>',
            unsafe_allow_html=True,
        )

        col_new, col_del = st.columns(2)
        with col_new:
            if st.button("Nueva consulta", type="primary", use_container_width=True):
                new_sid = f"ses-{uuid.uuid4().hex[:6]}"
                st.session_state.visitor_session_ids.insert(0, new_sid)
                st.session_state.active_session_id = new_sid
                st.rerun()
        with col_del:
            if st.button("Reiniciar", type="secondary", use_container_width=True):
                service.reset_or_delete_session(st.session_state.active_session_id)
                st.session_state.turn_telemetry_cache.pop(st.session_state.active_session_id, None)
                st.rerun()

        st.markdown('<div class="ah-sidebar-section-label">Consultas recientes</div>', unsafe_allow_html=True)
        visitor_sids: list[str] = st.session_state.visitor_session_ids
        if st.session_state.active_session_id not in visitor_sids:
            visitor_sids.insert(0, st.session_state.active_session_id)

        sessions = service.list_visitor_sessions(visitor_sids)
        session_map = {s.session_id: s for s in sessions}
        session_ids = [s.session_id for s in sessions]
        if st.session_state.active_session_id not in session_ids:
            session_ids.insert(0, st.session_state.active_session_id)

        session_labels = {
            sid: _format_session_label(session_map.get(sid), sid)
            for sid in session_ids
        }
        selected_sid = st.selectbox(
            "Historial de consultas",
            options=session_ids,
            index=session_ids.index(st.session_state.active_session_id),
            format_func=lambda x: session_labels.get(x, x),
            label_visibility="collapsed",
        )
        if selected_sid != st.session_state.active_session_id:
            st.session_state.active_session_id = selected_sid
            st.rerun()

        st.markdown('<div class="ah-sidebar-section-label">Contexto de la consulta</div>', unsafe_allow_html=True)
        slots = service.get_session_slots(st.session_state.active_session_id)
        terr_lbl = _short_territory_display(slots.active_territorio) if slots.active_territorio else "Pendiente de consulta"
        oficio_lbl = slots.active_oficio_coloquial or "Sin especificar"
        cat_lbl = slots.active_categoria_aleh or "Sin especificar"
        area_lbl = slots.active_area_funcional_aleh or ""

        context_rows = [
            ("Territorio", terr_lbl),
            ("Puesto", oficio_lbl),
            ("Categoría VI ALEH", cat_lbl),
        ]
        if area_lbl:
            context_rows.append(("Área funcional", area_lbl))

        rows_html = "".join(
            f'<div class="ah-context-row">'
            f'<span class="ah-context-key">{html.escape(k)}</span>'
            f'<span class="ah-context-val">{html.escape(v)}</span>'
            f"</div>"
            for k, v in context_rows
        )
        pending_html = (
            f'<div class="ah-context-pending">Aclaración pendiente: {html.escape(slots.pending_clarification_query)}</div>'
            if slots.pending_clarification_query
            else ""
        )
        st.markdown(f'<div class="ah-context-card">{rows_html}{pending_html}</div>', unsafe_allow_html=True)

        st.divider()

        st.toggle(
            "Modo auditoría técnica",
            key="technical_audit_mode",
            help="Muestra bajo cada respuesta el desglose técnico de rutas, fragmentos recuperados, verificación numérica y latencias.",
        )

        st.markdown(
            f"""
            <div class="ah-sidebar-legal">
              <strong>Aviso legal y privacidad</strong>
              <p>
                Versión demo orientativa: puede contener errores y no sustituye una consulta profesional.
                No introduzcas datos personales. Borrado automático tras <strong>{SESSION_RETENTION_DAYS} días</strong>
                de inactividad (art. 5.1.e RGPD).
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Leer condiciones completas", expanded=False):
            st.markdown(
                "- **Carácter orientativo:** verifica siempre salarios, pluses y criterios con un graduado social, "
                "abogado laboralista o asesoría y en el boletín oficial vigente (BOE/BOP).\n"
                "- **Auditorías de calidad:** las consultas se guardan sin datos personales para mejorar la precisión "
                f"y se suprimen automáticamente a los **{SESSION_RETENTION_DAYS} días** de inactividad.\n"
                "- **Capacidad diaria:** demo gratuita con cupo diario limitado; si se completa, se restablece al día siguiente."
            )

        if CONTACT_EMAIL:
            st.link_button(
                f"Contacto · {CONTACT_EMAIL}",
                f"mailto:{CONTACT_EMAIL}?subject=Comentarios%20sobre%20AiHoreca",
                use_container_width=True,
            )

    return st.session_state.active_session_id


def _build_legal_notice_list_html() -> str:
    """Genera la lista HTML estructurada con todos los avisos legales, de demo y de privacidad."""
    safe_email = html.escape(CONTACT_EMAIL) if CONTACT_EMAIL else ""
    contact_li = (
        f'<li><strong>Contacto y reporte de errores:</strong> para dudas, sugerencias o avisos de mejora, escribe a '
        f'<a href="mailto:{safe_email}?subject=Comentarios%20sobre%20AiHoreca">{safe_email}</a>.</li>'
        if safe_email
        else ""
    )
    return (
        '<ul class="ah-notice-list">'
        "<li><strong>Versión demo orientativa:</strong> herramienta en fase de demostración técnica; las respuestas "
        "pueden contener errores, imprecisiones u omisiones, o quedar desactualizadas ante nuevas publicaciones oficiales.</li>"
        "<li><strong>No sustituye asesoramiento profesional:</strong> la información ofrecida tiene carácter meramente "
        "orientativo y no reemplaza la consulta con un abogado laboralista, graduado social, gestoría o servicio sindical cualificado.</li>"
        "<li><strong>Contraste obligatorio en fuentes oficiales:</strong> comprueba siempre cualquier importe salarial, "
        "complemento o derecho laboral directamente en el boletín oficial vigente (BOE, BOP o diario autonómico).</li>"
        f"<li><strong>Privacidad y borrado automático (RGPD):</strong> no introduzcas datos personales o identificativos "
        "(nombre, DNI/NIE, empresa, teléfono o nóminas). Las consultas se utilizan únicamente para auditorías internas de calidad "
        f"y se eliminan automáticamente tras <strong>{SESSION_RETENTION_DAYS} días</strong> de inactividad (art. 5.1.e RGPD).</li>"
        "<li><strong>Capacidad diaria limitada:</strong> al tratarse de una demo abierta y gratuita, existe un cupo diario de consultas; "
        "en momentos de alta demanda el asistente puede pausarse temporalmente y volver a estar disponible al día siguiente.</li>"
        f"{contact_li}"
        "</ul>"
    )


_CAPACITY_ERROR_MARKERS: tuple[str, ...] = (
    "429",
    "resource_exhausted",
    "quota",
    "rate limit",
    "503",
    "504",
    "unavailable",
    "deadline_exceeded",
    "failover",
    "fallback fallaron",
)


def _is_capacity_or_quota_error(exc: Exception) -> bool:
    """Detecta si una excepción procede de saturación o límite de capacidad del servicio."""
    msg = str(exc or "").lower()
    return any(marker in msg for marker in _CAPACITY_ERROR_MARKERS)


def _format_user_friendly_turn_error(
    exc: Exception,
    contact_email: Optional[str] = None,
) -> tuple[str, str]:
    """Devuelve `(etiqueta_estado, mensaje_amable)` ocultando trazas técnicas al usuario final."""
    resolved_email = (CONTACT_EMAIL if contact_email is None else contact_email).strip()
    if _is_capacity_or_quota_error(exc):
        contact_hint = (
            f"; si quieres probar un caso concreto o enviarnos comentarios, escribe a `{resolved_email}`."
            if resolved_email
            else "."
        )
        return (
            "Capacidad temporalmente completa",
            "Esta demo ha alcanzado el límite de consultas gratuitas disponibles en este momento. "
            f"La capacidad se restablece automáticamente al día siguiente{contact_hint}",
        )
    contact_hint = (
        f"; si el problema persiste, escríbenos a `{resolved_email}`."
        if resolved_email
        else "."
    )
    return (
        "No se pudo completar la consulta",
        "Ha ocurrido una incidencia temporal al procesar tu consulta. Inténtalo de nuevo en unos segundos"
        f"{contact_hint}",
    )


def _check_demo_rate_limit(
    turns_used: int,
    last_turn_ts: Optional[float],
    now_ts: float,
    max_turns: int = DEMO_MAX_TURNS_PER_SESSION,
    min_interval_s: float = DEMO_MIN_SECONDS_BETWEEN_TURNS,
    contact_email: Optional[str] = None,
) -> Optional[str]:
    """Aplica límites suaves por visita para proteger la disponibilidad de la demo pública."""
    resolved_email = (CONTACT_EMAIL if contact_email is None else contact_email).strip()
    if max_turns > 0 and turns_used >= max_turns:
        contact_hint = (
            f" o escríbenos a `{resolved_email}` si necesitas ampliar pruebas."
            if resolved_email
            else "."
        )
        return (
            f"Has alcanzado el límite orientativo de **{max_turns} consultas en esta visita** "
            f"para mantener la demo disponible para todos los usuarios. Vuelve a intentarlo más tarde{contact_hint}"
        )
    if last_turn_ts is not None and min_interval_s > 0 and (now_ts - last_turn_ts) < min_interval_s:
        wait_s = max(1, int(round(min_interval_s - (now_ts - last_turn_ts))))
        return f"Por favor, espera {wait_s} s antes de enviar la siguiente consulta."
    return None


def _render_demo_privacy_notice(expanded: bool) -> None:
    """Renderiza el aviso de versión demo, alcance jurídico y privacidad RGPD."""
    notice_html = _build_legal_notice_list_html()
    if expanded:
        st.markdown(
            f"""
            <div class="ah-notice-card">
              <div class="ah-notice-title">Aviso importante · Versión demo, rigor legal y privacidad</div>
              {notice_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    with st.expander(
        "Aviso demo orientativa · Puede contener errores y no sustituye consulta profesional",
        expanded=False,
    ):
        st.markdown(notice_html, unsafe_allow_html=True)


def _render_empty_landing() -> None:
    """Renderiza la cabecera editorial, el aviso legal completo y las consultas iniciales sugeridas."""
    st.markdown(
        """
        <div class="ah-hero">
          <div class="ah-eyebrow">Consulta jurídico-laboral · Hostelería</div>
          <h1 class="ah-title">AiHoreca · Convenios colectivos de España</h1>
          <p class="ah-scope">
            Cobertura en toda España (50 provincias, Ceuta y Melilla), VI Acuerdo Laboral Estatal (ALEH)
            y Estatuto de los Trabajadores. Pregunta por salarios, jornadas, festivos, nocturnidad o permisos con sus fuentes oficiales.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_demo_privacy_notice(expanded=True)

    st.markdown('<div class="ah-starter-heading">Consultas habituales en el sector</div>', unsafe_allow_html=True)
    cols = st.columns(len(STARTER_QUERIES))
    for idx, (col, (label, full_query, meta)) in enumerate(zip(cols, STARTER_QUERIES)):
        with col:
            if st.button(label, key=f"starter_{idx}", type="secondary", use_container_width=True):
                st.session_state.pending_prompt = full_query
                st.rerun()
            st.caption(meta)


def _render_active_header(active_territory: Optional[str]) -> None:
    """Renderiza la cabecera compacta durante una conversación activa."""
    pill_html = (
        f'<span class="ah-territory-pill">{html.escape(_short_territory_display(active_territory))}</span>'
        if active_territory
        else ""
    )
    st.markdown(
        f"""
        <div class="ah-header-compact">
          <div>
            <div class="ah-eyebrow">Consulta jurídico-laboral · Hostelería</div>
            <h1 class="ah-title">AiHoreca · Convenios colectivos de España</h1>
          </div>
          {pill_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="AiHoreca · Convenios colectivos de España",
        page_icon=ASSISTANT_AVATAR_SVG,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_editorial_theme()

    service = get_engine_service()
    _init_ui_state(service)
    active_sid = _render_sidebar(service)
    technical_mode = bool(st.session_state.get("technical_audit_mode", False))

    persisted_turns = service.get_session_turns(active_sid)
    session_telemetry: dict[int, TurnExecutionPayload] = st.session_state.turn_telemetry_cache.setdefault(
        active_sid, {}
    )

    if not persisted_turns:
        _render_empty_landing()
    else:
        slots = service.get_session_slots(active_sid)
        _render_active_header(slots.active_territorio)
        _render_demo_privacy_notice(expanded=False)

    for t in persisted_turns:
        t_idx = int(t["turn_index"])
        with st.chat_message("user", avatar=USER_AVATAR_SVG):
            st.markdown(t["user_query"])
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR_SVG):
            st.markdown(t["final_response"])
            if t_idx in session_telemetry:
                payload_t = session_telemetry[t_idx]
                _render_turn_sources_drawer(payload_t)
                freshness_t = _build_source_freshness_notice(payload_t.retrieved_docs or [])
                _render_advisor_export_drawer(
                    session_id=active_sid,
                    turn_index=t_idx,
                    user_query=t["user_query"],
                    final_response=t["final_response"],
                    items=_collect_turn_source_items(payload_t),
                    territory_label=_short_territory_display(payload_t.plan.territorio_label, payload_t.plan.territorios)
                    if (payload_t.plan.territorio_label or payload_t.plan.territorios)
                    else None,
                    freshness_note=freshness_t[0] if freshness_t else None,
                )
                if technical_mode:
                    _render_turn_xray_panel(payload_t)
            else:
                _render_advisor_export_drawer(
                    session_id=active_sid,
                    turn_index=t_idx,
                    user_query=t["user_query"],
                    final_response=t["final_response"],
                    items=[],
                    territory_label=_short_territory_display(t["territorio"]) if t.get("territorio") else None,
                )
                if technical_mode:
                    st.caption(
                        f"Turno histórico #{t_idx} | Ruta: `{t['route_decision']}` | "
                        f"Territorio: `{t['territorio'] or 'N/A'}` | "
                        f"Consulta resuelta: `{t['effective_query']}` | "
                        f"Verificación: `{'PASSED' if t['audit_passed'] else 'WARN'}`"
                    )
            _render_turn_feedback_controls(
                service=service,
                session_id=active_sid,
                turn_index=t_idx,
                current_feedback=t.get("user_feedback", "SIN_VOTO"),
            )

    st.markdown(
        f'<div class="ah-micro-footer">'
        f"Versión demo orientativa · Puede contener errores y no sustituye asesoramiento laboral profesional · "
        f"No introduzcas datos personales (borrado automático en {SESSION_RETENTION_DAYS} días)."
        f"</div>",
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("demo_turns_used", 0)
    st.session_state.setdefault("demo_last_turn_ts", None)

    typed_input = st.chat_input(
        "Consulta salarios, jornadas, permisos o festivos en cualquier provincia..."
    )
    pending_prompt = st.session_state.pop("pending_prompt", None)
    user_input = pending_prompt or typed_input

    if user_input:
        now_ts = time.monotonic()
        limit_msg = _check_demo_rate_limit(
            turns_used=int(st.session_state.get("demo_turns_used", 0)),
            last_turn_ts=st.session_state.get("demo_last_turn_ts"),
            now_ts=now_ts,
        )
        if limit_msg:
            st.warning(limit_msg)
            return

        with st.chat_message("user", avatar=USER_AVATAR_SVG):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR_SVG):
            status_title = "Analizando consulta laboral..." if technical_mode else "Consultando normativa aplicable..."
            with st.status(status_title, expanded=True) as status:
                terr_progress: dict[str, Any] = {"total": 0, "done": 0, "slot": None}

                def _on_node_update(node_name: str, update: dict[str, Any]) -> None:
                    if node_name == "route_turn":
                        _, _, _, terrs = _extract_plan_fields(update)
                        terr_progress["total"] = len(terrs)
                    if node_name == "retrieve_progress":
                        done = int(update.get("done") or 0)
                        total = int(update.get("total") or terr_progress["total"] or 0)
                        terr_progress["done"] = done
                        status.update(
                            label=f"Recuperando convenios ({done}/{total})...",
                            state="running",
                        )
                        if terr_progress["slot"] is None:
                            terr_progress["slot"] = st.empty()
                        terr_progress["slot"].markdown(
                            f"- Convenios provinciales recuperados: **{done}/{total}**"
                        )
                        return

                    label, detail = _format_stream_node_event(
                        node_name,
                        update,
                        technical_mode=technical_mode,
                    )
                    status.update(label=label, state="running")
                    st.markdown(detail)

                try:
                    payload = service.process_chat_turn(
                        session_id=active_sid,
                        query=user_input,
                        on_node_event=_on_node_update,
                    )
                except Exception as exc:
                    err_label, err_msg = _format_user_friendly_turn_error(exc)
                    status.update(label=err_label, state="error", expanded=False)
                    st.warning(err_msg)
                    if technical_mode:
                        st.caption(f"Detalle técnico ({type(exc).__name__}): {str(exc)[:260]}")
                    return

                st.session_state["demo_turns_used"] = int(st.session_state.get("demo_turns_used", 0)) + 1
                st.session_state["demo_last_turn_ts"] = time.monotonic()
                updated_turns = service.get_session_turns(active_sid)
                latest_turn_idx = int(updated_turns[-1]["turn_index"]) if updated_turns else 1
                session_telemetry[latest_turn_idx] = payload
                done_label = (
                    f"Respuesta lista ({payload.total_latency_ms:.0f} ms)"
                    if technical_mode
                    else "Consulta completada"
                )
                status.update(label=done_label, state="complete", expanded=False)

            st.markdown(payload.final_response)
            _render_turn_sources_drawer(payload)
            freshness_now = _build_source_freshness_notice(payload.retrieved_docs or [])
            _render_advisor_export_drawer(
                session_id=active_sid,
                turn_index=latest_turn_idx,
                user_query=user_input,
                final_response=payload.final_response,
                items=_collect_turn_source_items(payload),
                territory_label=_short_territory_display(payload.plan.territorio_label, payload.plan.territorios)
                if (payload.plan.territorio_label or payload.plan.territorios)
                else None,
                freshness_note=freshness_now[0] if freshness_now else None,
            )
            if technical_mode:
                _render_turn_xray_panel(payload)
        st.rerun()


if __name__ == "__main__":
    main()
