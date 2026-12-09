"""Interfaz Interactiva Multi-Sesión y Consola de Auditoría Jurídica en Tiempo Real (`src/app/ui.py`).

Ejecutar con:
    streamlit run src/app/ui.py
"""

from __future__ import annotations

import html
from pathlib import Path
import sys
from typing import Any, Optional
import uuid

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.service import AiHorecaEngineService, SessionSummary, TurnExecutionPayload
from src.config import CONTACT_EMAIL, SESSION_RETENTION_DAYS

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

_EDITORIAL_THEME_CSS = """
<style>
:root {
  --ah-bg: #F8F7F4;
  --ah-sidebar: #EFECE6;
  --ah-card: #FFFFFF;
  --ah-notice: #F4F1EB;
  --ah-user: #F1EEE8;
  --ah-border: #E2DDD5;
  --ah-ink: #1C242B;
  --ah-muted: #5A626A;
  --ah-accent: #6B2D38;
  --ah-accent-hover: #58232D;
  --ah-accent-soft: #F4EAEB;
  --ah-table-head: #F4EFEF;
}

html, body, [data-testid="stAppViewContainer"] {
  background-color: var(--ah-bg);
  color: var(--ah-ink);
  font-family: 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
}

#MainMenu, footer {
  visibility: hidden;
}

[data-testid="stHeader"] {
  background: transparent;
}

[data-testid="stMainBlockContainer"] {
  max-width: 860px;
  padding-top: 1.75rem;
  padding-bottom: 2.25rem;
}

[data-testid="stSidebar"] {
  background-color: var(--ah-sidebar);
  border-right: 1px solid var(--ah-border);
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
  gap: 0.75rem;
}

/* Botones refinados sin aspecto genérico */
[data-testid="stButton"] > button,
[data-testid="stLinkButton"] > a {
  border-radius: 10px;
  font-size: 0.85rem;
  font-weight: 500;
  transition: background-color 0.15s ease, border-color 0.15s ease;
}

[data-testid="stButton"] > button[kind="primary"] {
  background-color: var(--ah-accent);
  border-color: var(--ah-accent);
  color: #FFFFFF;
}

[data-testid="stButton"] > button[kind="primary"]:hover {
  background-color: var(--ah-accent-hover);
  border-color: var(--ah-accent-hover);
}

[data-testid="stButton"] > button[kind="secondary"],
[data-testid="stLinkButton"] > a {
  background-color: var(--ah-card);
  border: 1px solid var(--ah-border);
  color: var(--ah-ink);
}

[data-testid="stButton"] > button[kind="secondary"]:hover,
[data-testid="stLinkButton"] > a:hover {
  border-color: var(--ah-accent);
  color: var(--ah-accent);
}

/* Tarjetas de conversación */
[data-testid="stChatMessage"] {
  background-color: var(--ah-card);
  border: 1px solid var(--ah-border);
  border-radius: 12px;
  padding: 1rem 1.2rem;
  margin-bottom: 0.75rem;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
[data-testid="stChatMessage"]:has(img[alt="user avatar"]) {
  background-color: var(--ah-user);
}

/* Tablas salariales y normativas en respuestas */
[data-testid="stChatMessage"] table {
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
  margin: 0.75rem 0;
  font-size: 0.9rem;
}

[data-testid="stChatMessage"] thead th {
  background-color: var(--ah-table-head);
  color: var(--ah-ink);
  border-bottom: 1px solid var(--ah-border);
  padding: 0.55rem 0.75rem;
  text-align: left;
  font-weight: 600;
}

[data-testid="stChatMessage"] tbody td {
  border-bottom: 1px solid var(--ah-border);
  padding: 0.55rem 0.75rem;
}

/* Expanders limpios */
[data-testid="stExpander"] {
  background-color: var(--ah-card);
  border: 1px solid var(--ah-border);
  border-radius: 10px;
}

/* Caja de entrada de chat */
[data-testid="stChatInput"] textarea {
  border-radius: 12px;
}

/* Componentes editoriales propios */
.ah-sidebar-brand {
  font-family: 'Palatino Linotype', 'Book Antiqua', Georgia, serif;
  font-size: 1.45rem;
  font-weight: 600;
  color: var(--ah-ink);
  line-height: 1.15;
  margin: 0;
}

.ah-sidebar-subtitle {
  font-size: 0.8rem;
  color: var(--ah-muted);
  margin: 0.2rem 0 0.5rem 0;
}

.ah-sidebar-section-label {
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--ah-muted);
  margin: 0.35rem 0 0.25rem 0;
}

.ah-context-card,
.ah-sidebar-legal {
  background-color: var(--ah-card);
  border: 1px solid var(--ah-border);
  border-radius: 10px;
  padding: 0.75rem 0.85rem;
  font-size: 0.8rem;
  color: var(--ah-ink);
}

.ah-context-row {
  display: flex;
  justify-content: space-between;
  gap: 0.5rem;
  padding: 0.2rem 0;
  border-bottom: 1px solid #F1EDE6;
}

.ah-context-row:last-child {
  border-bottom: none;
}

.ah-context-key {
  color: var(--ah-muted);
}

.ah-context-val {
  color: var(--ah-ink);
  font-weight: 500;
  text-align: right;
}

.ah-context-pending {
  margin-top: 0.45rem;
  padding-top: 0.45rem;
  border-top: 1px solid var(--ah-border);
  color: var(--ah-accent);
  font-size: 0.78rem;
}

.ah-sidebar-legal p {
  margin: 0.35rem 0 0 0;
  color: var(--ah-muted);
  line-height: 1.45;
}

.ah-hero {
  background-color: var(--ah-card);
  border: 1px solid var(--ah-border);
  border-radius: 12px;
  padding: 1.4rem 1.5rem;
  margin-bottom: 1rem;
}

.ah-header-compact {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  justify-content: space-between;
  gap: 0.75rem;
  padding-bottom: 0.85rem;
  margin-bottom: 0.9rem;
  border-bottom: 1px solid var(--ah-border);
}

.ah-eyebrow {
  font-size: 0.75rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ah-accent);
  margin: 0 0 0.25rem 0;
}

.ah-title {
  font-family: 'Palatino Linotype', 'Book Antiqua', Georgia, serif;
  font-size: 1.65rem;
  font-weight: 400;
  color: var(--ah-ink);
  line-height: 1.25;
  margin: 0;
}

.ah-header-compact .ah-title {
  font-size: 1.35rem;
}

.ah-scope {
  font-size: 0.92rem;
  color: var(--ah-muted);
  line-height: 1.55;
  margin: 0.55rem 0 0 0;
}

.ah-territory-pill {
  display: inline-block;
  background-color: var(--ah-accent-soft);
  border: 1px solid var(--ah-border);
  color: var(--ah-accent);
  border-radius: 999px;
  padding: 0.25rem 0.75rem;
  font-size: 0.78rem;
  font-weight: 600;
}

.ah-notice-card {
  background-color: var(--ah-notice);
  border: 1px solid var(--ah-border);
  border-left: 3px solid var(--ah-accent);
  border-radius: 10px;
  padding: 1rem 1.2rem;
  margin-bottom: 1.15rem;
}

.ah-notice-title {
  font-size: 0.75rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--ah-accent);
  margin: 0 0 0.5rem 0;
}

.ah-notice-list {
  margin: 0;
  padding-left: 1.1rem;
  color: var(--ah-muted);
  font-size: 0.84rem;
  line-height: 1.55;
}

.ah-notice-list li {
  margin-bottom: 0.3rem;
}

.ah-notice-list li:last-child {
  margin-bottom: 0;
}

.ah-notice-list strong {
  color: var(--ah-ink);
}

.ah-notice-list a {
  color: var(--ah-accent);
  font-weight: 500;
}

.ah-starter-heading {
  font-size: 0.75rem;
  font-weight: 600;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--ah-muted);
  margin: 0.25rem 0 0.5rem 0;
}

.ah-micro-footer {
  font-size: 0.76rem;
  color: var(--ah-muted);
  margin: 0.5rem 0 0.35rem 0;
  line-height: 1.4;
}
</style>
"""


def _inject_editorial_theme() -> None:
    """Inyecta la hoja de estilo editorial granate sobre papel algodón."""
    st.markdown(_EDITORIAL_THEME_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Preparando base normativa de convenios...")
def get_engine_service(code_version: str) -> AiHorecaEngineService:
    """Mantiene una única instancia singleton de `AiHorecaEngineService` y se invalida automáticamente si cambia el código en `src/`."""
    return AiHorecaEngineService.get_instance(code_version=code_version)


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


def _format_stream_node_event(
    node_name: str,
    update: dict[str, Any],
    technical_mode: bool = False,
) -> tuple[str, str]:
    """Traduce una actualización del motor a una descripción legible (natural por defecto, técnica si se activa auditoría)."""
    if not technical_mode:
        if node_name == "analyze_and_route":
            route = update.get("route_decision", "")
            terrs = update.get("territorios_normalizados") or []
            terr_lbl = _short_territory_display(update.get("territorio_normalizado"), terrs)
            if route == "block_out_of_scope":
                return "Consulta fuera de ámbito laboral de hostelería", "- Verificando alcance de la consulta."
            if route == "ask_clarification":
                return "Se necesita concretar algún dato antes de responder", "- Solicitando aclaración sobre territorio o puesto."
            return (
                f"Identificado ámbito aplicable ({terr_lbl}); consultando normativa...",
                f"- Ámbito detectado: **{terr_lbl}**",
            )
        if node_name == "retrieve_state_layers":
            return (
                "Consultando VI ALEH y Estatuto de los Trabajadores...",
                "- Revisando acuerdo estatal de hostelería y normativa laboral general.",
            )
        if node_name == "retrieve_territory":
            timings = update.get("branch_timings") or []
            terr_name = timings[-1][0].split(":", 1)[-1] if timings else "provincial"
            return (
                f"Consultando el convenio de {terr_name}...",
                f"- Revisando artículos y tablas del convenio de **{terr_name}**.",
            )
        if node_name == "verify_retrieval":
            if update.get("needs_retrieval_expansion"):
                return (
                    "Ampliando remisiones entre artículos y anexos...",
                    "- Contrastando referencias cruzadas del convenio.",
                )
            return (
                "Contrastando artículos y tablas salariales...",
                "- Comprobando vigencia y jerarquía entre normas.",
            )
        if node_name == "expand_retrieval":
            return (
                "Completando artículos complementarios...",
                "- Incorporando anexos y tablas relacionadas.",
            )
        if node_name == "synthesize_response":
            return (
                "Redactando respuesta con referencias oficiales...",
                "- Estructurando explicación y fuentes citadas.",
            )
        if node_name == "audit_output":
            if update.get("audit_needs_retry"):
                return (
                    "Verificando cifras y citas normativas...",
                    "- Recalculando importes y referencias para asegurar exactitud.",
                )
            return (
                "Revisión documental completada",
                "- Citas y cifras contrastadas con los textos oficiales.",
            )
        if node_name in ("block_out_of_scope", "ask_clarification"):
            return (
                "Preparando respuesta orientativa...",
                "- Respuesta directa generada.",
            )
        return ("Procesando consulta...", "- Avanzando en el análisis normativo.")

    if node_name == "analyze_and_route":
        route = update.get("route_decision", "")
        terrs = update.get("territorios_normalizados") or []
        terr_lbl = _short_territory_display(update.get("territorio_normalizado"), terrs)
        if route == "block_out_of_scope":
            return "Guardrail de entrada completado", f"- **Enrutamiento:** Bloqueo determinista (`{update.get('intent', 'OUT_OF_SCOPE')}`)"
        if route == "ask_clarification":
            return "Clarificación contextual requerida", "- **Gatekeeper HITL:** Faltan datos mínimos antes de recuperar tablas"
        return (
            "Enrutamiento completado; recuperando normativa en paralelo...",
            f"- **Análisis y ruta (`analyze_and_route`):** `{update.get('intent', 'HOSPITALITY_CORE')}` | Territorios: `{terr_lbl}`",
        )
    if node_name == "retrieve_state_layers":
        docs = update.get("branch_docs") or []
        return (
            "Capas estatales (ET + ALEH) recuperadas",
            f"- **Rama estatal (`retrieve_state_layers`):** `{len(docs)}` candidatos (Estatuto + VI ALEH)",
        )
    if node_name == "retrieve_territory":
        docs = update.get("branch_docs") or []
        timings = update.get("branch_timings") or []
        terr_name = timings[-1][0].split(":", 1)[-1] if timings else "provincial"
        return (
            f"Convenio de {terr_name} recuperado",
            f"- **Rama territorial (`retrieve_territory:{terr_name}`):** `{len(docs)}` candidatos híbridos",
        )
    if node_name == "verify_retrieval":
        docs = update.get("retrieved_docs") or []
        if bool(update.get("needs_retrieval_expansion")):
            refs = [f"{r.get('territorio')}:{r.get('ref_label')}" for r in (update.get("missing_cross_refs") or [])]
            return (
                "Remisiones internas detectadas; ejecutando 2.º salto...",
                f"- **Verificación (`verify_retrieval`):** `{len(docs)}` fragmentos reranqueados; remisiones ausentes: `{', '.join(refs)}`",
            )
        return (
            "Contexto verificado; redactando dictamen jurídico...",
            f"- **Verificación (`verify_retrieval`):** `{len(docs)}` fragmentos reranqueados y validados",
        )
    if node_name == "expand_retrieval":
        docs = update.get("retrieved_docs") or []
        return (
            "2.º salto completado; redactando dictamen jurídico...",
            f"- **Expansión (`expand_retrieval`):** Contexto ampliado a `{len(docs)}` fragmentos (hop 1)",
        )
    if node_name == "synthesize_response":
        return (
            "Dictamen generado; ejecutando auditoría determinista...",
            "- **Síntesis jurídica (`synthesize_response`):** Redacción estructurada y citas generadas",
        )
    if node_name == "audit_output":
        if update.get("audit_needs_retry"):
            return (
                "Auditoría solicitó corrección; reintentando síntesis...",
                "- **Auditoría (`audit_output`):** Detectada cifra/cita revisable; autocorrección (reintento 1/1)",
            )
        audit = update.get("audit_report") or {}
        state_lbl = "PASSED" if audit.get("passed", True) else "CON AVISO"
        return (
            "Auditoría determinista completada",
            f"- **Auditoría (`audit_output`):** Resultado `{state_lbl}`",
        )
    if node_name in ("block_out_of_scope", "ask_clarification"):
        return (
            "Respuesta directa generada (0 tokens extra)",
            f"- **Cortocircuito (`{node_name}`):** Respuesta determinista preparada",
        )
    return (f"Ejecutado nodo `{node_name}`", f"- Nodo `{node_name}` completado")


def _render_turn_sources_drawer(telemetry: TurnExecutionPayload) -> None:
    """Muestra las fuentes consultadas de forma comprensible para cualquier usuario."""
    citas = telemetry.citas_normativas or []
    docs = telemetry.retrieved_docs or []
    if not citas and not docs:
        return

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

    with st.expander(f"Fuentes consultadas ({len(items)})", expanded=False):
        for idx, (norma, ref, extracto) in enumerate(items, start=1):
            ref_part = f" · {ref}" if ref else ""
            st.markdown(f"**{idx}. {norma}{ref_part}**")
            if extracto:
                st.caption(extracto)


def _render_turn_xray_panel(telemetry: TurnExecutionPayload) -> None:
    """Renderiza el panel desplegable de auditoría técnica (telemetría RAG + Guardrail Nodo 5)."""
    route_badge = {
        "parallel_retrieve": "RAG Híbrido 3 Capas + Síntesis",
        "ask_clarification": "Gatekeeper HITL (Falta Contexto)",
        "block_out_of_scope": "Guardrail de Entrada (Bloqueo 0 Tokens)",
    }.get(telemetry.route_decision, telemetry.route_decision)

    terr_display = (
        _short_territory_display(telemetry.territorio_normalizado, telemetry.territorios_normalizados)
        if (telemetry.territorio_normalizado or telemetry.territorios_normalizados)
        else (telemetry.provincia_detectada or "Estatal/N/A")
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
            c1.metric("Intención Detectada", telemetry.intent)
            c2.metric("Decisión de Ruta", telemetry.route_decision)
            c3.metric("Territorio Activo", terr_display)

            st.markdown(f"**Consulta Original del Turno:** `{telemetry.user_query}`")
            st.markdown(f"**Consulta Autocontenida Resuelta (`effective_query`):** `{telemetry.effective_query}`")
            if telemetry.query_busqueda_hibrida:
                st.markdown(f"**Query Enriquecida para Qdrant:** `{telemetry.query_busqueda_hibrida}`")
            st.markdown(
                f"**Encuadramiento VI ALEH:** Oficio=`{telemetry.oficio_coloquial_detectado or 'N/A'}` | "
                f"Categoría=`{telemetry.categoria_profesional_aleh or 'N/A'}` | "
                f"Área Funcional=`{telemetry.area_funcional_aleh or 'N/A'}`"
            )
            if len(telemetry.territorios_normalizados) > 1 or telemetry.retrieval_hop > 0:
                par_lbl = _short_territory_display(
                    telemetry.territorio_normalizado,
                    telemetry.territorios_normalizados,
                )
                st.caption(
                    f"Territorios paralelos (`Send`): `{par_lbl}` ({len(telemetry.territorios_normalizados)}) | "
                    f"Saltos de expansión (`retrieval_hop`): `{telemetry.retrieval_hop}`"
                )
            if telemetry.motivo_clasificacion:
                st.caption(f"Motivo del clasificador: {telemetry.motivo_clasificacion}")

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
                    f"(429=`{tu.rate_limit_429_count}`, 503/504=`{tu.server_503_504_count}`, trunc=`{tu.truncated_retries}`)"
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
            st.json(telemetry.node_timings_ms)
            st.markdown("#### Modelos Utilizados en cada Etapa")
            st.json(telemetry.models_used)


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
                f"y se suprimen automáticamente a los **{SESSION_RETENTION_DAYS} días** de inactividad."
            )

        st.link_button(
            f"Contacto · {CONTACT_EMAIL}",
            f"mailto:{CONTACT_EMAIL}?subject=Comentarios%20sobre%20AiHoreca",
            use_container_width=True,
        )

    return st.session_state.active_session_id


def _build_legal_notice_list_html() -> str:
    """Genera la lista HTML estructurada con todos los avisos legales, de demo y de privacidad."""
    safe_email = html.escape(CONTACT_EMAIL)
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
        f'<li><strong>Contacto y reporte de errores:</strong> para dudas, sugerencias o avisos de mejora, escribe a '
        f'<a href="mailto:{safe_email}?subject=Comentarios%20sobre%20AiHoreca">{safe_email}</a>.</li>'
        "</ul>"
    )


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

    service = get_engine_service(AiHorecaEngineService.compute_code_version())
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
                _render_turn_sources_drawer(session_telemetry[t_idx])
                if technical_mode:
                    _render_turn_xray_panel(session_telemetry[t_idx])
            elif technical_mode:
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

    typed_input = st.chat_input(
        "Consulta salarios, jornadas, permisos o festivos en cualquier provincia..."
    )
    pending_prompt = st.session_state.pop("pending_prompt", None)
    user_input = pending_prompt or typed_input

    if user_input:
        with st.chat_message("user", avatar=USER_AVATAR_SVG):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR_SVG):
            status_title = "Analizando consulta laboral..." if technical_mode else "Consultando normativa aplicable..."
            with st.status(status_title, expanded=True) as status:
                def _on_node_update(node_name: str, update: dict[str, Any]) -> None:
                    label, detail = _format_stream_node_event(
                        node_name,
                        update,
                        technical_mode=technical_mode,
                    )
                    status.update(label=label, state="running")
                    st.markdown(detail)

                payload = service.process_chat_turn(
                    session_id=active_sid,
                    query=user_input,
                    on_node_event=_on_node_update,
                )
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
            if technical_mode:
                _render_turn_xray_panel(payload)
        st.rerun()


if __name__ == "__main__":
    main()
