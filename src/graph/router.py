"""Lógica del Router Jurídico (`N1 · route_turn`) y respuestas directas HITL (`N2 · respond_direct`)."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable, Optional

from src.config import GEMINI_LITE_MODEL
from src.domain.dates import EXPLICIT_DATE_MENTION_RE
from src.domain.territories import (
    ALL_TERRITORIES_SENTINEL,
    canonical_indexed_territories,
    canonicalize_territory,
    collapse_multiprovincial_territories,
    format_supported_territories_display,
    format_territory_scope_label,
    normalize_text,
    pretty_territory_label,
)
from src.graph.memory import SessionMemoryStore
from src.graph.prompts import build_router_system_instruction
from src.graph.state import (
    AuditReport,
    GraphNodeRoute,
    IntentCategory,
    LegalGraphState,
    QueryAnalysisSchema,
    RouteDecision,
    RoutePlan,
    SessionContext,
    SessionContextSlots,
    TerritoryScope,
    TurnTelemetry,
)

logger = logging.getLogger(__name__)

# Atajos deterministas simétricamente multilingües (ES / CA / GL / EU)
GREETING_OR_FAREWELL_RE = re.compile(
    r"^[¡¿]*(?:"
    # Castellano
    r"hola(?:\s+qu[eé]\s+tal|\s+buenas(?:\s+tardes|\s+noches)?)?|"
    r"buenos\s+d[ií]as|buenas\s+(?:tardes|noches)|buenas|qu[eé]\s+tal|saludos|"
    r"adi[oó]s|hasta\s+luego|hasta\s+pronto|muchas\s+gracias|gracias|"
    # Catalán / Valenciano / Balear
    r"bon\s+dia|bona\s+tarda|bon\s+vespre|bona\s+nit|ad[eé]u|moltes\s+gr[aà]cies|gr[aà]cies|"
    # Gallego
    r"bo\s+d[ií]a|boas\s+(?:tardes|noites)|boas|adeus|moitas\s+grazas|grazas|"
    # Euskera
    r"kaixo|egun\s+on|arratsalde\s+on|gabon|agur|eskerrik\s+asko|mila\s+esker"
    r")\b[!.? ]*$",
    re.IGNORECASE,
)

GLOBAL_COMPARISON_RE = re.compile(
    r"\b(?:"
    # Castellano
    r"(?:cada|todas?\s+las)\s+provincias?|da\s+igual\s+(?:en\s+qu[eé]\s+)?provincia|"
    r"en\s+ninguna\s+provincia|de\s+toda\s+espa[nñ]a|comparativa\s+general|ranking\s+de\s+provincias|"
    # Catalán / Valenciano / Balear
    r"totes\s+les\s+prov[ií]ncies|cada\s+prov[ií]ncia|de\s+tot\s+espanya|"
    # Gallego
    r"todas\s+as\s+provincias|de\s+toda\s+(?:galicia|espa[nñ]a)|"
    # Euskera
    r"probintzia\s+guztiak|probintzia\s+bakoitzeko|espainia\s+osoan"
    r")\b",
    re.IGNORECASE,
)


def clone_telemetry(state: LegalGraphState) -> TurnTelemetry:
    tel = state.get("telemetry")
    if isinstance(tel, TurnTelemetry):
        return tel.model_copy(deep=True)
    if isinstance(tel, dict):
        return TurnTelemetry.model_validate(tel)
    return TurnTelemetry()


def build_greeting_shortcut_state(
    query: str,
    slots: SessionContextSlots,
    telemetry: TurnTelemetry,
    t0: float,
) -> LegalGraphState:
    """Construye un `RoutePlan` determinista de coste 0 tokens para saludos o cortesía aislada."""
    telemetry.node_timings_ms["route_turn"] = round((time.perf_counter() - t0) * 1000, 2)
    telemetry.models_used["route_turn"] = "cpu_deterministic_shortcut"
    active_terr = slots.active_territorio
    scope: TerritoryScope = (
        "all_territories"
        if active_terr == ALL_TERRITORIES_SENTINEL
        else ("territorial" if active_terr else "state_only")
    )
    plan = RoutePlan(
        intent="HOSPITALITY_CORE",
        route="respond_direct",
        route_decision="ask_clarification",
        scope=scope,
        territorios=[active_terr] if active_terr else [],
        territorio_label=active_terr,
        effective_query=query,
        requiere_bbdd=False,
        requiere_convenio_provincial=False,
        requiere_puesto=False,
        requiere_tablas=False,
        oficio=slots.active_oficio_coloquial,
        categoria_aleh=slots.active_categoria_aleh,
        area_aleh=slots.active_area_funcional_aleh,
        condiciones_activas=dict(slots.active_condiciones or {}),
    )
    return {"plan": plan, "telemetry": telemetry}


def _parse_prov_items(raw_items: list[str]) -> tuple[list[str], bool]:
    out_provs: list[str] = []
    seen_p: set[str] = set()
    explicit_all = False
    for item in raw_items:
        item_norm = normalize_text(str(item or "")).strip(" _")
        if item_norm == ALL_TERRITORIES_SENTINEL:
            explicit_all = True
            continue
        for tok in re.split(r"[,/|·;()]|\s+y\s+", str(item or "")):
            canon = canonicalize_territory(tok.strip(" _"))
            if canon == ALL_TERRITORIES_SENTINEL:
                explicit_all = True
                continue
            if canon and canon not in seen_p:
                seen_p.add(canon)
                out_provs.append(canon)
    return out_provs, explicit_all


def resolve_turn_territories(
    analysis: QueryAnalysisSchema,
    query: str,
    slots: SessionContextSlots,
    indexed_territories: set[str],
) -> tuple[Optional[str], Optional[str], list[str], TerritoryScope, Optional[str], IntentCategory]:
    """Resuelve territorios del turno actual con precedencia estricta sobre slots previos."""
    canonical_all = canonical_indexed_territories(indexed_territories)
    aviso_geo = (analysis.aviso_ambiguedad_geografica or "").strip() or None
    if aviso_geo and re.search(
        r"(?i)no\s+has\s+especificado|no\s+se\s+ha\s+indicado|falta\s+especificar",
        aviso_geo,
    ):
        aviso_geo = None

    parsed_turn_provs, explicit_all_flag = _parse_prov_items(
        list(analysis.provincias_detectadas_en_turno_actual or [])
    )
    current_turn_provs = collapse_multiprovincial_territories(parsed_turn_provs, indexed_territories)
    is_global_request = bool(
        (explicit_all_flag and not current_turn_provs)
        or (not current_turn_provs and GLOBAL_COMPARISON_RE.search(query))
    )

    is_all_indexed = False
    if current_turn_provs:
        if canonical_all and set(canonical_all).issubset(set(current_turn_provs)):
            candidate_provs = list(canonical_all)
            is_all_indexed = True
        else:
            candidate_provs = current_turn_provs
    elif is_global_request and analysis.intent != "OUT_OF_SCOPE" and not aviso_geo:
        candidate_provs = list(canonical_all)
        is_all_indexed = bool(canonical_all)
    elif aviso_geo or not analysis.requiere_convenio_provincial:
        candidate_provs = []
    else:
        raw_slot_terr = (slots.active_territorio or "").strip()
        if raw_slot_terr.lower() == ALL_TERRITORIES_SENTINEL:
            if slots.pending_clarification_query or is_global_request:
                candidate_provs = list(canonical_all)
                is_all_indexed = bool(canonical_all)
            else:
                candidate_provs = []
        else:
            slot_parsed, _ = _parse_prov_items([raw_slot_terr] if raw_slot_terr else [])
            candidate_provs = collapse_multiprovincial_territories(slot_parsed, indexed_territories)
            if canonical_all and candidate_provs and set(canonical_all).issubset(set(candidate_provs)):
                candidate_provs = list(canonical_all)
                is_all_indexed = True

    raw_prov: Optional[str] = (
        None
        if not candidate_provs
        else (
            ALL_TERRITORIES_SENTINEL
            if is_all_indexed
            else (candidate_provs[0] if len(candidate_provs) == 1 else ",_".join(candidate_provs))
        )
    )
    intent: IntentCategory = analysis.intent
    terr_label: Optional[str] = None
    territorios: list[str] = []
    if intent != "OUT_OF_SCOPE" and candidate_provs:
        if all(c in indexed_territories for c in candidate_provs):
            intent = "HOSPITALITY_CORE"
            terr_label = raw_prov
            territorios = candidate_provs
        else:
            intent = "UNSUPPORTED_PROVINCE"
            terr_label = raw_prov

    scope: TerritoryScope = (
        "all_territories"
        if is_all_indexed
        else ("territorial" if territorios else "state_only")
    )
    return raw_prov, terr_label, territorios, scope, aviso_geo, intent


def resolve_turn_role(
    analysis: QueryAnalysisSchema,
    slots: SessionContextSlots,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Resuelve puesto y encuadramiento ALEH del turno sin requerir flag explícito del LLM."""
    a_oficio = (analysis.oficio_coloquial_detectado or "").strip() or None
    a_cat = (analysis.categoria_profesional_aleh or "").strip() or None
    a_area = (analysis.area_funcional_aleh or "").strip() or None

    if not slots.active_categoria_aleh and not slots.active_oficio_coloquial:
        return a_oficio, a_cat, a_area

    role_changed = bool(
        (a_oficio and slots.active_oficio_coloquial and normalize_text(a_oficio) != normalize_text(slots.active_oficio_coloquial))
        or (a_cat and slots.active_categoria_aleh and normalize_text(a_cat) != normalize_text(slots.active_categoria_aleh))
        or (a_oficio and not slots.active_oficio_coloquial)
    )
    if role_changed:
        return a_oficio, a_cat, a_area

    return (
        slots.active_oficio_coloquial or a_oficio,
        slots.active_categoria_aleh or a_cat,
        slots.active_area_funcional_aleh or a_area,
    )


def sanitize_direct_reply_and_route(
    analysis: QueryAnalysisSchema,
    intent: IntentCategory,
    requiere_bbdd: bool,
    missing_prov: bool,
    missing_role: bool,
) -> tuple[Optional[str], bool, GraphNodeRoute, RouteDecision]:
    """Decide ruta determinista y anula cortocircuitos directos con contenido jurídico verificable."""
    if intent in ("OUT_OF_SCOPE", "UNSUPPORTED_PROVINCE"):
        return None, False, "respond_direct", "block_out_of_scope"

    if not requiere_bbdd or missing_prov or missing_role:
        route_decision: RouteDecision = "ask_clarification"
        graph_route: GraphNodeRoute = "respond_direct"
    else:
        route_decision = "parallel_retrieve"
        graph_route = "retrieve_context"

    direct_conv_reply = (
        (analysis.respuesta_conversacional_directa or "").strip() or None
        if (intent == "HOSPITALITY_CORE" and not requiere_bbdd)
        else None
    )
    if direct_conv_reply and (
        EXPLICIT_DATE_MENTION_RE.search(direct_conv_reply)
        or re.search(
            r"(?i)\bart(?:[íi]culo|\.)\s*\d+"
            r"|\b(?:estatuto\s+de\s+los\s+trabajadores|vi\s+aleh|\baleh\b|convenio\s+(?:colectivo\s+)?(?:provincial\s+)?de\s+[a-záéíóúñ]{3,})\b"
            r"|\b\d+(?:[.,]\d+)?\s*(?:€|euros?|%|por\s+ciento)\b"
            r"|\b(?:plazo|l[íi]mite)\s+m[áa]ximo\s+legal|inter[ée]s\s+por\s+mora\b",
            direct_conv_reply,
        )
    ):
        logger.info("Guarda CPU: anulado cortocircuito directo por contenido jurídico/cuantitativo.")
        direct_conv_reply = None
        requiere_bbdd = True
        needs_clarif = missing_prov or missing_role
        route_decision = "ask_clarification" if needs_clarif else "parallel_retrieve"
        graph_route = "respond_direct" if needs_clarif else "retrieve_context"

    return direct_conv_reply, requiere_bbdd, graph_route, route_decision


def normalize_router_aspects_and_conditions(
    analysis: QueryAnalysisSchema,
    slots: SessionContextSlots,
) -> tuple[list[str], dict[str, str]]:
    """Deduplica aspectos del router y normaliza condiciones activas."""
    aspectos: list[str] = []
    seen_asp: set[str] = set()
    for raw_asp in (analysis.aspectos_a_resolver or []):
        asp_clean = re.sub(r"\s+", " ", str(raw_asp or "")).strip()
        asp_key = normalize_text(asp_clean)
        if asp_clean and asp_key not in seen_asp:
            seen_asp.add(asp_key)
            aspectos.append(asp_clean)
            if len(aspectos) >= 5:
                break

    condiciones = dict(slots.active_condiciones or {})
    raw_cond_upd = analysis.condiciones_activas_actualizadas
    if isinstance(raw_cond_upd, list):
        condiciones = {}
        for idx_c, entry in enumerate(raw_cond_upd, start=1):
            txt = str(entry or "").strip()
            if not txt:
                continue
            if ":" in txt:
                k_part, v_part = txt.split(":", 1)
                if k_part.strip() and v_part.strip():
                    condiciones[k_part.strip()] = v_part.strip()
            else:
                condiciones[f"condicion_{idx_c}"] = txt
    return aspectos, condiciones


def execute_route_turn(
    state: LegalGraphState,
    *,
    indexed_territories: set[str],
    call_llm: Callable[..., tuple[Any, str]],
) -> LegalGraphState:
    """Nodo N1 (`route_turn`): Guardrail + Gatekeeper + Correferencia + Traductor ALEH VI."""
    t0 = time.perf_counter()
    query = (state.get("query") or "").strip()
    session = state.get("session") or SessionContext()
    slots = session.slots
    telemetry = clone_telemetry(state)

    if not slots.pending_clarification_query and GREETING_OR_FAREWELL_RE.match(query):
        return build_greeting_shortcut_state(query, slots, telemetry, t0)

    supported_inline, _ = format_supported_territories_display(indexed_territories)
    indexed_list_str = (
        f"{', '.join(sorted(indexed_territories))} "
        f"(cobertura legible: {supported_inline.replace('**', '')})"
    )
    prompt = (
        f"SLOTS ACTIVOS DE LA SESIÓN (WORKING MEMORY): {json.dumps(slots.model_dump(), ensure_ascii=False)}\n"
        f"VENTANA COMPACTA DE TURNOS RECIENTES: {json.dumps(SessionMemoryStore.compact_history_for_router(session.history), ensure_ascii=False)}\n"
        f"MENSAJE ACTUAL DEL USUARIO: {query}\n"
        f"TERRITORIOS SOPORTADOS EN ÍNDICE QDRANT: {indexed_list_str}"
    )

    step_usage: list[dict[str, Any]] = []
    analysis, model_used = call_llm(
        prompt=prompt,
        schema=QueryAnalysisSchema,
        preferred_model=GEMINI_LITE_MODEL,
        system_instruction=build_router_system_instruction(indexed_list_str),
        temperature=0.0,
        usage_out=step_usage,
        step_name="route_turn",
        timeout_ms=12000,
        thinking_level="minimal",
    )

    raw_prov, terr_label, territorios, scope, aviso_geo, intent = resolve_turn_territories(
        analysis, query, slots, indexed_territories
    )
    oficio_resuelto, cat_aleh_resuelta, area_aleh_resuelta = resolve_turn_role(analysis, slots)

    effective_query = (analysis.consulta_autocontenida_resuelta or query).strip()
    if slots.pending_clarification_query and len(query.split()) <= 10:
        if slots.pending_clarification_query.lower()[:20] not in effective_query.lower():
            parts = ([f"Provincia: {terr_label}"] if terr_label else []) + (
                [f"Puesto: {oficio_resuelto}"] if oficio_resuelto else []
            )
            suffix = f" ({', '.join(parts)})" if parts else f" ({query})"
            effective_query = f"{slots.pending_clarification_query}{suffix}"

    requiere_bbdd = bool(
        analysis.requiere_consulta_normativa_bbdd
        or slots.pending_clarification_query
        or (analysis.intent == "UNSUPPORTED_PROVINCE" and intent == "HOSPITALITY_CORE")
    )
    missing_prov = bool(analysis.requiere_convenio_provincial and not terr_label)
    missing_role = bool(analysis.requiere_puesto_o_categoria and not cat_aleh_resuelta)

    direct_reply, requiere_bbdd, graph_route, route_decision = sanitize_direct_reply_and_route(
        analysis, intent, requiere_bbdd, missing_prov, missing_role
    )
    aspectos, condiciones = normalize_router_aspects_and_conditions(analysis, slots)

    telemetry.node_timings_ms["route_turn"] = round((time.perf_counter() - t0) * 1000, 1)
    telemetry.models_used["route_turn"] = model_used
    telemetry.usage_events.extend(step_usage)

    plan = RoutePlan(
        intent=intent,
        route=graph_route,
        route_decision=route_decision,
        scope=scope,
        territorios=territorios,
        territorio_label=terr_label,
        raw_provincia_detectada=raw_prov,
        effective_query=effective_query,
        aspectos=aspectos,
        requiere_bbdd=requiere_bbdd,
        requiere_convenio_provincial=analysis.requiere_convenio_provincial,
        requiere_puesto=analysis.requiere_puesto_o_categoria,
        requiere_tablas=analysis.requiere_tablas_salariales,
        oficio=oficio_resuelto,
        categoria_aleh=cat_aleh_resuelta,
        area_aleh=area_aleh_resuelta,
        aviso_geo=aviso_geo,
        direct_reply=direct_reply,
        condiciones_activas=condiciones,
    )
    return {"plan": plan, "telemetry": telemetry}


def render_clarification_message(
    plan: RoutePlan,
    indexed_territories: set[str],
) -> tuple[str, str]:
    """Construye la respuesta conversacional o solicitud HITL determinista sin listas fijas de oficios."""
    terr = plan.territorio_label
    aleh_note = (
        f"\n\n> **Adelanto de encuadramiento estatal (VI ALEH)**: "
        f"El puesto mencionado (*{plan.oficio or 'indicado'}*) se encuadra a nivel estatal como **{plan.categoria_aleh or 'personal operativo'}** "
        f"dentro del **{plan.area_aleh or 'Área Funcional correspondiente del VI ALEH'}**."
        if (plan.categoria_aleh or plan.area_aleh)
        else ""
    )
    _, supported_bullets = format_supported_territories_display(indexed_territories)
    territories_block = (
        " · ".join(b.removeprefix("- ").strip() for b in supported_bullets)
        if len(supported_bullets) > 8
        else "\n".join(supported_bullets)
    )

    if not plan.requiere_bbdd:
        if plan.direct_reply:
            return plan.direct_reply, "Respuesta conversacional directa ante aclaración u objeción del usuario (0 llamadas a BBDD)."
        profile_parts: list[str] = []
        if terr:
            scope_lbl = format_territory_scope_label(terr, plan.territorios, indexed_territories)
            profile_parts.append(f"territorio **{scope_lbl}**")
        if plan.oficio or plan.categoria_aleh:
            profile_parts.append(f"puesto **{plan.oficio or plan.categoria_aleh}**")
        profile_note = f"\n\nHe tomado nota de tu contexto activo ({', '.join(profile_parts)})." if profile_parts else ""
        msg = (
            "### ¡Hola! Soy AiHoreca — Asistente Jurídico-Laboral de Hostelería\n\n"
            "Estoy especializado en resolver dudas laborales del **Sector de Hostelería y Turismo en España** "
            "cruzando el **Estatuto de los Trabajadores**, el **VI Acuerdo Laboral Estatal de Hostelería (ALEH VI)** "
            f"y los **Convenios Colectivos Provinciales y Autonómicos**.{profile_note}{aleh_note}\n\n"
            "**¿Qué consulta laboral necesitas resolver?** *(Para cálculos de salario, jornada, vacaciones o permisos, "
            f"indícame tu **provincia/localidad** y tu **puesto de trabajo**):*\n{territories_block}"
        )
        return msg, "Cortocircuito conversacional activado (0 llamadas a BBDD)."

    missing_prov = bool(plan.requiere_convenio_provincial and not terr)
    missing_role = bool(plan.requiere_puesto and not plan.categoria_aleh)
    if missing_prov and missing_role:
        geo_note = f"\n\n> **Desambiguación geográfica:** {plan.aviso_geo}" if plan.aviso_geo else ""
        msg = (
            "### Información Requerida para el Cálculo (Provincia y Puesto de Trabajo)\n\n"
            "Para darte una respuesta jurídicamente exacta y sin asumir datos que alterarían las cifras, **necesito conocer dos datos básicos**:\n\n"
            "1. **¿En qué provincia o localidad está ubicado el centro de trabajo?** (Cada provincia tiene su propio Convenio Colectivo de Hostelería).\n"
            "2. **¿Qué puesto u oficio desempeña dentro del establecimiento?** (El salario base depende del Grupo Profesional y Nivel retributivo)."
            f"{geo_note}\n\n**Territorios disponibles actualmente en el índice:**\n{territories_block}"
        )
        return msg, "Gatekeeper contextual detuvo la consulta por falta de provincia y puesto de trabajo."

    if missing_role:
        scope_lbl = format_territory_scope_label(terr, plan.territorios, indexed_territories)
        is_multi = plan.scope == "all_territories" or len(plan.territorios) > 1 or ("," in (terr or ""))
        scope_extra = " (sin tope de provincias)" if is_multi else ""
        msg = (
            f"### Puesto de Trabajo Requerido ({'Comparativa — ' if is_multi else 'Convenio de Hostelería — '}{scope_lbl})\n\n"
            f"He registrado el ámbito territorial aplicable: **{scope_lbl}**{scope_extra}.\n\n"
            "Para calcular las cuantías exactas según la categoría retributiva sin inventar datos, "
            "**necesito saber qué puesto u oficio desempeña en el establecimiento**.\n\n"
            "**¿Qué puesto o categoría profesional quieres consultar?** *(También puedes responderme pidiendo **solo las reglas o porcentajes generales** sin concretar puesto).*"
        )
        return msg, f"Gatekeeper contextual detuvo la consulta en {scope_lbl} por falta de puesto/categoría profesional."

    if plan.aviso_geo:
        msg = f"### Desambiguación Territorial Requerida\n\n{plan.aviso_geo}{aleh_note}\n\n**¿De cuál de los territorios disponibles se trata?**\n{territories_block}"
        return msg, "Gatekeeper contextual solicitó desambiguar topónimo homónimo."

    msg = (
        "### Información Territorial Requerida\n\n"
        "Para darte el dato exacto según el convenio aplicable sin inventar condiciones, **necesito saber en qué provincia trabajas**"
        f"{aleh_note}\n\n**Territorios disponibles:**\n{territories_block}"
    )
    return msg, "Gatekeeper contextual detuvo la consulta por falta de provincia."


def execute_respond_direct(
    state: LegalGraphState,
    *,
    indexed_territories: set[str],
) -> LegalGraphState:
    """Nodo N2 (`respond_direct`): bloqueos y aclaraciones HITL deterministas (0 BBDD, 0 LLM)."""
    t0 = time.perf_counter()
    plan = state.get("plan") or RoutePlan()
    telemetry = clone_telemetry(state)

    if plan.route_decision == "block_out_of_scope":
        supported_inline, _ = format_supported_territories_display(indexed_territories)
        if plan.intent == "UNSUPPORTED_PROVINCE" and plan.raw_provincia_detectada:
            prov_pretty = pretty_territory_label(plan.raw_provincia_detectada)
            msg = (
                f"### Aviso de Cobertura Territorial\n\n"
                f"Tu consulta pertenece al ámbito laboral de **Hostelería**, pero hace referencia a **{prov_pretty}**.\n\n"
                f"- **Estado del índice**: están indexados {supported_inline}, además del **Estatuto de los Trabajadores** y **VI ALEH**.\n"
                f"- **Por rigor jurídico (Cero Alucinación)**: no puedo aplicar tablas de otra provincia ni ocultar mejoras de {prov_pretty}.\n\n"
                f"Si deseas consultar únicamente la normativa estatal (**VI ALEH** o **Estatuto de los Trabajadores**), indícalo expresamente."
            )
        else:
            msg = (
                "### Consulta Fuera del Dominio de Especialización\n\n"
                "Soy **AiHoreca**, asistente jurídico-laboral especializado exclusivamente en el **Sector de Hostelería y Turismo en España**.\n\n"
                f"- **Ámbito cubierto**: **Estatuto de los Trabajadores**, **VI ALEH** y Convenios Colectivos de Hostelería ({supported_inline}).\n"
                "- **No soportado**: consultas no laborales, otras ramas del Derecho o convenios de otros sectores."
            )
        warn_msg = "Bloqueo determinista activado en cortocircuito de entrada."
    else:
        msg, warn_msg = render_clarification_message(plan, indexed_territories)

    telemetry.node_timings_ms["respond_direct"] = round((time.perf_counter() - t0) * 1000, 2)
    telemetry.models_used["respond_direct"] = "deterministic-cpu-shortcut"
    return {
        "final_response": msg,
        "docs": [],
        "audit": AuditReport(
            passed=True,
            has_explicit_citations=False,
            warnings=[warn_msg],
        ),
        "telemetry": telemetry,
    }
