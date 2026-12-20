"""Nodos del grafo LangGraph (`C0`: `N1 · route_turn`, `N2 · respond_direct`, `N3 · retrieve_context`, `N4 · synthesize_response`, `N5 · audit_output`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import json
import logging
import re
import time
from typing import Any, Callable, Optional

from src.config import (
    GEMINI_AUDIT_RETRY_MODEL,
    GEMINI_FALLBACK_MODELS,
    GEMINI_LITE_MODEL,
    GEMINI_REASONING_MODEL,
    MASSIVE_COMPARISON_BATCH_SIZE,
    MASSIVE_COMPARISON_BATCH_THRESHOLD,
    RETRIEVAL_FINAL_TOP_K,
    RETRIEVAL_TOP_K_PER_LAYER,
    get_genai_client,
)
from src.domain.dates import EXPLICIT_DATE_MENTION_RE
from src.domain.territories import (
    ALL_TERRITORIES_SENTINEL,
    AUTONOMOUS_COMMUNITY_EXPANSION,
    canonical_indexed_territories as _canonical_indexed_territories,
    canonicalize_territory as _canonicalize_llm_province,
    collapse_multiprovincial_territories as _collapse_multiprovincial_territories,
    format_supported_territories_display as _format_supported_territories_display,
    format_territory_scope_label as _format_territory_scope_label,
    get_indexed_territories,
    normalize_text as _normalize_text,
    pretty_territory_label as _pretty_territory_label,
)
from src.graph.auditor import (
    audit_collapsed_comparative_tables as _audit_collapsed_comparative_tables_fn,
    audit_numerical_and_citation_fidelity as _audit_numerical_and_citation_fidelity_fn,
    audit_table_and_pay_consistency as _audit_table_and_pay_consistency_fn,
    normalize_number_token as _normalize_number_token_fn,
    safe_eval_arithmetic_expr as _safe_eval_arithmetic_expr_fn,
)
from src.graph.memory import SessionMemoryStore
from src.graph.prompts import (
    build_map_reduce_batch_system_instruction,
    build_router_system_instruction,
    build_synthesis_system_instruction,
    build_synthesis_user_prompt,
)
from src.graph.state import (
    AuditReport,
    BatchComparisonExtractionSchema,
    DerivedCalculation,
    GraphNodeRoute,
    IntentCategory,
    LegalCitation,
    LegalGraphState,
    LegalSynthesisSchema,
    MassiveComparisonSummarySchema,
    QueryAnalysisSchema,
    RouteDecision,
    RoutePlan,
    SessionContext,
    SessionContextSlots,
    TerritoryComparisonRow,
    TerritoryScope,
    TurnTelemetry,
)
from src.llm.client import (
    MODEL_COOLDOWN_UNTIL as _MODEL_COOLDOWN_UNTIL,
    NOT_FOUND_COOLDOWN_SECONDS as _NOT_FOUND_COOLDOWN_SECONDS,
    call_structured_llm as _call_structured_llm_impl,
)
from src.retrieval.schemas import RetrievedDocument
from src.retrieval import table_classifier as tc
from src.retrieval.vector_store import AiHorecaVectorStore

logger = logging.getLogger(__name__)

_GREETING_OR_FAREWELL_RE = re.compile(
    r"^[¡¿]*(?:hola(?:\s+qu[eé]\s+tal|\s+buenas(?:\s+tardes|\s+noches)?)?|buenos\s+d[ií]as|buenas\s+(?:tardes|noches)|buenas|qu[eé]\s+tal|saludos|adi[oó]s|hasta\s+luego|hasta\s+pronto|muchas\s+gracias|gracias)\b[!.? ]*$",
    re.IGNORECASE,
)

_GLOBAL_COMPARISON_RE = re.compile(
    r"\b(?:cada|todas?\s+las)\s+provincias?|da\s+igual\s+(?:en\s+qu[eé]\s+)?provincia|en\s+ninguna\s+provincia|de\s+toda\s+espa[nñ]a|comparativa\s+general|ranking\s+de\s+provincias\b",
    re.IGNORECASE,
)

_ORDINAL_REF_MAP: dict[str, str] = {
    "unica": "unica", "unico": "unica", "unic": "unica", "bakarra": "unica",
    "primera": "1", "primeira": "1", "primero": "1", "primeiro": "1", "primer": "1",
    "lehen": "1", "lehenengo": "1", "lehendabiziko": "1", "i": "1",
    "segunda": "2", "segundo": "2", "segona": "2", "segon": "2", "bigarren": "2", "ii": "2",
    "tercera": "3", "tercero": "3", "terceira": "3", "terceiro": "3", "tercer": "3",
    "hirugarren": "3", "iii": "3",
    "cuarta": "4", "cuarto": "4", "quarta": "4", "quart": "4", "laugarren": "4", "iv": "4",
    "quinta": "5", "quinto": "5", "cinquena": "5", "cinque": "5", "bosgarren": "5", "v": "5",
    "sexta": "6", "sexto": "6", "sisena": "6", "sise": "6", "seigarren": "6", "vi": "6",
    "septima": "7", "septimo": "7", "setima": "7", "setena": "7", "sete": "7", "zazpigarren": "7", "vii": "7",
    "octava": "8", "octavo": "8", "oitava": "8", "vuitena": "8", "huitena": "8",
    "vuite": "8", "huite": "8", "zortzigarren": "8", "viii": "8",
    "novena": "9", "noveno": "9", "nove": "9", "bederatzigarren": "9", "ix": "9",
    "decima": "10", "decimo": "10", "desena": "10", "dese": "10", "hamargarren": "10", "x": "10",
    "undecima": "11", "onzena": "11", "hamaikagarren": "11", "xi": "11",
    "duodecima": "12", "dotzena": "12", "hamabigarren": "12", "xii": "12",
    "decimotercera": "13", "tretzena": "13", "hamahirugarren": "13", "xiii": "13",
    "decimocuarta": "14", "catorzena": "14", "hamalaugarren": "14", "xiv": "14",
}

_DISP_SUBTYPE_CANON: dict[str, str] = {
    "adicional": "adicional",
    "addicional": "adicional",
    "gehigarri": "adicional",
    "gehigarria": "adicional",
    "gehigarrizko": "adicional",
    "transitoria": "transitoria",
    "iragankor": "transitoria",
    "iragankorra": "transitoria",
    "aldi baterako": "transitoria",
    "final": "final",
    "azken": "final",
    "derogatoria": "derogatoria",
}


def _canon_ordinal_token(raw_tok: str) -> str:
    clean = re.sub(r"[ºª.]", "", (raw_tok or "").strip().lower())
    if clean in _ORDINAL_REF_MAP:
        return _ORDINAL_REF_MAP[clean]
    m_num = re.fullmatch(r"(\d+)[a-z]?", clean)
    return m_num.group(1) if m_num else clean


def _validate_synthesis_response(parsed_obj: Any, model_name: str) -> None:
    """Valida que la síntesis jurídica no esté vacía ni truncada prematuramente."""
    md_body = (getattr(parsed_obj, "respuesta_final_markdown", "") or "").strip()
    if len(md_body) < 300 or md_body.endswith("(") or md_body.endswith(":"):
        raise ValueError(
            f"Generación truncada prematuramente en {model_name} (len={len(md_body)})."
        )


def _call_structured_llm(
    prompt: str,
    schema: Any,
    preferred_model: str,
    system_instruction: str,
    temperature: float = 0.0,
    usage_out: Optional[list[dict[str, Any]]] = None,
    step_name: str = "llm_call",
    timeout_ms: Optional[int] = None,
    thinking_level: Optional[str] = None,
    fallback_models: Optional[Any] = None,
    validator: Optional[Any] = None,
) -> tuple[Any, str]:
    """Delegado compat-test hacia `src.llm.client.call_structured_llm`."""
    return _call_structured_llm_impl(
        prompt=prompt,
        schema=schema,
        preferred_model=preferred_model,
        system_instruction=system_instruction,
        temperature=temperature,
        usage_out=usage_out,
        step_name=step_name,
        timeout_ms=timeout_ms,
        thinking_level=thinking_level,
        fallback_models=fallback_models,
        client_factory=get_genai_client,
        default_fallback_models=GEMINI_FALLBACK_MODELS,
        validator=validator,
    )


def _clone_telemetry(state: LegalGraphState) -> TurnTelemetry:
    tel = state.get("telemetry")
    if isinstance(tel, TurnTelemetry):
        return tel.model_copy(deep=True)
    if isinstance(tel, dict):
        return TurnTelemetry.model_validate(tel)
    return TurnTelemetry()


class AiHorecaGraphNodes:
    """Contenedor de los 5 nodos del grafo compactado (`N1..N5`) con instancia única de VectorStore."""

    def __init__(self, vector_store: Optional[AiHorecaVectorStore] = None) -> None:
        self.vector_store = vector_store or AiHorecaVectorStore()
        self.indexed_territories = get_indexed_territories()

    @staticmethod
    def _build_greeting_shortcut_state(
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

    @staticmethod
    def _resolve_turn_territories(
        analysis: QueryAnalysisSchema,
        query: str,
        slots: SessionContextSlots,
        indexed_territories: set[str],
    ) -> tuple[Optional[str], Optional[str], list[str], TerritoryScope, Optional[str], IntentCategory]:
        """Resuelve territorios del turno actual con precedencia estricta sobre slots previos."""
        canonical_all = _canonical_indexed_territories(indexed_territories)

        def _parse_prov_items(raw_items: list[str]) -> tuple[list[str], bool]:
            out_provs: list[str] = []
            seen_p: set[str] = set()
            explicit_all = False
            for item in raw_items:
                item_norm = _normalize_text(str(item or "")).strip(" _")
                if item_norm == ALL_TERRITORIES_SENTINEL:
                    explicit_all = True
                    continue
                for tok in re.split(r"[,/|·;()]|\s+y\s+", str(item or "")):
                    canon = _canonicalize_llm_province(tok.strip(" _"))
                    if canon == ALL_TERRITORIES_SENTINEL:
                        explicit_all = True
                        continue
                    if canon and canon not in seen_p:
                        seen_p.add(canon)
                        out_provs.append(canon)
            return out_provs, explicit_all

        aviso_geo = (analysis.aviso_ambiguedad_geografica or "").strip() or None
        if aviso_geo and re.search(
            r"(?i)no\s+has\s+especificado|no\s+se\s+ha\s+indicado|falta\s+especificar",
            aviso_geo,
        ):
            aviso_geo = None

        parsed_turn_provs, explicit_all_flag = _parse_prov_items(
            list(analysis.provincias_detectadas_en_turno_actual or [])
        )
        current_turn_provs = _collapse_multiprovincial_territories(parsed_turn_provs, indexed_territories)
        is_global_request = bool(
            (explicit_all_flag and not current_turn_provs)
            or (not current_turn_provs and _GLOBAL_COMPARISON_RE.search(query))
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
                candidate_provs = _collapse_multiprovincial_territories(slot_parsed, indexed_territories)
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

    @staticmethod
    def _resolve_turn_role(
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
            (a_oficio and slots.active_oficio_coloquial and _normalize_text(a_oficio) != _normalize_text(slots.active_oficio_coloquial))
            or (a_cat and slots.active_categoria_aleh and _normalize_text(a_cat) != _normalize_text(slots.active_categoria_aleh))
            or (a_oficio and not slots.active_oficio_coloquial)
        )
        if role_changed:
            return a_oficio, a_cat, a_area

        return (
            slots.active_oficio_coloquial or a_oficio,
            slots.active_categoria_aleh or a_cat,
            slots.active_area_funcional_aleh or a_area,
        )

    @staticmethod
    def _sanitize_direct_reply_and_route(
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

    @staticmethod
    def _normalize_router_aspects_and_conditions(
        analysis: QueryAnalysisSchema,
        slots: SessionContextSlots,
    ) -> tuple[list[str], dict[str, str]]:
        """Deduplica aspectos del router y normaliza condiciones activas."""
        aspectos: list[str] = []
        seen_asp: set[str] = set()
        for raw_asp in (analysis.aspectos_a_resolver or []):
            asp_clean = re.sub(r"\s+", " ", str(raw_asp or "")).strip()
            asp_key = _normalize_text(asp_clean)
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

    def route_turn_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo N1 (`route_turn`): Guardrail + Gatekeeper + Correferencia + Traductor ALEH VI."""
        t0 = time.perf_counter()
        query = (state.get("query") or "").strip()
        session = state.get("session") or SessionContext()
        slots = session.slots
        telemetry = _clone_telemetry(state)

        if not slots.pending_clarification_query and _GREETING_OR_FAREWELL_RE.match(query):
            return self._build_greeting_shortcut_state(query, slots, telemetry, t0)

        supported_inline, _ = _format_supported_territories_display(self.indexed_territories)
        indexed_list_str = (
            f"{', '.join(sorted(self.indexed_territories))} "
            f"(cobertura legible: {supported_inline.replace('**', '')})"
        )
        prompt = (
            f"SLOTS ACTIVOS DE LA SESIÓN (WORKING MEMORY): {json.dumps(slots.model_dump(), ensure_ascii=False)}\n"
            f"VENTANA COMPACTA DE TURNOS RECIENTES: {json.dumps(SessionMemoryStore.compact_history_for_router(session.history), ensure_ascii=False)}\n"
            f"MENSAJE ACTUAL DEL USUARIO: {query}\n"
            f"TERRITORIOS SOPORTADOS EN ÍNDICE QDRANT: {indexed_list_str}"
        )

        step_usage: list[dict[str, Any]] = []
        analysis, model_used = _call_structured_llm(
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

        raw_prov, terr_label, territorios, scope, aviso_geo, intent = self._resolve_turn_territories(
            analysis, query, slots, self.indexed_territories
        )
        oficio_resuelto, cat_aleh_resuelta, area_aleh_resuelta = self._resolve_turn_role(analysis, slots)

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

        direct_reply, requiere_bbdd, graph_route, route_decision = self._sanitize_direct_reply_and_route(
            analysis, intent, requiere_bbdd, missing_prov, missing_role
        )
        aspectos, condiciones = self._normalize_router_aspects_and_conditions(analysis, slots)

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

    def _render_clarification_message(self, plan: RoutePlan) -> tuple[str, str]:
        """Construye la respuesta conversacional o solicitud HITL determinista sin llamadas LLM."""
        terr = plan.territorio_label
        aleh_note = (
            f"\n\n> **Adelanto de encuadramiento estatal (VI ALEH)**: "
            f"El puesto mencionado (*{plan.oficio or 'indicado'}*) se encuadra a nivel estatal como **{plan.categoria_aleh or 'personal operativo'}** "
            f"dentro del **{plan.area_aleh or 'Área Funcional correspondiente del VI ALEH'}**."
            if (plan.categoria_aleh or plan.area_aleh)
            else ""
        )
        _, supported_bullets = _format_supported_territories_display(self.indexed_territories)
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
                scope_lbl = _format_territory_scope_label(terr, plan.territorios, self.indexed_territories)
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
            scope_lbl = _format_territory_scope_label(terr, plan.territorios, self.indexed_territories)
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

    def respond_direct_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo N2 (`respond_direct`): bloqueos y aclaraciones HITL deterministas (0 BBDD, 0 LLM)."""
        t0 = time.perf_counter()
        plan = state.get("plan") or RoutePlan()
        telemetry = _clone_telemetry(state)

        if plan.route_decision == "block_out_of_scope":
            supported_inline, _ = _format_supported_territories_display(self.indexed_territories)
            if plan.intent == "UNSUPPORTED_PROVINCE" and plan.raw_provincia_detectada:
                prov_pretty = _pretty_territory_label(plan.raw_provincia_detectada)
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
            msg, warn_msg = self._render_clarification_message(plan)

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

    @staticmethod
    def _build_retrieval_queries(plan: RoutePlan) -> tuple[str, str, Optional[str]]:
        """Construye en CPU la query de búsqueda híbrida, rerank y contexto del puesto sin keyword-stuffing."""
        effective_query = (plan.effective_query or "").strip()
        role_parts = [p for p in (plan.oficio, plan.categoria_aleh, plan.area_aleh) if p]
        role_context = " | ".join(role_parts) if (plan.requiere_puesto is not False and role_parts) else None
        rerank_query = f"{effective_query} ({role_context})" if role_context else effective_query

        eff_low = _normalize_text(effective_query)
        extra_aspects = [a for a in plan.aspectos if a and _normalize_text(a) not in eff_low]
        enriched_parts = [effective_query, *extra_aspects[:3]]
        if role_context:
            enriched_parts.append(role_context)
        enriched_query = " ".join(p for p in enriched_parts if p).strip() or effective_query
        return enriched_query, rerank_query, role_context

    def _fetch_parallel_candidates(
        self,
        *,
        plan: RoutePlan,
        enriched_query: str,
        rerank_query: str,
        role_context: Optional[str],
        on_progress: Optional[Callable[[str, dict[str, Any]], None]],
    ) -> tuple[list[RetrievedDocument], list[dict[str, Any]]]:
        """Recupera candidatos estatales + N territoriales en un pool acotado con backpressure."""
        territorios = list(plan.territorios)
        max_workers = max(1, min(8, 1 + len(territorios)))
        state_docs: list[RetrievedDocument] = []
        terr_docs_map: dict[str, list[RetrievedDocument]] = {}
        all_usage: list[dict[str, Any]] = []

        def _fetch_state() -> tuple[list[RetrievedDocument], list[dict[str, Any]]]:
            local_usage: list[dict[str, Any]] = []
            docs = self.vector_store.retrieve_state_layer_candidates(
                query=enriched_query,
                top_k_per_layer=RETRIEVAL_TOP_K_PER_LAYER,
                use_cohere_rerank=True,
                role_context=role_context,
                usage_out=local_usage,
                aspectos_a_resolver=list(plan.aspectos),
            )
            return docs, local_usage

        def _fetch_terr(terr: str) -> tuple[str, list[RetrievedDocument], list[dict[str, Any]]]:
            local_usage: list[dict[str, Any]] = []
            docs = self.vector_store.retrieve_territory_candidates(
                query=enriched_query,
                provincia=terr,
                top_k_per_layer=RETRIEVAL_TOP_K_PER_LAYER,
                use_cohere_rerank=True,
                role_context=role_context,
                usage_out=local_usage,
                topic_source_query=rerank_query,
                aspectos_a_resolver=list(plan.aspectos),
                requiere_tablas_salariales=plan.requiere_tablas,
            )
            return terr, docs, local_usage

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            state_fut = pool.submit(_fetch_state)
            terr_futs = {pool.submit(_fetch_terr, t): t for t in territorios}
            done_cnt = 0
            for fut in as_completed(list(terr_futs.keys())):
                terr, t_docs, t_usage = fut.result()
                terr_docs_map[terr] = t_docs
                all_usage.extend(t_usage)
                done_cnt += 1
                if on_progress is not None and len(territorios) > MASSIVE_COMPARISON_BATCH_THRESHOLD:
                    on_progress("retrieve_progress", {"done": done_cnt, "total": len(territorios), "territorio": terr})
            state_docs, s_usage = state_fut.result()
            all_usage.extend(s_usage)

        branch_docs = list(state_docs)
        for t in territorios:
            branch_docs.extend(terr_docs_map.get(t, []))
        return branch_docs, all_usage

    def _resolve_cross_ref_hop(
        self,
        *,
        selected_docs: list[RetrievedDocument],
        branch_docs: list[RetrievedDocument],
        plan: RoutePlan,
        enriched_query: str,
        role_context: Optional[str],
    ) -> tuple[list[RetrievedDocument], int, list[dict[str, Any]]]:
        """Ejecuta a lo sumo 1 salto determinista de remisiones cruzadas internas."""
        if not plan.territorios or len(plan.territorios) > MASSIVE_COMPARISON_BATCH_THRESHOLD:
            return selected_docs, 0, []

        missing_refs = self._extract_missing_cross_refs(
            selected_docs=selected_docs,
            territorios=list(plan.territorios),
            enriched_query=enriched_query,
            role_context=role_context,
            requiere_tablas_salariales=plan.requiere_tablas,
            branch_docs=branch_docs,
        )
        if not missing_refs:
            return selected_docs, 0, []

        split_territories = self.vector_store.get_split_subsector_territories()
        seen_ids = {d.chunk_id for d in selected_docs}
        added_docs: list[RetrievedDocument] = []
        hop_usage: list[dict[str, Any]] = []

        for ref in missing_refs:
            if len(added_docs) >= 3:
                break
            terr = ref.get("territorio", "").strip().lower()
            ref_type = ref.get("ref_type", "")
            raw_or_label = ref.get("raw_label") or ref.get("ref_label", "")
            if not terr:
                continue

            found_for_ref = [
                bdoc.model_copy(update={"matched_territorio": terr})
                for bdoc in branch_docs
                if bdoc.chunk_id not in seen_ids
                and self._doc_matches_territory_key(bdoc, terr)
                and (ref_type == "low_coverage" or self._doc_covers_cross_ref(bdoc, ref))
            ][:2]

            if not found_for_ref:
                target_query = (
                    ref.get("query_hint") or enriched_query
                    if ref_type == "low_coverage"
                    else f"{raw_or_label} {terr} {enriched_query[:80]}".strip()
                )
                subsector = (
                    tc.extract_query_agreement_subsector(plan.effective_query, role_context=role_context)
                    if terr in split_territories
                    else None
                )
                hits = self.vector_store.hybrid_search(
                    query=target_query,
                    capa_normativa="convenio_provincial",
                    provincia=terr,
                    tipo_contenido="articulo" if ref_type == "articulo" else None,
                    subsector=subsector,
                    top_k=4,
                    include_vectors=False,
                    usage_out=hop_usage,
                    step_name=f"embed_expand_{terr}",
                )
                for h in hits:
                    if h.chunk_id not in seen_ids and (ref_type == "low_coverage" or self._doc_covers_cross_ref(h, ref)):
                        found_for_ref.append(h.model_copy(update={"matched_territorio": terr}))
                        if len(found_for_ref) >= 2:
                            break

            for doc_add in found_for_ref:
                if doc_add.chunk_id not in seen_ids and len(added_docs) < 3:
                    added_docs.append(doc_add)
                    seen_ids.add(doc_add.chunk_id)

        return selected_docs + added_docs, 1, hop_usage

    def retrieve_context_node(self, state: LegalGraphState, config: Optional[Any] = None) -> LegalGraphState:
        """Nodo N3 (`retrieve_context`): recuperación paralela 3-capas + rerank Cohere + salto <=1."""
        t0 = time.perf_counter()
        plan = state.get("plan") or RoutePlan()
        telemetry = _clone_telemetry(state)
        enriched_query, rerank_query, role_context = self._build_retrieval_queries(plan)

        configurable = (config or {}).get("configurable", {}) if isinstance(config, dict) else {}
        on_progress = configurable.get("on_progress")

        branch_docs, fetch_usage = self._fetch_parallel_candidates(
            plan=plan,
            enriched_query=enriched_query,
            rerank_query=rerank_query,
            role_context=role_context,
            on_progress=on_progress,
        )

        rerank_usage: list[dict[str, Any]] = []
        selected_docs = (
            self.vector_store.rerank_and_select_by_territory(
                candidates=branch_docs,
                query=enriched_query,
                territorios=list(plan.territorios),
                final_top_k=RETRIEVAL_FINAL_TOP_K,
                use_cohere_rerank=True,
                rerank_query=rerank_query,
                role_context=role_context,
                usage_out=rerank_usage,
                aspectos_a_resolver=list(plan.aspectos),
                requiere_tablas_salariales=plan.requiere_tablas,
            )
            if branch_docs
            else []
        )

        final_docs, hop_used, hop_usage = self._resolve_cross_ref_hop(
            selected_docs=selected_docs,
            branch_docs=branch_docs,
            plan=plan,
            enriched_query=enriched_query,
            role_context=role_context,
        )

        telemetry.node_timings_ms["retrieve_context"] = round((time.perf_counter() - t0) * 1000, 1)
        telemetry.models_used["retrieve_context"] = "gemini-embedding-001 + Qdrant/bm25 + rerank-multilingual-v3.0"
        telemetry.retrieval_hop = hop_used
        telemetry.usage_events.extend(fetch_usage + rerank_usage + hop_usage)
        return {"docs": final_docs, "telemetry": telemetry}

    @staticmethod
    def _doc_matches_territory_key(doc: RetrievedDocument, terr_key: str) -> bool:
        """Comprueba si un fragmento provincial pertenece al territorio solicitado."""
        if doc.capa_normativa != "convenio_provincial":
            return False
        t_norm = terr_key.lower().strip()
        if doc.matched_territorio and doc.matched_territorio.lower().strip() == t_norm:
            return True
        doc_t = (doc.territorio or "").lower().strip()
        if doc_t == t_norm:
            return True
        return any(doc_t == comm and t_norm in provs for comm, provs in AUTONOMOUS_COMMUNITY_EXPANSION.items())

    @staticmethod
    def _canonicalize_legal_ref(ref_type: str, raw_match: str) -> str:
        """Normaliza referencias cruzadas internas ES/CA/GL/EU."""
        flat = re.sub(r"\s+", " ", _normalize_text(raw_match)).strip(" .,:;()")
        if ref_type == "articulo":
            m = re.search(
                r"\bart(?:ic(?:ulo|le)|igo|ikulu\w*)?\.?\s*(\d+)(?:\.\d+)*\s*[ºª]?(?:\s+(bis|ter|quater))?\b"
                r"|\b(\d+)\.?\s*artikulu\w*\b",
                flat,
            )
            if m:
                suffix = f" {m.group(2)}" if m.group(2) else ""
                return f"art {m.group(1) or m.group(3)}{suffix}"
        elif ref_type == "anexo":
            m = re.search(
                r"\b(?:anexo|annex|eranskin\w*)\s+([ivxlcdm]+|\d+|unic[oa]?)\b|\b([ivxlcdm]+|\d+)\.?\s*eranskin\w*\b",
                flat,
            )
            if m:
                anx_tok = (m.group(1) or m.group(2) or "").strip()
                return f"anexo {'unico' if anx_tok in ('unica', 'unico', 'unic') else anx_tok}"
        elif ref_type == "disposicion":
            m = re.search(
                r"disposicio(?:n)?\s+(adicional|addicional|transitoria|final|derogatoria)\s+([a-z0-9ºª.]+)"
                r"|([a-z0-9.]+)\s+(gehigarrizko|aldi\s+baterako|azken)\s+xedapen\w*"
                r"|(gehigarrizko|aldi\s+baterako|azken)\s+xedapen\w*(?:\s+([a-z0-9.]+))?",
                flat,
            )
            if m:
                if m.group(1):
                    return f"disposicion {_DISP_SUBTYPE_CANON.get(m.group(1), m.group(1))} {_canon_ordinal_token(m.group(2))}".strip()
                raw_sub = (m.group(4) or m.group(5) or "").strip()
                raw_ord = (m.group(3) or m.group(6) or "1").strip()
                return f"disposicion {_DISP_SUBTYPE_CANON.get(raw_sub, raw_sub)} {_canon_ordinal_token(raw_ord)}".strip()
        return flat

    @classmethod
    def _doc_covers_cross_ref(cls, doc: RetrievedDocument, ref: dict[str, str]) -> bool:
        """Comprueba determinísticamente si la cabecera o título de un fragmento cubre la referencia buscada."""
        body_clean = doc.text.split("\n\n", 1)[-1].lstrip()
        first_line = body_clean.splitlines()[0][:140] if body_clean else ""
        heading_line = (
            first_line
            if re.match(
                r"^(?:#+\s*|\*\*|_+)?(?:art|anex|annex|disposici[óo]|tabla|taula|t[áa]boa|\d+\.?\s*artikulua\b|(?:[ivxlcdm]+|\d+)\.?\s*eranskina\b|.*xedapena\b)",
                first_line,
                flags=re.IGNORECASE,
            )
            else ""
        )
        surface = _normalize_text(f"{doc.titulo_o_capitulo} | {doc.articulo} | {heading_line}")
        ref_type, ref_label = ref.get("ref_type", ""), ref.get("ref_label", "")
        if not ref_label:
            return False

        if ref_type == "articulo":
            surface_art = re.sub(
                r"\bart(?:ic(?:ulo|le)|igo|ikulu\w*)?\.?\s*(\d+)(?:\.\d+)*\s*[ºª]?(?:\s+(bis|ter|quater))?\b|\b(\d+)\.?\s*artikulu\w*\b",
                lambda m: f"art {m.group(1) or m.group(3)}" + (f" {m.group(2)}" if m.group(2) else ""),
                surface,
            )
            return bool(re.search(rf"(?<!\w){re.escape(ref_label)}(?!\w)", surface_art))

        if ref_type == "anexo":
            surface_anx = re.sub(
                r"\b(?:anexo|annex|eranskin\w*)\s+([ivxlcdm]+|\d+|unic[oa]?)\b|\b([ivxlcdm]+|\d+)\.?\s*eranskin\w*\b",
                lambda m: f"anexo {'unico' if (m.group(1) or '') in ('unica', 'unico', 'unic') else (m.group(1) or m.group(2))}",
                surface,
            )
            roman_arabic = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "vii": "7", "viii": "8", "ix": "9", "x": "10"}
            variants = {ref_label}
            tok = ref_label.removeprefix("anexo ").strip()
            if tok in roman_arabic:
                variants.add(f"anexo {roman_arabic[tok]}")
            for r_k, a_v in roman_arabic.items():
                if tok == a_v:
                    variants.add(f"anexo {r_k}")
            return any(bool(re.search(rf"(?<!\w){re.escape(v)}(?!\w)", surface_anx)) for v in variants)

        if ref_type == "disposicion":
            surface_disp = re.sub(
                r"disposicio(?:n)?\s+(?:adicional|addicional|transitoria|final|derogatoria)\s+[a-z0-9ºª.]+|(?:[a-z0-9.]+\s+)?(?:gehigarrizko|aldi\s+baterako|azken)\s+xedapen\w*(?:\s+[a-z0-9.]+)?",
                lambda m: cls._canonicalize_legal_ref("disposicion", m.group(0)),
                surface,
            )
            return bool(re.search(rf"(?<!\w){re.escape(ref_label)}(?!\w)", surface_disp))

        return bool(re.search(rf"(?<!\w){re.escape(ref_label)}(?!\w)", surface))

    @classmethod
    def _extract_missing_cross_refs(
        cls,
        selected_docs: list[RetrievedDocument],
        territorios: list[str],
        enriched_query: str,
        role_context: Optional[str],
        requiere_tablas_salariales: Optional[bool] = None,
        branch_docs: Optional[list[RetrievedDocument]] = None,
    ) -> list[dict[str, str]]:
        """Detecta remisiones normativas internas ausentes (ES/CA/GL/EU) o cobertura territorial baja."""
        disp_re = re.compile(
            r"(?i)disposici[oó]n?\s+(?:adicional|addicional|transitoria|transit[oò]ria|final|derogat[oò]ria)\s+"
            r"(?:[uú]nic[oa]?|primeir[ao]|primer[ao]?|segund[ao]|segon[ao]?|terceir[ao]|tercer[ao]?|cuart[ao]|quart[ao]?|"
            r"quint[ao]|cinqu[eè]n?[ao]?|sext[ao]|sis[eè]n?[ao]?|s[eé]ptim[ao]|setim[ao]|seten[ao]|"
            r"octav[ao]|oitav[ao]|vuit[eè]n?[ao]?|huit[eè]n?[ao]?|noven[ao]?|d[eé]cim[ao]|des[eè]n?[ao]?|"
            r"und[eé]cim[ao]|onzen[ao]|duod[eé]cim[ao]|dotzen[ao]|decimotercer[ao]|tretzen[ao]|decimocuart[ao]|catorzen[ao]|"
            r"[IVXLCDM]+|\d+[ªºa]?)\b|(?:\b(?:lehen(?:engo)?|bigarren|hirugarren|laugarren|\d+\.?)\s+)?(?:gehigarrizko|aldi\s+baterako|azken)\s+xedapen\w*"
        )
        anexo_re = re.compile(r"(?i)\b(?:anexo|annex)\s+(?:[IVXLCDM]+|\d+|[uú]nic[oa]?)\b|\b(?:[IVXLCDM]+|\d+)\.?\s*eranskin\w*\b")
        remission_art_re = re.compile(
            r"(?i)(?:previst[oa]?s?|establecid[oa]s?|establert[ae]?s?|regulad[oa]s?|regulat[ae]?s?|dispuest[oa]s?|disposat[ae]?s?|"
            r"indicad[oa]s?|indicat[ae]?s?|recogid[oa]s?|recollid[oa]s?|recollit[ae]?s?|remite(?:n)?|remet(?:en)?|rem[íi]tese|"
            r"conforme|seg[úu]n(?:\s+lo\s+(?:previsto|dispuesto))?|segons|d['’]acord)"
            r"\s+(?:en\s+(?:el|los|els|la|l['’]|o|os)|a\s+l['’]|al|als|ao|aos|no|nos|do|dos|amb\s+(?:el|l['’])|a\s+lo\s+(?:dispuesto|previsto)\s+en\s+(?:el|o))\s*"
            r"(art(?:[íi]c(?:ulo|le)|igo)?\.?\s*\d+(?:\.\d+)*\s*[ºª]?(?:\s+(?:bis|ter|quater))?\b)"
            r"|\b(\d+\.?\s*artikulu(?:an|aren|ko)\s+(?:ezarritako|aurreikusitako|jasotako)\w*)"
        )
        ext_suffix_re = re.compile(
            r"(?i)^\s*(?:y\s+\d+\s*)?(?:de(?:l| la)?\s+)?(?:estatuto(?:\s+de\s+los\s+trabajadores)?|e\.?t\.?\b|aleh\b|vi\s+aleh|"
            r"acuerdo\s+laboral\s+estatal|real\s+decreto|ley\b|c[óo]digo\b|constituc|seguridad\s+social|texto\s+refundido|r\.?d\.?\b|directiva|reglamento\s+ue)"
        )
        ext_prefix_re = re.compile(r"(?i)\b(?:estatuto\s+de\s+los\s+trabajadores|vi\s+aleh|real\s+decreto)\b")

        missing_refs: list[dict[str, str]] = []
        seen_keys: set[tuple[str, str, str]] = set()
        max_state_score = max(
            ((d.rerank_score or 0.0) for d in selected_docs if d.capa_normativa in ("estatuto_trabajadores", "aleh_estatal")),
            default=0.0,
        )

        for terr in territorios:
            terr_docs = [d for d in selected_docs if cls._doc_matches_territory_key(d, terr)]
            max_terr_score = max(((d.rerank_score or 0.0) for d in terr_docs), default=0.0)
            branch_terr_count = sum(1 for bd in branch_docs if cls._doc_matches_territory_key(bd, terr)) if branch_docs else 0
            if (not terr_docs or max_terr_score < 0.20) and not (bool(terr_docs) and branch_terr_count >= 6 and (max_state_score >= 0.45 or len(terr_docs) >= 3)):
                key = (terr, "low_coverage", enriched_query[:80])
                if key not in seen_keys:
                    seen_keys.add(key)
                    missing_refs.append({"territorio": terr, "ref_type": "low_coverage", "ref_label": enriched_query[:120], "query_hint": f"{enriched_query} {role_context or ''}".strip()})
                if len(missing_refs) >= 3:
                    break
                continue

            textual_top = [
                d for d in terr_docs
                if d.tipo_contenido in ("articulo", "anexo_o_disposicion")
                and not any(tok in _normalize_text(d.articulo) for tok in ("preambulo", "encabezado", "indice"))
            ][:2]

            per_terr_added = 0
            for doc in textual_top:
                body_flat = re.sub(r"\s+", " ", doc.text.split("\n\n", 1)[-1])
                candidates_found = (
                    [("disposicion", m.group(0), m.start(), m.end()) for m in disp_re.finditer(body_flat)]
                    + [("anexo", m.group(0), m.start(), m.end()) for m in anexo_re.finditer(body_flat)]
                    + [("articulo", m.group(1 if m.group(1) else 2), m.start(1 if m.group(1) else 2), m.end(1 if m.group(1) else 2)) for m in remission_art_re.finditer(body_flat)]
                )
                for ref_type, raw_match, start_pos, end_pos in candidates_found:
                    if per_terr_added >= 2 or len(missing_refs) >= 3:
                        break
                    suffix = body_flat[end_pos : end_pos + 70]
                    prefix = body_flat[max(0, start_pos - 35) : start_pos]
                    if ext_suffix_re.search(suffix) or ext_prefix_re.search(prefix):
                        continue
                    if ref_type == "anexo" and requiere_tablas_salariales is False and re.search(r"(?i)tablas?\s+salarial(?:es)?|incremento\s+salarial", f"{prefix} {suffix}"):
                        continue
                    norm_label = cls._canonicalize_legal_ref(ref_type, raw_match)
                    if not norm_label or any(cls._doc_covers_cross_ref(td, {"ref_type": ref_type, "ref_label": norm_label}) for td in terr_docs):
                        continue
                    dedup_key = (terr, ref_type, norm_label)
                    if dedup_key not in seen_keys:
                        seen_keys.add(dedup_key)
                        missing_refs.append({"territorio": terr, "ref_type": ref_type, "ref_label": norm_label, "raw_label": raw_match})
                        per_terr_added += 1

        return missing_refs[:3]

    def synthesize_response_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo N4 (`synthesize_response`): síntesis jurídica estructurada con soporte de autocorrección."""
        t0 = time.perf_counter()
        plan = state.get("plan") or RoutePlan()
        docs: list[RetrievedDocument] = list(state.get("docs") or [])
        session = state.get("session") or SessionContext()
        telemetry = _clone_telemetry(state)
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
            (GEMINI_AUDIT_RETRY_MODEL, *(x for x in GEMINI_FALLBACK_MODELS if x not in (GEMINI_LITE_MODEL, GEMINI_REASONING_MODEL)), GEMINI_LITE_MODEL)
            if preferred_synth_model == GEMINI_AUDIT_RETRY_MODEL
            else (GEMINI_LITE_MODEL, *(x for x in GEMINI_FALLBACK_MODELS if x not in (GEMINI_LITE_MODEL, GEMINI_REASONING_MODEL, GEMINI_AUDIT_RETRY_MODEL)), GEMINI_AUDIT_RETRY_MODEL)
        )
        synth_fallbacks = list(dict.fromkeys(m for m in raw_fallbacks if m in GEMINI_FALLBACK_MODELS or m in (GEMINI_AUDIT_RETRY_MODEL, GEMINI_LITE_MODEL)))
        aviso_geo = (plan.aviso_geo or "").strip()

        if len(plan.territorios) > MASSIVE_COMPARISON_BATCH_THRESHOLD:
            return self._synthesize_massive_comparison_map_reduce(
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
        synthesis, model_used = _call_structured_llm(
            prompt=prompt,
            schema=LegalSynthesisSchema,
            preferred_model=preferred_synth_model,
            system_instruction=build_synthesis_system_instruction(current_year),
            temperature=0.0,
            usage_out=step_usage,
            step_name=step_name,
            timeout_ms=25000,
            fallback_models=synth_fallbacks,
            validator=_validate_synthesis_response,
        )

        final_md = synthesis.respuesta_final_markdown or ""
        if aviso_geo:
            head_norm = _normalize_text(final_md[:320])
            aviso_snippet = _normalize_text(aviso_geo[:40])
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

    def _run_massive_comparison_map_batches(
        self,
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
    ) -> tuple[dict[str, TerritoryComparisonRow], list[dict[str, Any]], list[str], int]:
        """Ejecuta en paralelo los lotes Map por territorio y alinea filas resultantes."""
        batches = [unique_terrs[i : i + MASSIVE_COMPARISON_BATCH_SIZE] for i in range(0, len(unique_terrs), MASSIVE_COMPARISON_BATCH_SIZE)]
        batch_system_instruction = build_map_reduce_batch_system_instruction(current_year)

        def _process_batch(batch_idx: int, batch_terrs: list[str]):
            terr_blocks: list[str] = []
            for t_key in batch_terrs:
                t_docs = [d for d in docs if self._doc_matches_territory_key(d, t_key)]
                if not t_docs:
                    terr_blocks.append(f"=== TERRITORIO: {t_key} ({_pretty_territory_label(t_key)}) ===\n(Sin fragmentos provinciales recuperados)")
                    continue
                frag_lines = [
                    f"-- Fragmento {idx_d} | NORMA: {d.norma_titulo} | SECCIÓN: {d.titulo_o_capitulo} | ARTÍCULO/TABLA: {d.articulo} | TIPO: {d.tipo_contenido} --\n{d.text}"
                    for idx_d, d in enumerate(t_docs, start=1)
                ]
                terr_blocks.append(f"=== TERRITORIO: {t_key} ({_pretty_territory_label(t_key)}) ===\n" + "\n\n".join(frag_lines))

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
                parsed, m_used = _call_structured_llm(
                    prompt=prompt,
                    schema=BatchComparisonExtractionSchema,
                    preferred_model=preferred_synth_model,
                    system_instruction=batch_system_instruction,
                    temperature=0.0,
                    usage_out=local_usage,
                    step_name=step_lbl,
                    timeout_ms=25000,
                    fallback_models=synth_fallbacks,
                )
                return batch_idx, batch_terrs, list(parsed.filas or []), m_used, local_usage
            except Exception as exc:
                logger.warning("Fallo en lote Map #%d (%s): %s", batch_idx, batch_terrs, exc)
                fallback_rows = [
                    TerritoryComparisonRow(
                        territorio=t_key,
                        norma=f"Convenio de {_pretty_territory_label(t_key)}",
                        articulo_o_tabla="No disponible",
                        resumen_regla_o_calculo="No se pudo extraer la síntesis de este lote por indisponibilidad temporal del modelo.",
                    )
                    for t_key in batch_terrs
                ]
                return batch_idx, batch_terrs, fallback_rows, f"{preferred_synth_model}:error", local_usage

        with ThreadPoolExecutor(max_workers=min(4, max(1, len(batches)))) as pool:
            batch_results = sorted([fut.result() for fut in [pool.submit(_process_batch, i + 1, b) for i, b in enumerate(batches)]], key=lambda item: item[0])

        rows_by_terr: dict[str, TerritoryComparisonRow] = {}
        all_usage: list[dict[str, Any]] = []
        models_seen: list[str] = []
        for _, batch_terrs, batch_rows, b_model, b_usage in batch_results:
            all_usage.extend(b_usage)
            if b_model and b_model not in models_seen:
                models_seen.append(b_model)
            batch_set = set(batch_terrs)
            for row in batch_rows:
                raw_t = _normalize_text(row.territorio).strip()
                canon_t = _canonicalize_llm_province(raw_t) or raw_t.replace(" ", "_")
                matched_key = canon_t if canon_t in batch_set else next(
                    (c for c in batch_terrs if c == raw_t or _normalize_text(_pretty_territory_label(c)) in raw_t or c in raw_t),
                    None,
                )
                if matched_key and matched_key not in rows_by_terr:
                    rows_by_terr[matched_key] = row
        return rows_by_terr, all_usage, models_seen, len(batches)

    @staticmethod
    def _assemble_massive_comparison_markdown_and_citations(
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
                norma=f"Convenio de {_pretty_territory_label(t_key)}",
                articulo_o_tabla="Fragmentos recuperados",
                resumen_regla_o_calculo="No consta regulación específica en los fragmentos recuperados para este criterio.",
            )
            t_label = _pretty_territory_label(t_key)
            norma_clean = _clean_cell(row.norma) or f"Convenio de {t_label}"
            art_clean = _clean_cell(row.articulo_o_tabla) or "Articulado"
            res_clean = _clean_cell(row.resumen_regla_o_calculo)
            md_rows.append(f"| **{t_label}** | {norma_clean} ({art_clean}) | {res_clean} |")

            cite_key = (norma_clean, art_clean)
            if cite_key not in seen_citas:
                seen_citas.add(cite_key)
                citas_list.append(LegalCitation(norma=norma_clean, capa_normativa="convenio_provincial", articulo_o_tabla=art_clean, extracto_clave=res_clean[:120]))
            calcs_list.extend(row.calculos_derivados or [])
        return md_rows, citas_list, calcs_list

    def _synthesize_massive_comparison_map_reduce(
        self,
        *,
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
    ) -> LegalGraphState:
        """Síntesis Map-Reduce paralela por lotes para comparativas de N territorios sin tope."""
        effective_query = plan.effective_query or query
        cat_aleh = plan.categoria_aleh if plan.requiere_puesto is not False else None
        area_aleh = plan.area_aleh if plan.requiere_puesto is not False else None
        unique_terrs = list(dict.fromkeys(t.strip().lower() for t in plan.territorios if t and t.strip()))
        state_docs = [d for d in docs if d.capa_normativa in ("estatuto_trabajadores", "aleh_estatal")]
        state_ctx_str = "\n\n".join(f"[{d.norma_titulo} | {d.articulo}]\n{d.text[:1400]}" for d in state_docs[:3]) or "Sin fragmentos estatales adjuntos."

        retry_count = int(telemetry.audit_retries or 0)
        retry_note = (
            f"\n⚠️ REINTENTO TRAS AUDITORÍA: elimina cualquier cifra no respaldada literalmente (no verificadas previas: {prev_audit_dict.get('unverified_numbers') or []})."
            if retry_count > 0 and prev_audit_dict and not prev_audit_dict.get("passed", True)
            else ""
        )

        rows_by_terr, all_usage, models_seen, n_batches = self._run_massive_comparison_map_batches(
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
        )

        ordered_terrs = sorted(unique_terrs, key=lambda t: _normalize_text(_pretty_territory_label(t)))
        md_rows, citas_list, calcs_list = self._assemble_massive_comparison_markdown_and_citations(ordered_terrs, rows_by_terr)
        scope_title = _format_territory_scope_label(plan.territorio_label, ordered_terrs, self.indexed_territories)
        reduce_summary = self._reduce_massive_comparison_summary(query, effective_query, ordered_terrs, md_rows, GEMINI_LITE_MODEL, all_usage)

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
        telemetry.node_timings_ms["synthesize_response"] = round(float(telemetry.node_timings_ms.get("synthesize_response", 0.0)) + elapsed_ms, 1)
        telemetry.models_used["synthesize_response"] = f"map_reduce({n_batches}x):{'|'.join(models_seen) or preferred_synth_model}"
        telemetry.usage_events.extend(all_usage)

        synthesis = LegalSynthesisSchema(citas_normativas=citas_list, calculos_derivados=calcs_list, respuesta_final_markdown=final_md)
        return {"synthesis": synthesis, "final_response": final_md, "telemetry": telemetry}

    def _reduce_massive_comparison_summary(
        self,
        raw_query: str,
        effective_query: str,
        ordered_terrs: list[str],
        md_rows: list[str],
        preferred_model: str,
        usage_out: list[dict[str, Any]],
    ) -> Optional[str]:
        """Fase Reduce en comparativas masivas: síntesis ejecutiva sobre las filas comparadas."""
        if not md_rows:
            return None
        reduce_prompt = f"PREGUNTA ORIGINAL DEL USUARIO: {raw_query}\nCONSULTA RESUELTA: {effective_query}\nTOTAL CONVENIOS COMPARADOS: {len(ordered_terrs)}\n\nTABLA COMPARATIVA EXTRAÍDA:\n" + "\n".join(md_rows)
        reduce_sys = (
            "Eres un Analista Jurídico-Laboral Senior. Redacta una síntesis ejecutiva breve en Markdown que responda directamente la pregunta analítica del usuario "
            "(máximos, mínimos, empates, rangos o diferencias entre territorios) apoyándote EXCLUSIVAMENTE en la tabla adjunta, distinguiendo unidades."
        )
        try:
            summary_obj, _ = _call_structured_llm(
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

    def audit_output_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo N5 (`audit_output`): verifica citas/cifras en CPU y programa máx. 1 reintento."""
        t0 = time.perf_counter()
        plan = state.get("plan") or RoutePlan()
        docs: list[RetrievedDocument] = list(state.get("docs") or [])
        telemetry = _clone_telemetry(state)
        final_md = state.get("final_response", "")
        synthesis = state.get("synthesis")
        if synthesis is None:
            synthesis = LegalSynthesisSchema(citas_normativas=[], calculos_derivados=[], respuesta_final_markdown=final_md)
        elif isinstance(synthesis, dict):
            synthesis = LegalSynthesisSchema.model_validate(synthesis)

        audit = self._audit_numerical_and_citation_fidelity(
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

    @staticmethod
    def _normalize_number_token(num_str: str) -> str:
        """Delegado hacia `src.graph.auditor.normalize_number_token` por compatibilidad de tests."""
        return _normalize_number_token_fn(num_str)

    @classmethod
    def _safe_eval_arithmetic_expr(cls, formula: str) -> Optional[float]:
        """Delegado hacia `src.graph.auditor.safe_eval_arithmetic_expr`."""
        return _safe_eval_arithmetic_expr_fn(formula)

    @classmethod
    def _audit_table_and_pay_consistency(cls, markdown_text: str) -> list[str]:
        """Delegado hacia `src.graph.auditor.audit_table_and_pay_consistency`."""
        return _audit_table_and_pay_consistency_fn(markdown_text)

    @classmethod
    def _audit_collapsed_comparative_tables(cls, markdown_text: str) -> list[str]:
        """Delegado hacia `src.graph.auditor.audit_collapsed_comparative_tables`."""
        return _audit_collapsed_comparative_tables_fn(markdown_text)

    @classmethod
    def _audit_numerical_and_citation_fidelity(
        cls,
        synthesis: LegalSynthesisSchema,
        docs: list[RetrievedDocument],
        user_query: str = "",
        expected_territorio: Optional[str] = None,
    ) -> AuditReport:
        """Delegado hacia `src.graph.auditor.audit_numerical_and_citation_fidelity`."""
        return _audit_numerical_and_citation_fidelity_fn(
            synthesis=synthesis,
            docs=docs,
            user_query=user_query,
            expected_territorio=expected_territorio,
        )
