"""Nodos de la máquina de estados agéntica (LangGraph) para AiHoreca con soporte Multi-Sesión.

Implementa:
- Nodo 0 + 1 + 2 (`analyze_and_route_node`): Guardrail de Entrada + Gatekeeper Contextual + Resolución de
  Correferencia Multi-Turno + Traductor ALEH VI en una única llamada estructurada (`Pydantic v2`) sobre
  `gemini-3.1-flash-lite` (con failover multi-modelo), aplicando precedencia temporal estricta
  (`Turno Actual > Slots de Sesión Activa`) para impedir contaminación de estado (*State Poisoning*).
- Nodo Bloqueo (`block_out_of_scope_node`): Cortocircuito de coste 0 tokens para consultas fuera de dominio
  o de provincias aún no indexadas en el MVP.
- Nodo Clarificación (`ask_clarification_node`): Cortocircuito HITL cuando la consulta requiere convenio provincial
  pero ni el turno actual ni los slots de la sesión contienen la provincia.
- Nodo 3 (`parallel_retrieval_node`): Recuperación híbrida paralela en las 3 capas normativas
  (Estatuto de los Trabajadores + VI ALEH + Convenio Colectivo Provincial estratificado) y reranking neuronal
  (`Cohere rerank-multilingual-v3.0`) con selección por cuotas jerárquicas.
- Nodo 4 (`synthesize_response_node`): Síntesis jurídica con jerarquía normativa (`Art. 3.3 ET`).
- Nodo 5 (`audit_output_node`): Auditoría determinista en CPU de citas, territorio y fidelidad numérica con autocorrección (hasta 1 reintento).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
import logging
import re
import time
from typing import Any, Optional

from src.config import (
    GEMINI_AUDIT_RETRY_MODEL,
    GEMINI_FALLBACK_MODELS,
    GEMINI_LITE_MODEL,
    GEMINI_REASONING_MODEL,
    MASSIVE_COMPARISON_BATCH_SIZE,
    MASSIVE_COMPARISON_BATCH_THRESHOLD,
    PROCESSED_DATA_DIR,
    RETRIEVAL_FINAL_TOP_K,
    RETRIEVAL_TOP_K_PER_LAYER,
    get_genai_client,
)
from src.domain.territories import (
    ALL_TERRITORIES_SENTINEL,
    AUTONOMOUS_COMMUNITY_EXPANSION,
    CANONICAL_TERRITORY_MAP as _CANONICAL_PROVINCE_MAP,
    INSULAR_SUBTERRITORIES as _INSULAR_SUBTERRITORIES,
    PRETTY_TERRITORY_LABELS as _PRETTY_TERRITORY_LABELS,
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
    LegalCitation,
    LegalGraphState,
    LegalSynthesisSchema,
    MassiveComparisonSummarySchema,
    QueryAnalysisSchema,
    RouteDecision,
    SessionContextSlots,
    TerritoryComparisonRow,
)
from src.llm.client import (
    MODEL_COOLDOWN_UNTIL as _MODEL_COOLDOWN_UNTIL,
    MODEL_QUOTA_COOLDOWN_UNTIL as _MODEL_QUOTA_COOLDOWN_UNTIL,
    NOT_FOUND_COOLDOWN_SECONDS as _NOT_FOUND_COOLDOWN_SECONDS,
    call_structured_llm as _call_structured_llm_impl,
    extract_genai_usage as _extract_genai_usage,
)
from src.retrieval.schemas import RetrievedDocument
from src.retrieval import table_classifier as tc
from src.retrieval.vector_store import AiHorecaVectorStore

logger = logging.getLogger(__name__)

# Atajo determinista de CPU para saludos y despedidas conversacionales aislados (0 tokens, <1ms)
_GREETING_OR_FAREWELL_RE = re.compile(
    r"^[¡¿]*(?:hola(?:\s+qu[eé]\s+tal|\s+buenas(?:\s+tardes|\s+noches)?)?|buenos\s+d[ií]as|buenas\s+(?:tardes|noches)|buenas|qu[eé]\s+tal|saludos|adi[oó]s|hasta\s+luego|hasta\s+pronto|muchas\s+gracias|gracias)\b[!.? ]*$",
    re.IGNORECASE,
)

# Detección determinista de solicitudes de comparativa abierta/global o indiferencia provincial
_GLOBAL_COMPARISON_RE = re.compile(
    r"\b(?:cada|todas?\s+las)\s+provincias?|da\s+igual\s+(?:en\s+qu[eé]\s+)?provincia|en\s+ninguna\s+provincia|de\s+toda\s+espa[nñ]a|comparativa\s+general|ranking\s+de\s+provincias\b",
    re.IGNORECASE,
)

# Mapa simétrico ES/CA/GL/EU de ordinales y numeración romana para normalizar disposiciones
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


class AiHorecaGraphNodes:
    """Contenedor de nodos del grafo agéntico con instancia compartida de Qdrant VectorStore."""

    def __init__(self, vector_store: Optional[AiHorecaVectorStore] = None) -> None:
        self.vector_store = vector_store or AiHorecaVectorStore()
        self.indexed_territories = get_indexed_territories()

    @staticmethod
    def _build_greeting_shortcut_state(
        query: str,
        slots: SessionContextSlots,
        state: LegalGraphState,
        t0: float,
    ) -> LegalGraphState:
        """Construye respuesta determinista de coste 0 tokens para saludos o cortesía aislada."""
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        timings = dict(state.get("node_timings_ms") or {})
        timings["analyze_and_route"] = elapsed_ms
        models_used = dict(state.get("models_used") or {})
        models_used["analyze_and_route"] = "cpu_deterministic_shortcut"
        return {
            "effective_query": query,
            "intent": "HOSPITALITY_CORE",
            "motivo_clasificacion": "Saludo o cortesía inicial sin consulta jurídica (atajo determinista CPU)",
            "provincia_detectada": None,
            "territorio_normalizado": slots.active_territorio,
            "territorios_normalizados": [slots.active_territorio] if slots.active_territorio else [],
            "requiere_consulta_normativa_bbdd": False,
            "requiere_convenio_provincial": False,
            "requiere_puesto_o_categoria": False,
            "es_comparativa_global": False,
            "respuesta_conversacional_directa": None,
            "aviso_ambiguedad_geografica": None,
            "datos_completos": False,
            "route_decision": "ask_clarification",
            "oficio_coloquial_detectado": slots.active_oficio_coloquial,
            "categoria_profesional_aleh": slots.active_categoria_aleh,
            "area_funcional_aleh": slots.active_area_funcional_aleh,
            "query_busqueda_hibrida": query,
            "aspectos_a_resolver": [],
            "requiere_tablas_salariales": False,
            "condiciones_activas": dict(slots.active_condiciones or {}),
            "node_timings_ms": timings,
            "models_used": models_used,
        }

    @staticmethod
    def _resolve_turn_territories(
        analysis: QueryAnalysisSchema,
        query: str,
        slots: SessionContextSlots,
        indexed_territories: set[str],
    ) -> tuple[Optional[str], Optional[str], list[str], bool, Optional[str], str]:
        """Resuelve territorios del turno actual con precedencia estricta sobre slots previos."""
        canonical_all = _canonical_indexed_territories(indexed_territories)

        def _parse_prov_items(raw_items: list[str]) -> list[str]:
            out_provs: list[str] = []
            seen_p: set[str] = set()
            for item in raw_items:
                item_norm = _normalize_text(str(item or "")).strip(" _")
                if item_norm == ALL_TERRITORIES_SENTINEL:
                    for c_terr in canonical_all:
                        if c_terr not in seen_p:
                            seen_p.add(c_terr)
                            out_provs.append(c_terr)
                    continue
                for tok in re.split(r"[,/|·;()]|\s+y\s+", str(item or "")):
                    canon = _canonicalize_llm_province(tok.strip(" _"))
                    if canon == ALL_TERRITORIES_SENTINEL:
                        for c_terr in canonical_all:
                            if c_terr not in seen_p:
                                seen_p.add(c_terr)
                                out_provs.append(c_terr)
                        continue
                    if canon and canon not in seen_p:
                        seen_p.add(canon)
                        out_provs.append(canon)
            return out_provs

        aviso_geo = (getattr(analysis, "aviso_ambiguedad_geografica", None) or "").strip() or None
        if aviso_geo and re.search(
            r"(?i)no\s+has\s+especificado|no\s+se\s+ha\s+indicado|falta\s+especificar",
            aviso_geo,
        ):
            aviso_geo = None

        current_turn_provs = _collapse_multiprovincial_territories(
            _parse_prov_items(list(analysis.provincias_detectadas_en_turno_actual or [])),
            indexed_territories,
        )
        is_global_request_in_turn = bool(
            getattr(analysis, "es_comparativa_global", False)
            or _GLOBAL_COMPARISON_RE.search(query)
        )
        is_all_indexed = False
        if current_turn_provs:
            if canonical_all and set(canonical_all).issubset(set(current_turn_provs)):
                candidate_provs = list(canonical_all)
                is_all_indexed = True
            else:
                candidate_provs = current_turn_provs
        elif is_global_request_in_turn and analysis.intent != "OUT_OF_SCOPE" and not aviso_geo:
            candidate_provs = list(canonical_all)
            is_all_indexed = bool(canonical_all)
        elif aviso_geo or not analysis.requiere_convenio_provincial:
            candidate_provs = []
        else:
            raw_slot_terr = (slots.active_territorio or "").strip()
            if raw_slot_terr.lower() == ALL_TERRITORIES_SENTINEL:
                if slots.pending_clarification_query or is_global_request_in_turn:
                    candidate_provs = list(canonical_all)
                    is_all_indexed = bool(canonical_all)
                else:
                    candidate_provs = []
            else:
                candidate_provs = _collapse_multiprovincial_territories(
                    _parse_prov_items([raw_slot_terr] if raw_slot_terr else []),
                    indexed_territories,
                )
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
        intent = analysis.intent
        territorio_norm: Optional[str] = None
        territorios_norm_list: list[str] = []
        if intent != "OUT_OF_SCOPE" and candidate_provs:
            if all(c in indexed_territories for c in candidate_provs):
                intent = "HOSPITALITY_CORE"
                territorio_norm = raw_prov
                territorios_norm_list = candidate_provs
            else:
                intent = "UNSUPPORTED_PROVINCE"
                territorio_norm = raw_prov
        return raw_prov, territorio_norm, territorios_norm_list, is_all_indexed, aviso_geo, intent

    @staticmethod
    def _sanitize_direct_reply_and_route(
        analysis: QueryAnalysisSchema,
        intent: str,
        requiere_bbdd: bool,
        missing_prov: bool,
        missing_role: bool,
    ) -> tuple[Optional[str], bool, bool, RouteDecision]:
        """Aplica la decisión determinista de ruta y bloquea cortocircuitos con contenido jurídico."""
        if intent in ("OUT_OF_SCOPE", "UNSUPPORTED_PROVINCE"):
            requiere_bbdd = False
            datos_completos = False
            route_decision: RouteDecision = "block_out_of_scope"
        elif not requiere_bbdd or missing_prov or missing_role:
            datos_completos = False
            route_decision = "ask_clarification"
        else:
            datos_completos = True
            route_decision = "parallel_retrieve"

        direct_conv_reply = (
            (getattr(analysis, "respuesta_conversacional_directa", None) or "").strip() or None
            if (intent == "HOSPITALITY_CORE" and not requiere_bbdd)
            else None
        )
        if direct_conv_reply and re.search(
            r"(?i)"
            r"\bart(?:[íi]culo|\.)\s*\d+"
            r"|\b(?:estatuto\s+de\s+los\s+trabajadores|vi\s+aleh|\baleh\b|convenio\s+(?:colectivo\s+)?(?:provincial\s+)?de\s+[a-záéíóúñ]{3,})\b"
            r"|\b\d{1,2}\s+de\s+(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)\b"
            r"|\b\d+(?:[.,]\d+)?\s*(?:€|euros?|%|por\s+ciento)\b"
            r"|\b(?:plazo|l[íi]mite)\s+m[áa]ximo\s+legal|inter[ée]s\s+por\s+mora\b",
            direct_conv_reply,
        ):
            logger.info(
                "Guarda CPU: anulado cortocircuito directo del router por contener contenido jurídico/cuantitativo verificable."
            )
            direct_conv_reply = None
            requiere_bbdd = True
            datos_completos = not (missing_prov or missing_role)
            route_decision = "ask_clarification" if (missing_prov or missing_role) else "parallel_retrieve"
        return direct_conv_reply, requiere_bbdd, datos_completos, route_decision

    @staticmethod
    def _normalize_router_aspects_and_conditions(
        analysis: QueryAnalysisSchema,
        slots: SessionContextSlots,
    ) -> tuple[list[str], dict[str, str]]:
        """Deduplica aspectos del router y normaliza el diccionario de condiciones activas."""
        aspectos_resueltos: list[str] = []
        seen_asp: set[str] = set()
        for raw_asp in (getattr(analysis, "aspectos_a_resolver", None) or []):
            asp_clean = re.sub(r"\s+", " ", str(raw_asp or "")).strip()
            asp_key = _normalize_text(asp_clean)
            if asp_clean and asp_key not in seen_asp:
                seen_asp.add(asp_key)
                aspectos_resueltos.append(asp_clean)
                if len(aspectos_resueltos) >= 5:
                    break

        raw_cond_upd = getattr(analysis, "condiciones_activas_actualizadas", None)
        if isinstance(raw_cond_upd, list):
            condiciones_activas: dict[str, str] = {}
            for idx_c, entry in enumerate(raw_cond_upd, start=1):
                txt = str(entry or "").strip()
                if not txt:
                    continue
                if ":" in txt:
                    k_part, v_part = txt.split(":", 1)
                    k_clean, v_clean = k_part.strip(), v_part.strip()
                    if k_clean and v_clean:
                        condiciones_activas[k_clean] = v_clean
                else:
                    condiciones_activas[f"condicion_{idx_c}"] = txt
        elif isinstance(raw_cond_upd, dict):
            condiciones_activas = {
                str(k).strip(): str(v).strip()
                for k, v in raw_cond_upd.items()
                if str(k).strip() and str(v).strip()
            }
        else:
            condiciones_activas = dict(slots.active_condiciones or {})
        return aspectos_resueltos, condiciones_activas

    def analyze_and_route_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo 0 + 1 + 2: Guardrail + Gatekeeper + Resolución de Correferencia Multi-Turno + Traductor ALEH VI."""
        t0 = time.perf_counter()
        query = state.get("query", "").strip()
        history = state.get("conversation_history") or []
        slots = SessionContextSlots.model_validate(state.get("session_slots") or {})

        if not slots.pending_clarification_query and _GREETING_OR_FAREWELL_RE.match(query):
            return self._build_greeting_shortcut_state(query, slots, state, t0)

        supported_inline, _ = _format_supported_territories_display(self.indexed_territories)
        indexed_list_str = (
            f"{', '.join(sorted(self.indexed_territories))} "
            f"(cobertura legible: {supported_inline.replace('**', '')})"
        )
        system_instruction = build_router_system_instruction(indexed_list_str)
        compact_history = SessionMemoryStore.compact_history_for_router(history)
        prompt = (
            f"SLOTS ACTIVOS DE LA SESIÓN (WORKING MEMORY): {json.dumps(slots.model_dump(), ensure_ascii=False)}\n"
            f"VENTANA COMPACTA DE TURNOS RECIENTES: {json.dumps(compact_history, ensure_ascii=False)}\n"
            f"MENSAJE ACTUAL DEL USUARIO: {query}\n"
            f"TERRITORIOS SOPORTADOS EN ÍNDICE QDRANT: {indexed_list_str}"
        )

        step_usage: list[dict[str, Any]] = []
        analysis, model_used = _call_structured_llm(
            prompt=prompt,
            schema=QueryAnalysisSchema,
            preferred_model=GEMINI_LITE_MODEL,
            system_instruction=system_instruction,
            temperature=0.0,
            usage_out=step_usage,
            step_name="analyze_and_route",
            timeout_ms=12000,
            thinking_level="minimal",
        )

        raw_prov, territorio_norm, territorios_norm_list, is_all_indexed, aviso_geo, intent = (
            self._resolve_turn_territories(analysis, query, slots, self.indexed_territories)
        )

        if analysis.cambio_de_puesto_en_turno_actual or not slots.active_categoria_aleh:
            oficio_resuelto = analysis.oficio_coloquial_detectado or slots.active_oficio_coloquial
            cat_aleh_resuelta = analysis.categoria_profesional_aleh or slots.active_categoria_aleh
            area_aleh_resuelta = analysis.area_funcional_aleh or slots.active_area_funcional_aleh
        else:
            oficio_resuelto = slots.active_oficio_coloquial or analysis.oficio_coloquial_detectado
            cat_aleh_resuelta = slots.active_categoria_aleh or analysis.categoria_profesional_aleh
            area_aleh_resuelta = slots.active_area_funcional_aleh or analysis.area_funcional_aleh

        effective_query = (analysis.consulta_autocontenida_resuelta or query).strip()
        if slots.pending_clarification_query and len(query.split()) <= 10:
            if slots.pending_clarification_query.lower()[:20] not in effective_query.lower():
                context_parts: list[str] = []
                if territorio_norm:
                    context_parts.append(f"Provincia: {territorio_norm}")
                if oficio_resuelto:
                    context_parts.append(f"Puesto: {oficio_resuelto}")
                suffix = f" ({', '.join(context_parts)})" if context_parts else f" ({query})"
                effective_query = f"{slots.pending_clarification_query}{suffix}"

        has_pending = bool(slots.pending_clarification_query)
        was_unsupported_reclassified = (
            analysis.intent == "UNSUPPORTED_PROVINCE" and intent == "HOSPITALITY_CORE"
        )
        requiere_bbdd = bool(
            analysis.requiere_consulta_normativa_bbdd
            or has_pending
            or was_unsupported_reclassified
        )
        missing_prov = bool(analysis.requiere_convenio_provincial and not territorio_norm)
        missing_role = bool(analysis.requiere_puesto_o_categoria and not cat_aleh_resuelta)

        direct_conv_reply, requiere_bbdd, datos_completos, route_decision = (
            self._sanitize_direct_reply_and_route(
                analysis, intent, requiere_bbdd, missing_prov, missing_role
            )
        )
        aspectos_resueltos, condiciones_activas = self._normalize_router_aspects_and_conditions(
            analysis, slots
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        timings = dict(state.get("node_timings_ms") or {})
        timings["analyze_and_route"] = elapsed_ms
        models_used = dict(state.get("models_used") or {})
        models_used["analyze_and_route"] = model_used

        return {
            "effective_query": effective_query,
            "intent": intent,
            "motivo_clasificacion": analysis.motivo_clasificacion,
            "provincia_detectada": raw_prov,
            "territorio_normalizado": territorio_norm,
            "territorios_normalizados": territorios_norm_list,
            "requiere_consulta_normativa_bbdd": requiere_bbdd,
            "requiere_convenio_provincial": analysis.requiere_convenio_provincial,
            "requiere_puesto_o_categoria": analysis.requiere_puesto_o_categoria,
            "es_comparativa_global": bool(is_all_indexed),
            "respuesta_conversacional_directa": direct_conv_reply,
            "aviso_ambiguedad_geografica": aviso_geo,
            "datos_completos": datos_completos,
            "route_decision": route_decision,
            "oficio_coloquial_detectado": oficio_resuelto,
            "categoria_profesional_aleh": cat_aleh_resuelta,
            "area_funcional_aleh": area_aleh_resuelta,
            "query_busqueda_hibrida": analysis.query_busqueda_hibrida or effective_query,
            "aspectos_a_resolver": aspectos_resueltos,
            "requiere_tablas_salariales": getattr(analysis, "requiere_tablas_salariales", None),
            "condiciones_activas": condiciones_activas,
            "node_timings_ms": timings,
            "models_used": models_used,
            "usage_events": step_usage,
        }

    def block_out_of_scope_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo de Bloqueo Determinista (0 tokens de generación): rechaza consultas ajenas o provincias no indexadas."""
        t0 = time.perf_counter()
        intent = state.get("intent", "OUT_OF_SCOPE")
        prov = state.get("provincia_detectada")

        supported_inline, _ = _format_supported_territories_display(self.indexed_territories)

        if intent == "UNSUPPORTED_PROVINCE" and prov:
            prov_pretty = _pretty_territory_label(prov)
            msg = (
                f"### Aviso de Cobertura Territorial\n\n"
                f"He detectado que tu consulta pertenece al ámbito laboral de **Hostelería**, pero hace referencia a **{prov_pretty}**.\n\n"
                f"- **Estado actual del índice normativo**: Están indexados y verificados los convenios colectivos de "
                f"{supported_inline}, además de las dos normas estatales "
                f"(**Estatuto de los Trabajadores** y **VI Acuerdo Laboral Estatal de Hostelería — ALEH VI**).\n"
                f"- **Por rigor jurídico (Cero Alucinación)**: No puedo aplicarte tablas salariales ni condiciones de otra provincia ni responderte solo con el Estatuto de los Trabajadores "
                f"ocultando las mejoras del Convenio Colectivo de {prov_pretty}.\n\n"
                f"Si deseas consultar únicamente la **clasificación profesional estatal (Áreas Funcionales del VI ALEH)** o los **mínimos generales del Estatuto de los Trabajadores**, "
                f"indícalo expresamente o realiza tu consulta para uno de los territorios disponibles ({supported_inline})."
            )
        else:
            msg = (
                "### Consulta Fuera del Dominio de Especialización\n\n"
                "Soy **AiHoreca**, un asistente jurídico-laboral especializado exclusivamente en el **Sector de Hostelería y Turismo en España**.\n\n"
                f"- **Motivo de bloqueo**: {state.get('motivo_clasificacion', 'La consulta no pertenece al ámbito laboral de hostelería.')}\n"
                f"- **Ámbito de este RAG**: Resuelvo consultas sobre el **Estatuto de los Trabajadores**, el **VI Acuerdo Laboral Estatal de Hostelería (ALEH VI)** y los **Convenios Colectivos de Hostelería** indexados ({supported_inline}).\n"
                "- **No soportado**: Consultas no jurídicas, otras ramas del Derecho (civil, penal, tráfico, mercantil, fiscal) o convenios colectivos de otros sectores."
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        timings = dict(state.get("node_timings_ms") or {})
        timings["block_out_of_scope"] = elapsed_ms

        return {
            "final_response": msg,
            "retrieved_docs": [],
            "audit_report": AuditReport(
                passed=True,
                has_explicit_citations=False,
                verified_numbers=[],
                unverified_numbers=[],
                warnings=["Bloqueo determinista activado correctamente en Guardrail de Entrada."],
            ).model_dump(),
            "node_timings_ms": timings,
        }

    def ask_clarification_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo de Clarificación HITL (0 tokens extra): solicita la provincia, el puesto de trabajo o ambos cuando son indispensables."""
        t0 = time.perf_counter()
        terr = state.get("territorio_normalizado")
        oficio = state.get("oficio_coloquial_detectado")
        cat_aleh = state.get("categoria_profesional_aleh")
        area_aleh = state.get("area_funcional_aleh")
        requiere_bbdd = bool(state.get("requiere_consulta_normativa_bbdd", True))
        req_prov = bool(state.get("requiere_convenio_provincial", True))
        req_role = bool(state.get("requiere_puesto_o_categoria", False))

        missing_prov = req_prov and not terr
        missing_role = req_role and not cat_aleh

        aleh_note = ""
        if cat_aleh or area_aleh:
            aleh_note = (
                f"\n\n> **Adelanto de encuadramiento estatal (VI ALEH)**: "
                f"El puesto mencionado (*{oficio or 'indicado'}*) se encuadra a nivel estatal como **{cat_aleh or 'personal operativo'}** "
                f"dentro del **{area_aleh or 'Área Funcional correspondiente del VI ALEH'}**."
            )

        _, supported_bullets = _format_supported_territories_display(self.indexed_territories)
        territories_block = (
            " · ".join(b.removeprefix("- ").strip() for b in supported_bullets)
            if len(supported_bullets) > 8
            else "\n".join(supported_bullets)
        )

        direct_conv_reply = (state.get("respuesta_conversacional_directa") or "").strip()
        aviso_geo = (state.get("aviso_ambiguedad_geografica") or "").strip()

        if not requiere_bbdd:
            if direct_conv_reply:
                msg = direct_conv_reply
                warn_msg = "Respuesta conversacional directa ante aclaración u objeción del usuario (0 llamadas a BBDD)."
            else:
                profile_parts: list[str] = []
                if terr:
                    scope_label = _format_territory_scope_label(
                        terr,
                        state.get("territorios_normalizados"),
                        self.indexed_territories,
                    )
                    profile_parts.append(f"territorio **{scope_label}**")
                if oficio or cat_aleh:
                    profile_parts.append(f"puesto **{oficio or cat_aleh}**")
                profile_note = (
                    f"\n\nHe tomado nota de tu contexto activo ({', '.join(profile_parts)})."
                    if profile_parts
                    else ""
                )
                msg = (
                    "### ¡Hola! Soy AiHoreca — Asistente Jurídico-Laboral de Hostelería\n\n"
                    "Estoy especializado en resolver dudas laborales del **Sector de Hostelería y Turismo en España** "
                    "cruzando el **Estatuto de los Trabajadores**, el **VI Acuerdo Laboral Estatal de Hostelería (ALEH VI)** "
                    "y los **Convenios Colectivos Provinciales y Autonómicos**."
                    f"{profile_note}"
                    f"{aleh_note}\n\n"
                    "**¿Qué consulta laboral necesitas resolver?** *(Para cálculos de salario, jornada, vacaciones o permisos, "
                    "indícame tu **provincia/localidad** y tu **puesto de trabajo**):*\n"
                    f"{territories_block}"
                )
                warn_msg = "Cortocircuito conversacional activado (sin pregunta normativa concreta: 0 llamadas a BBDD)."
        elif missing_prov and missing_role:
            geo_note = f"\n\n> **Desambiguación geográfica:** {aviso_geo}" if aviso_geo else ""
            msg = (
                "### Información Requerida para el Cálculo (Provincia y Puesto de Trabajo)\n\n"
                "Para darte una respuesta jurídicamente exacta y sin asumir datos que alterarían las cifras, **necesito conocer dos datos básicos**:\n\n"
                "1. **¿En qué provincia o localidad está ubicado el centro de trabajo?** (Cada provincia tiene su propio Convenio Colectivo de Hostelería con tablas salariales, número de pagas extras y jornada anual propios).\n"
                "2. **¿Qué puesto u oficio desempeña dentro del establecimiento?** (Por ejemplo: *camarero/a, ayudante de camarero/a, cocinero/a, ayudante de cocina/pinche, friegaplatos/limpieza, recepcionista...*, ya que el salario base varía según el Grupo Profesional y Nivel salarial)."
                f"{geo_note}\n\n"
                "**Territorios disponibles actualmente en el índice:**\n"
                f"{territories_block}"
            )
            warn_msg = "Gatekeeper contextual detuvo la consulta por falta de provincia y puesto de trabajo."
        elif missing_role and not missing_prov:
            terrs_list = list(state.get("territorios_normalizados") or [])
            scope_label = _format_territory_scope_label(terr, terrs_list, self.indexed_territories)
            is_multi_scope = (
                (terr or "").strip().lower() == ALL_TERRITORIES_SENTINEL
                or len(terrs_list) > 1
                or ("," in (terr or ""))
            )
            if is_multi_scope:
                msg = (
                    f"### Puesto de Trabajo Requerido (Comparativa — {scope_label})\n\n"
                    f"He registrado el ámbito territorial solicitado: **{scope_label}** (sin tope de provincias).\n\n"
                    "Como la consulta solicita importes o cálculos que dependen de la categoría retributiva, "
                    "**necesito saber qué puesto u oficio deseas comparar** para calcular las cifras exactas sin asumir datos:\n\n"
                    "- **Sala / Barra:** Camarero/a (Grupo II), Ayudante de camarero/a (Grupo III), Barman/Sumiller.\n"
                    "- **Cocina:** Jefe/a de cocina (Grupo I), Cocinero/a (Grupo II), Ayudante de cocina / Pinche (Grupo III).\n"
                    "- **Limpieza / Pisos / Recepción:** Auxiliar de limpieza / Friegaplatos (Grupo III), Camarero/a de pisos, Recepcionista.\n\n"
                    "**¿Qué puesto o categoría profesional quieres que compare?** *(También puedes responderme pidiendo **solo las reglas o porcentajes generales** sin concretar puesto y generaré la comparativa completa).*"
                )
            else:
                msg = (
                    f"### Puesto de Trabajo Requerido (Convenio de Hostelería — {scope_label})\n\n"
                    f"He registrado que el centro de trabajo se encuentra en la provincia/territorio de **{scope_label}**.\n\n"
                    "Sin embargo, para calcular el **sueldo exacto o las condiciones retributivas** sin adivinar datos, "
                    "**necesito saber qué puesto u oficio desempeña** dentro del establecimiento.\n\n"
                    "En un establecimiento de hostelería coexisten distintos Grupos Profesionales y niveles salariales según la función:\n"
                    "- **Sala / Barra:** Camarero/a (Grupo II), Ayudante de camarero/a (Grupo III), Barman/Sumiller.\n"
                    "- **Cocina:** Jefe/a de cocina (Grupo I), Cocinero/a (Grupo II), Ayudante de cocina / Pinche (Grupo III).\n"
                    "- **Limpieza / Servicios auxiliares:** Auxiliar de limpieza / Friegaplatos (Grupo III), Camarero/a de pisos.\n\n"
                    "**¿Cuál es su puesto o categoría profesional?** *(Respóndeme directamente con el puesto y calcularé al instante su tabla salarial aplicable en "
                    f"{scope_label}, o indícame si buscas solo las **reglas o porcentajes generales** sin concretar categoría).*"
                )
            warn_msg = f"Gatekeeper contextual detuvo la consulta en {scope_label} por falta de puesto/categoría profesional."
        elif aviso_geo:
            msg = (
                "### Desambiguación Territorial Requerida\n\n"
                f"{aviso_geo}"
                f"{aleh_note}\n\n"
                "**¿De cuál de los territorios disponibles se trata?**\n"
                f"{territories_block}"
            )
            warn_msg = "Gatekeeper contextual solicitó desambiguar topónimo homónimo sin heredar territorio previo."
        else:
            msg = (
                "### Información Territorial Requerida\n\n"
                "Para darte una respuesta jurídicamente exacta y sin inventar cifras, **necesito saber en qué provincia trabajas**.\n\n"
                "En el sector de hostelería en España:\n"
                "1. El **Estatuto de los Trabajadores** fija únicamente los mínimos legales estatales.\n"
                "2. El **VI Acuerdo Laboral Estatal de Hostelería (ALEH VI)** regula las Áreas Funcionales, Grupos Profesionales y el régimen disciplinario.\n"
                "3. Sin embargo, **las tablas salariales, pluses (nocturnidad, transporte, manutención), jornada anual, descansos y días de vacaciones/licencias** "
                "dependen directamente de tu **Convenio Colectivo Provincial o Autonómico**."
                f"{aleh_note}\n\n"
                "**¿En cuál de las provincias o territorios soportados prestas servicios?**\n"
                f"{territories_block}"
            )
            warn_msg = "Gatekeeper contextual detuvo la consulta por falta de provincia obligatoria."

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        timings = dict(state.get("node_timings_ms") or {})
        timings["ask_clarification"] = elapsed_ms

        return {
            "final_response": msg,
            "retrieved_docs": [],
            "audit_report": AuditReport(
                passed=True,
                has_explicit_citations=True,
                verified_numbers=[],
                unverified_numbers=[],
                warnings=[warn_msg],
            ).model_dump(),
            "node_timings_ms": timings,
        }

    @staticmethod
    def _build_retrieval_queries(state: dict[str, Any]) -> tuple[str, str, Optional[str]]:
        """Construye de forma uniforme la query enriquecida, query de rerank y contexto del puesto."""
        effective_query = state.get("effective_query") or state.get("query", "")
        enriched_query = state.get("query_busqueda_hibrida") or effective_query
        if state.get("requiere_puesto_o_categoria") is False:
            return enriched_query, effective_query, None
        oficio = state.get("oficio_coloquial_detectado")
        cat_aleh = state.get("categoria_profesional_aleh")
        area_aleh = state.get("area_funcional_aleh")

        role_parts = [p for p in (oficio, cat_aleh, area_aleh) if p]
        role_context = " | ".join(role_parts) if role_parts else None
        rerank_query = (
            f"{effective_query} ({role_context})" if role_context else effective_query
        )
        return enriched_query, rerank_query, role_context

    def retrieve_state_layers_node(self, state: dict[str, Any]) -> dict[str, Any]:
        """Nodo B1 (Rama Send Estatal): recupera candidatos de Estatuto de los Trabajadores y VI ALEH."""
        t0 = time.perf_counter()
        enriched_query, _, role_context = self._build_retrieval_queries(state)
        step_usage: list[dict[str, Any]] = []
        docs = self.vector_store.retrieve_state_layer_candidates(
            query=enriched_query,
            top_k_per_layer=RETRIEVAL_TOP_K_PER_LAYER,
            use_cohere_rerank=True,
            role_context=role_context,
            usage_out=step_usage,
            aspectos_a_resolver=list(state.get("aspectos_a_resolver") or []),
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "branch_docs": docs,
            "branch_timings": [("state_layers", elapsed_ms)],
            "usage_events": step_usage,
        }

    def retrieve_territory_node(self, state: dict[str, Any]) -> dict[str, Any]:
        """Nodo B1 (Rama Send Territorial): recupera candidatos estratificados de un único convenio."""
        t0 = time.perf_counter()
        enriched_query, rerank_query, role_context = self._build_retrieval_queries(state)
        target_terr = str(state.get("target_territorio") or "").strip().lower()
        docs: list[RetrievedDocument] = []
        step_usage: list[dict[str, Any]] = []
        if target_terr:
            docs = self.vector_store.retrieve_territory_candidates(
                query=enriched_query,
                provincia=target_terr,
                top_k_per_layer=RETRIEVAL_TOP_K_PER_LAYER,
                use_cohere_rerank=True,
                role_context=role_context,
                usage_out=step_usage,
                topic_source_query=rerank_query,
                aspectos_a_resolver=list(state.get("aspectos_a_resolver") or []),
                requiere_tablas_salariales=state.get("requiere_tablas_salariales"),
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "branch_docs": docs,
            "branch_timings": [(f"territory:{target_terr or 'none'}", elapsed_ms)],
            "usage_events": step_usage,
        }

    @staticmethod
    def _doc_matches_territory_key(doc: RetrievedDocument, terr_key: str) -> bool:
        """Comprueba si un fragmento provincial pertenece al territorio solicitado (incluye autonomías multiprovinciales)."""
        if doc.capa_normativa != "convenio_provincial":
            return False
        t_norm = terr_key.lower().strip()
        if doc.matched_territorio and doc.matched_territorio.lower().strip() == t_norm:
            return True
        doc_t = (doc.territorio or "").lower().strip()
        if doc_t == t_norm:
            return True
        return any(
            doc_t == comm and t_norm in provs
            for comm, provs in AUTONOMOUS_COMMUNITY_EXPANSION.items()
        )

    @staticmethod
    def _canonicalize_legal_ref(ref_type: str, raw_match: str) -> str:
        """Normaliza referencias cruzadas internas ES/CA/GL/EU ('Art. 24º', 'Annex II', '14. artikulua', 'Disposició addicional primera')."""
        flat = re.sub(r"\s+", " ", _normalize_text(raw_match)).strip(" .,:;()")
        if ref_type == "articulo":
            m = re.search(
                r"\bart(?:ic(?:ulo|le)|igo|ikulu\w*)?\.?\s*(\d+)(?:\.\d+)*\s*[ºª]?(?:\s+(bis|ter|quater))?\b"
                r"|\b(\d+)\.?\s*artikulu\w*\b",
                flat,
            )
            if m:
                art_num = m.group(1) or m.group(3)
                suffix = f" {m.group(2)}" if m.group(2) else ""
                return f"art {art_num}{suffix}"
        elif ref_type == "anexo":
            m = re.search(
                r"\b(?:anexo|annex|eranskin\w*)\s+([ivxlcdm]+|\d+|unic[oa]?)\b"
                r"|\b([ivxlcdm]+|\d+)\.?\s*eranskin\w*\b",
                flat,
            )
            if m:
                anx_tok = (m.group(1) or m.group(2) or "").strip()
                if anx_tok in ("unica", "unico", "unic"):
                    anx_tok = "unico"
                return f"anexo {anx_tok}"
        elif ref_type == "disposicion":
            m = re.search(
                r"disposicio(?:n)?\s+(adicional|addicional|transitoria|final|derogatoria)\s+([a-z0-9ºª.]+)"
                r"|([a-z0-9.]+)\s+(gehigarrizko|aldi\s+baterako|azken)\s+xedapen\w*"
                r"|(gehigarrizko|aldi\s+baterako|azken)\s+xedapen\w*(?:\s+([a-z0-9.]+))?",
                flat,
            )
            if m:
                if m.group(1):
                    sub = _DISP_SUBTYPE_CANON.get(m.group(1), m.group(1))
                    ord_tok = _canon_ordinal_token(m.group(2))
                    return f"disposicion {sub} {ord_tok}".strip()
                raw_sub = (m.group(4) or m.group(5) or "").strip()
                raw_ord = (m.group(3) or m.group(6) or "1").strip()
                sub = _DISP_SUBTYPE_CANON.get(raw_sub, raw_sub)
                ord_tok = _canon_ordinal_token(raw_ord)
                return f"disposicion {sub} {ord_tok}".strip()
        return flat

    @classmethod
    def _doc_covers_cross_ref(cls, doc: RetrievedDocument, ref: dict[str, str]) -> bool:
        """Comprueba determinísticamente si la cabecera o línea de título de un fragmento cubre la referencia buscada."""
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
        ref_type = ref.get("ref_type", "")
        ref_label = ref.get("ref_label", "")
        if not ref_label:
            return False

        if ref_type == "articulo":
            surface_art = re.sub(
                r"\bart(?:ic(?:ulo|le)|igo|ikulu\w*)?\.?\s*(\d+)(?:\.\d+)*\s*[ºª]?(?:\s+(bis|ter|quater))?\b"
                r"|\b(\d+)\.?\s*artikulu\w*\b",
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
            roman_arabic = {
                "i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5",
                "vi": "6", "vii": "7", "viii": "8", "ix": "9", "x": "10",
            }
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
                r"disposicio(?:n)?\s+(?:adicional|addicional|transitoria|final|derogatoria)\s+[a-z0-9ºª.]+"
                r"|(?:[a-z0-9.]+\s+)?(?:gehigarrizko|aldi\s+baterako|azken)\s+xedapen\w*(?:\s+[a-z0-9.]+)?",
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
            r"[IVXLCDM]+|\d+[ªºa]?)\b"
            r"|(?:\b(?:lehen(?:engo)?|bigarren|hirugarren|laugarren|\d+\.?)\s+)?(?:gehigarrizko|aldi\s+baterako|azken)\s+xedapen\w*",
        )
        anexo_re = re.compile(
            r"(?i)\b(?:anexo|annex)\s+(?:[IVXLCDM]+|\d+|[uú]nic[oa]?)\b|\b(?:[IVXLCDM]+|\d+)\.?\s*eranskin\w*\b"
        )
        remission_art_re = re.compile(
            r"(?i)(?:previst[oa]?s?|establecid[oa]s?|establert[ae]?s?|regulad[oa]s?|regulat[ae]?s?|dispuest[oa]s?|disposat[ae]?s?|"
            r"indicad[oa]s?|indicat[ae]?s?|recogid[oa]s?|recollid[oa]s?|recollit[ae]?s?|remite(?:n)?|remet(?:en)?|rem[íi]tese|"
            r"conforme|seg[úu]n(?:\s+lo\s+(?:previsto|dispuesto))?|segons|d['’]acord)"
            r"\s+(?:en\s+(?:el|los|els|la|l['’]|o|os)|a\s+l['’]|al|als|ao|aos|no|nos|do|dos|amb\s+(?:el|l['’])|a\s+lo\s+(?:dispuesto|previsto)\s+en\s+(?:el|o))\s*"
            r"(art(?:[íi]c(?:ulo|le)|igo)?\.?\s*\d+(?:\.\d+)*\s*[ºª]?(?:\s+(?:bis|ter|quater))?\b)"
            r"|\b(\d+\.?\s*artikulu(?:an|aren|ko)\s+(?:ezarritako|aurreikusitako|jasotako)\w*)",
        )
        ext_suffix_re = re.compile(
            r"(?i)^\s*(?:y\s+\d+\s*)?(?:de(?:l| la)?\s+)?(?:"
            r"estatuto(?:\s+de\s+los\s+trabajadores)?|e\.?t\.?\b|aleh\b|vi\s+aleh|"
            r"acuerdo\s+laboral\s+estatal|real\s+decreto|ley\b|c[óo]digo\b|"
            r"constituc|seguridad\s+social|texto\s+refundido|r\.?d\.?\b|directiva|reglamento\s+ue)"
        )
        ext_prefix_re = re.compile(
            r"(?i)\b(?:estatuto\s+de\s+los\s+trabajadores|vi\s+aleh|real\s+decreto)\b"
        )

        missing_refs: list[dict[str, str]] = []
        seen_keys: set[tuple[str, str, str]] = set()

        max_state_score = max(
            (
                (d.rerank_score or 0.0)
                for d in selected_docs
                if d.capa_normativa in ("estatuto_trabajadores", "aleh_estatal")
            ),
            default=0.0,
        )

        for terr in territorios:
            terr_docs = [d for d in selected_docs if cls._doc_matches_territory_key(d, terr)]
            max_terr_score = max(((d.rerank_score or 0.0) for d in terr_docs), default=0.0)
            branch_terr_count = (
                sum(1 for bd in branch_docs if cls._doc_matches_territory_key(bd, terr))
                if branch_docs
                else 0
            )
            has_sufficient_prov_exploration = (
                bool(terr_docs)
                and branch_terr_count >= 6
                and (max_state_score >= 0.45 or len(terr_docs) >= 3)
            )
            if (not terr_docs or max_terr_score < 0.20) and not has_sufficient_prov_exploration:
                key = (terr, "low_coverage", enriched_query[:80])
                if key not in seen_keys:
                    seen_keys.add(key)
                    missing_refs.append(
                        {
                            "territorio": terr,
                            "ref_type": "low_coverage",
                            "ref_label": enriched_query[:120],
                            "query_hint": f"{enriched_query} {role_context or ''}".strip(),
                        }
                    )
                if len(missing_refs) >= 3:
                    break
                continue

            textual_top = [
                d
                for d in terr_docs
                if d.tipo_contenido in ("articulo", "anexo_o_disposicion")
                and not any(
                    tok in _normalize_text(d.articulo)
                    for tok in ("preambulo", "encabezado", "indice")
                )
            ][:2]

            per_terr_added = 0
            for doc in textual_top:
                if per_terr_added >= 2 or len(missing_refs) >= 3:
                    break
                body_flat = re.sub(r"\s+", " ", doc.text.split("\n\n", 1)[-1])

                candidates_found: list[tuple[str, str, int, int]] = []
                for m in disp_re.finditer(body_flat):
                    candidates_found.append(("disposicion", m.group(0), m.start(), m.end()))
                for m in anexo_re.finditer(body_flat):
                    candidates_found.append(("anexo", m.group(0), m.start(), m.end()))
                for m in remission_art_re.finditer(body_flat):
                    g_idx = 1 if m.group(1) else 2
                    candidates_found.append(("articulo", m.group(g_idx), m.start(g_idx), m.end(g_idx)))

                for ref_type, raw_match, start_pos, end_pos in candidates_found:
                    if per_terr_added >= 2 or len(missing_refs) >= 3:
                        break
                    suffix = body_flat[end_pos : end_pos + 70]
                    prefix = body_flat[max(0, start_pos - 35) : start_pos]
                    if ext_suffix_re.search(suffix) or ext_prefix_re.search(prefix):
                        continue
                    if (
                        ref_type == "anexo"
                        and requiere_tablas_salariales is False
                        and re.search(r"(?i)tablas?\s+salarial(?:es)?|incremento\s+salarial", f"{prefix} {suffix}")
                    ):
                        continue
                    norm_label = cls._canonicalize_legal_ref(ref_type, raw_match)
                    if not norm_label:
                        continue
                    ref_item = {
                        "territorio": terr,
                        "ref_type": ref_type,
                        "ref_label": norm_label,
                        "raw_label": raw_match,
                    }
                    if any(cls._doc_covers_cross_ref(td, ref_item) for td in terr_docs):
                        continue
                    dedup_key = (terr, ref_type, norm_label)
                    if dedup_key not in seen_keys:
                        seen_keys.add(dedup_key)
                        missing_refs.append(ref_item)
                        per_terr_added += 1

        return missing_refs[:3]

    def verify_retrieval_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo B2 (Fan-In + Verificador CPU Determinista): reranquea ramas y detecta remisiones ausentes."""
        t0 = time.perf_counter()
        enriched_query, rerank_query, role_context = self._build_retrieval_queries(state)
        territorios = list(state.get("territorios_normalizados") or [])
        branch_docs = list(state.get("branch_docs") or [])
        branch_timings = list(state.get("branch_timings") or [])

        t_rerank0 = time.perf_counter()
        step_usage: list[dict[str, Any]] = []
        if branch_docs:
            selected_docs = self.vector_store.rerank_and_select_by_territory(
                candidates=branch_docs,
                query=enriched_query,
                territorios=territorios,
                final_top_k=RETRIEVAL_FINAL_TOP_K,
                use_cohere_rerank=True,
                rerank_query=rerank_query,
                role_context=role_context,
                usage_out=step_usage,
                aspectos_a_resolver=list(state.get("aspectos_a_resolver") or []),
                requiere_tablas_salariales=state.get("requiere_tablas_salariales"),
            )
        else:
            selected_docs = []
        rerank_ms = (time.perf_counter() - t_rerank0) * 1000.0
        max_branch_ms = max((float(ms) for _, ms in branch_timings), default=0.0)

        t_verify0 = time.perf_counter()
        hop = int(state.get("retrieval_hop") or 0)
        if hop < 1 and territorios and len(territorios) <= MASSIVE_COMPARISON_BATCH_THRESHOLD:
            missing_refs = self._extract_missing_cross_refs(
                selected_docs=selected_docs,
                territorios=territorios,
                enriched_query=enriched_query,
                role_context=role_context,
                requiere_tablas_salariales=state.get("requiere_tablas_salariales"),
                branch_docs=branch_docs,
            )
        else:
            missing_refs = []
        verify_ms = round((time.perf_counter() - t_verify0) * 1000.0, 2)

        timings = dict(state.get("node_timings_ms") or {})
        timings["parallel_retrieval"] = round(max_branch_ms + rerank_ms, 1)
        timings["verify_retrieval"] = verify_ms
        models_used = dict(state.get("models_used") or {})
        models_used["parallel_retrieval"] = "gemini-embedding-001 + Qdrant/bm25 + rerank-multilingual-v3.0"
        models_used["verify_retrieval"] = "deterministic-cpu-verifier"

        return {
            "retrieved_docs": selected_docs,
            "missing_cross_refs": missing_refs,
            "needs_retrieval_expansion": bool(missing_refs),
            "node_timings_ms": timings,
            "models_used": models_used,
            "usage_events": step_usage,
        }

    def expand_retrieval_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo B2 (2º Salto Condicional Acotado): recupera remisiones normativas ausentes para ese territorio."""
        t0 = time.perf_counter()
        enriched_query, _, role_context = self._build_retrieval_queries(state)
        missing_refs = list(state.get("missing_cross_refs") or [])
        current_docs: list[RetrievedDocument] = list(state.get("retrieved_docs") or [])
        branch_docs: list[RetrievedDocument] = list(state.get("branch_docs") or [])
        effective_query = str(state.get("effective_query") or state.get("query") or "")
        split_territories = self.vector_store.get_split_subsector_territories()

        seen_ids = {d.chunk_id for d in current_docs}
        added_docs: list[RetrievedDocument] = []
        step_usage: list[dict[str, Any]] = []

        for ref in missing_refs:
            if len(added_docs) >= 3:
                break
            terr = ref.get("territorio", "").strip().lower()
            ref_type = ref.get("ref_type", "")
            raw_or_label = ref.get("raw_label") or ref.get("ref_label", "")
            if not terr:
                continue

            found_for_ref: list[RetrievedDocument] = []
            # Paso A (0 ms): revisar primero si la rama paralela ya había traído el fragmento en branch_docs
            for bdoc in branch_docs:
                if bdoc.chunk_id in seen_ids or not self._doc_matches_territory_key(bdoc, terr):
                    continue
                if ref_type == "low_coverage" or self._doc_covers_cross_ref(bdoc, ref):
                    item = bdoc.model_copy()
                    item.matched_territorio = terr
                    found_for_ref.append(item)
                    if len(found_for_ref) >= 2:
                        break

            # Paso B: búsqueda dirigida en Qdrant solo si no estaba en los candidatos en memoria
            if not found_for_ref:
                target_query = (
                    ref.get("query_hint") or enriched_query
                    if ref_type == "low_coverage"
                    else f"{raw_or_label} {terr} {enriched_query[:80]}".strip()
                )
                tipo_contenido = "articulo" if ref_type == "articulo" else None
                agreement_subsector = (
                    tc.extract_query_agreement_subsector(
                        effective_query, role_context=role_context
                    )
                    if terr in split_territories
                    else None
                )
                hits = self.vector_store.hybrid_search(
                    query=target_query,
                    capa_normativa="convenio_provincial",
                    provincia=terr,
                    tipo_contenido=tipo_contenido,
                    subsector=agreement_subsector,
                    top_k=4,
                    include_vectors=False,
                    usage_out=step_usage,
                    step_name=f"embed_expand_{terr}",
                )
                for h in hits:
                    if h.chunk_id in seen_ids:
                        continue
                    if ref_type != "low_coverage" and not self._doc_covers_cross_ref(h, ref):
                        continue
                    item = h.model_copy()
                    item.matched_territorio = terr
                    found_for_ref.append(item)
                    if len(found_for_ref) >= 2:
                        break

            for doc_add in found_for_ref:
                if doc_add.chunk_id not in seen_ids and len(added_docs) < 3:
                    added_docs.append(doc_add)
                    seen_ids.add(doc_add.chunk_id)

        updated_docs = current_docs + added_docs
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        timings = dict(state.get("node_timings_ms") or {})
        timings["expand_retrieval"] = elapsed_ms
        models_used = dict(state.get("models_used") or {})
        models_used["expand_retrieval"] = "targeted-qdrant-hop"

        if added_docs:
            logger.info(
                "Expansión B2 (hop 1): recuperados %d fragmentos complementarios para %s.",
                len(added_docs),
                [f"{r.get('territorio')}:{r.get('ref_label')}" for r in missing_refs],
            )

        return {
            "retrieved_docs": updated_docs,
            "retrieval_hop": int(state.get("retrieval_hop") or 0) + 1,
            "needs_retrieval_expansion": False,
            "node_timings_ms": timings,
            "models_used": models_used,
            "usage_events": step_usage,
        }

    def parallel_retrieval_node(self, state: LegalGraphState) -> LegalGraphState:
        """Envoltorio retrocompatible: recupera en 3 capas normativas y consolida en una sola llamada."""
        t0 = time.perf_counter()
        enriched_query, rerank_query, role_context = self._build_retrieval_queries(state)
        provincia = state.get("territorio_normalizado")

        docs = self.vector_store.parallel_hierarchical_retrieve(
            query=enriched_query,
            provincia=provincia,
            top_k_per_layer=RETRIEVAL_TOP_K_PER_LAYER,
            final_top_k=RETRIEVAL_FINAL_TOP_K,
            use_cohere_rerank=True,
            rerank_query=rerank_query,
            role_context=role_context,
            aspectos_a_resolver=list(state.get("aspectos_a_resolver") or []),
            requiere_tablas_salariales=state.get("requiere_tablas_salariales"),
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        timings = dict(state.get("node_timings_ms") or {})
        timings["parallel_retrieval"] = elapsed_ms
        models_used = dict(state.get("models_used") or {})
        models_used["parallel_retrieval"] = "gemini-embedding-001 + Qdrant/bm25 + rerank-multilingual-v3.0"

        return {
            "retrieved_docs": docs,
            "node_timings_ms": timings,
            "models_used": models_used,
        }

    def synthesize_response_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo 4: Síntesis Jurídica con Jerarquía Normativa (con soporte de autocorrección tras auditoría)."""
        t0 = time.perf_counter()
        raw_query = state.get("query", "")
        effective_query = state.get("effective_query") or raw_query
        provincia = state.get("territorio_normalizado")
        cat_aleh = state.get("categoria_profesional_aleh")
        area_aleh = state.get("area_funcional_aleh")
        history = state.get("conversation_history") or []
        condiciones_activas = state.get("condiciones_activas") or {}
        aspectos_a_resolver = state.get("aspectos_a_resolver") or []
        docs: list[RetrievedDocument] = state.get("retrieved_docs") or []
        retry_count = int(state.get("audit_retry_count") or 0)
        prev_audit = state.get("audit_report") or {}
        today = date.today()
        current_year = today.year

        territorios_norm = list(state.get("territorios_normalizados") or [])
        preferred_synth_model = GEMINI_REASONING_MODEL
        if retry_count > 0 and prev_audit and not prev_audit.get("passed", True):
            warnings_joined = " ".join(str(w) for w in (prev_audit.get("warnings") or []))
            if prev_audit.get("unverified_numbers") or any(
                k in warnings_joined
                for k in ("Error aritmético", "Inconsistencia", "Columnas comparativas", "cifras")
            ):
                preferred_synth_model = GEMINI_AUDIT_RETRY_MODEL

        if preferred_synth_model == GEMINI_AUDIT_RETRY_MODEL:
            raw_fallbacks = (
                GEMINI_AUDIT_RETRY_MODEL,
                *(
                    x
                    for x in GEMINI_FALLBACK_MODELS
                    if x not in (GEMINI_LITE_MODEL, GEMINI_REASONING_MODEL)
                ),
                GEMINI_LITE_MODEL,
            )
        else:
            raw_fallbacks = (
                GEMINI_LITE_MODEL,
                *(
                    x
                    for x in GEMINI_FALLBACK_MODELS
                    if x not in (GEMINI_LITE_MODEL, GEMINI_REASONING_MODEL, GEMINI_AUDIT_RETRY_MODEL)
                ),
                GEMINI_AUDIT_RETRY_MODEL,
            )
        synth_fallbacks = list(
            dict.fromkeys(
                m
                for m in raw_fallbacks
                if m in GEMINI_FALLBACK_MODELS or m in (GEMINI_AUDIT_RETRY_MODEL, GEMINI_LITE_MODEL)
            )
        )
        aviso_geo = (state.get("aviso_ambiguedad_geografica") or "").strip()

        if len(territorios_norm) > MASSIVE_COMPARISON_BATCH_THRESHOLD:
            return self._synthesize_massive_comparison_map_reduce(
                state=state,
                territorios_norm=territorios_norm,
                docs=docs,
                preferred_synth_model=preferred_synth_model,
                synth_fallbacks=synth_fallbacks,
                today=today,
                current_year=current_year,
                aviso_geo=aviso_geo,
                t0=t0,
            )

        context_blocks: list[str] = []
        for idx, doc in enumerate(docs, start=1):
            score_val = doc.rerank_score if doc.rerank_score is not None else doc.score
            block = (
                f"--- FRAGMENTO #{idx} ---\n"
                f"NORMA: {doc.norma_titulo}\n"
                f"CAPA_NORMATIVA: {doc.capa_normativa} | TERRITORIO: {doc.territorio}\n"
                f"SECCIÓN: {doc.titulo_o_capitulo} | ARTÍCULO/TABLA: {doc.articulo} | TIPO: {doc.tipo_contenido}\n"
                f"RELEVANCIA_RERANK: {score_val:.4f}\n"
                f"CONTENIDO:\n{doc.text}\n"
            )
            context_blocks.append(block)

        full_context_str = "\n".join(context_blocks)

        system_instruction = build_synthesis_system_instruction(current_year)
        prompt = build_synthesis_user_prompt(
            today=today,
            current_year=current_year,
            history=history,
            condiciones_activas=condiciones_activas,
            raw_query=raw_query,
            effective_query=effective_query,
            aspectos_a_resolver=aspectos_a_resolver,
            provincia=provincia,
            cat_aleh=cat_aleh,
            area_aleh=area_aleh,
            aviso_geo=aviso_geo,
            full_context_str=full_context_str,
            retry_count=retry_count,
            prev_audit=prev_audit,
        )

        step_usage: list[dict[str, Any]] = []
        step_name = f"synthesize_retry_{retry_count}" if retry_count > 0 else "synthesize_response"
        synthesis, model_used = _call_structured_llm(
            prompt=prompt,
            schema=LegalSynthesisSchema,
            preferred_model=preferred_synth_model,
            system_instruction=system_instruction,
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
            already_present = (
                "desambiguacion territorial" in head_norm
                or (aviso_snippet and aviso_snippet in head_norm)
            )
            if not already_present:
                final_md = f"> **Nota de desambiguación territorial:** {aviso_geo}\n\n{final_md}"

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        timings = dict(state.get("node_timings_ms") or {})
        timings["synthesize_response"] = round(float(timings.get("synthesize_response", 0.0)) + elapsed_ms, 1)
        models_used = dict(state.get("models_used") or {})
        models_used["synthesize_response"] = model_used

        return {
            "jerarquia_normativa_aplicada": synthesis.jerarquia_normativa_aplicada,
            "citas_normativas": [c.model_dump() for c in synthesis.citas_normativas],
            "cifras_y_datos_criticos": synthesis.cifras_y_datos_criticos,
            "calculos_derivados": [c.model_dump() for c in synthesis.calculos_derivados],
            "final_response": final_md,
            "audit_needs_retry": False,
            "node_timings_ms": timings,
            "models_used": models_used,
            "usage_events": step_usage,
        }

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
        batches = [
            unique_terrs[i : i + MASSIVE_COMPARISON_BATCH_SIZE]
            for i in range(0, len(unique_terrs), MASSIVE_COMPARISON_BATCH_SIZE)
        ]
        batch_system_instruction = build_map_reduce_batch_system_instruction(current_year)

        def _process_batch(
            batch_idx: int, batch_terrs: list[str]
        ) -> tuple[int, list[str], list[TerritoryComparisonRow], str, list[dict[str, Any]]]:
            terr_blocks: list[str] = []
            for t_key in batch_terrs:
                t_docs = [d for d in docs if self._doc_matches_territory_key(d, t_key)]
                if not t_docs:
                    terr_blocks.append(f"=== TERRITORIO: {t_key} ({_pretty_territory_label(t_key)}) ===\n(Sin fragmentos provinciales recuperados)")
                    continue
                frag_lines = [
                    f"-- Fragmento {idx_d} | NORMA: {d.norma_titulo} | SECCIÓN: {d.titulo_o_capitulo} | "
                    f"ARTÍCULO/TABLA: {d.articulo} | TIPO: {d.tipo_contenido} --\n{d.text}"
                    for idx_d, d in enumerate(t_docs, start=1)
                ]
                terr_blocks.append(
                    f"=== TERRITORIO: {t_key} ({_pretty_territory_label(t_key)}) ===\n"
                    + "\n\n".join(frag_lines)
                )

            prompt = (
                f"FECHA ACTUAL DEL SISTEMA: {today.strftime('%d/%m/%Y')} (AÑO EN CURSO: {current_year})\n"
                f"CONSULTA OBJETIVO: {effective_query}\n"
                f"MENSAJE ORIGINAL: {raw_query}\n"
                f"PUESTO / CATEGORÍA VI ALEH: {cat_aleh or 'No especificado (reglas generales)'} | Área: {area_aleh or 'N/A'}\n"
                f"CONDICIONES ACTIVAS: {json.dumps(condiciones_activas, ensure_ascii=False)}\n"
                f"ASPECTOS A RESOLVER: {json.dumps(aspectos_a_resolver, ensure_ascii=False)}\n"
                f"TERRITORIOS DE ESTE LOTE ({len(batch_terrs)}): {json.dumps(batch_terrs, ensure_ascii=False)}\n\n"
                f"SUELO ESTATAL DE REFERENCIA (ET / VI ALEH):\n{state_ctx_str}\n\n"
                f"FRAGMENTOS POR TERRITORIO DEL LOTE:\n"
                + "\n\n".join(terr_blocks)
                + retry_note
            )
            local_usage: list[dict[str, Any]] = []
            step_lbl = (
                f"synthesize_map_batch_{batch_idx}_retry_{retry_count}"
                if retry_count > 0
                else f"synthesize_map_batch_{batch_idx}"
            )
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

        batch_results: list[tuple[int, list[str], list[TerritoryComparisonRow], str, list[dict[str, Any]]]] = []
        with ThreadPoolExecutor(max_workers=min(4, max(1, len(batches)))) as pool:
            futures = [
                pool.submit(_process_batch, b_idx + 1, b_terrs)
                for b_idx, b_terrs in enumerate(batches)
            ]
            for fut in futures:
                batch_results.append(fut.result())
        batch_results.sort(key=lambda item: item[0])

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
                matched_key = canon_t if canon_t in batch_set else None
                if matched_key is None:
                    for cand_t in batch_terrs:
                        pretty_norm = _normalize_text(_pretty_territory_label(cand_t))
                        if cand_t == raw_t or pretty_norm == raw_t or cand_t in raw_t or pretty_norm in raw_t:
                            matched_key = cand_t
                            break
                if matched_key and matched_key not in rows_by_terr:
                    rows_by_terr[matched_key] = row
        return rows_by_terr, all_usage, models_seen, len(batches)

    @staticmethod
    def _assemble_massive_comparison_markdown_and_citations(
        ordered_terrs: list[str],
        rows_by_terr: dict[str, TerritoryComparisonRow],
    ) -> tuple[list[str], list[LegalCitation], list[str], list[DerivedCalculation]]:
        """Construye la tabla Markdown determinista y consolida citas, cifras y cálculos."""
        def _clean_cell(val: str) -> str:
            return re.sub(r"\s+", " ", (val or "").replace("|", "/")).strip()

        md_rows: list[str] = []
        citas_list: list[LegalCitation] = []
        seen_citas: set[tuple[str, str]] = set()
        cifras_list: list[str] = []
        seen_cifras: set[str] = set()
        calcs_list: list[DerivedCalculation] = []

        for t_key in ordered_terrs:
            row = rows_by_terr.get(t_key)
            if row is None:
                row = TerritoryComparisonRow(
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
                citas_list.append(
                    LegalCitation(
                        norma=norma_clean,
                        capa_normativa="convenio_provincial",
                        articulo_o_tabla=art_clean,
                        extracto_clave=res_clean[:120],
                    )
                )
            for cf in row.cifras_clave:
                cf_s = str(cf or "").strip()
                if cf_s and cf_s not in seen_cifras:
                    seen_cifras.add(cf_s)
                    cifras_list.append(cf_s)
            calcs_list.extend(row.calculos_derivados or [])
        return md_rows, citas_list, cifras_list, calcs_list

    def _synthesize_massive_comparison_map_reduce(
        self,
        state: LegalGraphState,
        territorios_norm: list[str],
        docs: list[RetrievedDocument],
        preferred_synth_model: str,
        synth_fallbacks: list[str],
        today: date,
        current_year: int,
        aviso_geo: str,
        t0: float,
    ) -> LegalGraphState:
        """Síntesis Map-Reduce paralela por lotes para comparativas de N territorios sin tope ni truncamientos."""
        raw_query = state.get("query", "")
        effective_query = state.get("effective_query") or raw_query
        effective_role_applies = state.get("requiere_puesto_o_categoria") is not False
        cat_aleh = state.get("categoria_profesional_aleh") if effective_role_applies else None
        area_aleh = state.get("area_funcional_aleh") if effective_role_applies else None
        unique_terrs = list(dict.fromkeys(t.strip().lower() for t in territorios_norm if t and t.strip()))
        state_docs = [d for d in docs if d.capa_normativa in ("estatuto_trabajadores", "aleh_estatal")]
        state_ctx_str = (
            "\n\n".join(f"[{d.norma_titulo} | {d.articulo}]\n{d.text[:1400]}" for d in state_docs[:3])
            or "Sin fragmentos estatales adjuntos."
        )

        retry_count = int(state.get("audit_retry_count") or 0)
        prev_audit = state.get("audit_report") or {}
        retry_note = ""
        if retry_count > 0 and prev_audit and not prev_audit.get("passed", True):
            retry_note = (
                f"\n⚠️ REINTENTO TRAS AUDITORÍA: elimina cualquier cifra no respaldada literalmente por los fragmentos del territorio "
                f"(no verificadas previas: {prev_audit.get('unverified_numbers') or []}) y cita artículo/tabla exacta."
            )

        rows_by_terr, all_usage, models_seen, n_batches = self._run_massive_comparison_map_batches(
            unique_terrs=unique_terrs,
            docs=docs,
            state_ctx_str=state_ctx_str,
            raw_query=raw_query,
            effective_query=effective_query,
            cat_aleh=cat_aleh,
            area_aleh=area_aleh,
            condiciones_activas=state.get("condiciones_activas") or {},
            aspectos_a_resolver=state.get("aspectos_a_resolver") or [],
            today=today,
            current_year=current_year,
            retry_count=retry_count,
            retry_note=retry_note,
            preferred_synth_model=preferred_synth_model,
            synth_fallbacks=synth_fallbacks,
        )

        ordered_terrs = sorted(unique_terrs, key=lambda t: _normalize_text(_pretty_territory_label(t)))
        md_rows, citas_list, cifras_list, calcs_list = (
            self._assemble_massive_comparison_markdown_and_citations(ordered_terrs, rows_by_terr)
        )
        scope_title = _format_territory_scope_label(
            state.get("territorio_normalizado"), ordered_terrs, self.indexed_territories
        )
        reduce_summary = self._reduce_massive_comparison_summary(
            raw_query=raw_query,
            effective_query=effective_query,
            ordered_terrs=ordered_terrs,
            md_rows=md_rows,
            preferred_model=GEMINI_LITE_MODEL,
            usage_out=all_usage,
        )
        role_header = f"**Puesto / Categoría de referencia:** {cat_aleh}\n\n" if cat_aleh else ""
        reduce_block = f"{reduce_summary}\n\n" if reduce_summary else ""
        final_md = (
            f"{reduce_block}"
            f"### Comparativa Interprovincial ({len(ordered_terrs)} convenios — {scope_title})\n\n"
            f"{role_header}"
            "| Territorio | Norma y Artículo/Tabla | Regla / Cuantía Aplicable |\n"
            "| :--- | :--- | :--- |\n"
            + "\n".join(md_rows)
            + f"\n\n*Nota de cobertura:* Comparativa generada directamente sobre los **{len(ordered_terrs)}** convenios colectivos indexados en este turno; cuando figuran cuantías económicas, corresponden a importes **brutos** según texto oficial citado."
        )
        if aviso_geo:
            final_md = f"> **Nota de desambiguación territorial:** {aviso_geo}\n\n{final_md}"

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        timings = dict(state.get("node_timings_ms") or {})
        timings["synthesize_response"] = round(float(timings.get("synthesize_response", 0.0)) + elapsed_ms, 1)
        models_used = dict(state.get("models_used") or {})
        models_used["synthesize_response"] = f"map_reduce({n_batches}x):{'|'.join(models_seen) or preferred_synth_model}"

        return {
            "jerarquia_normativa_aplicada": (
                f"Comparativa paralela Map-Reduce sobre {len(ordered_terrs)} convenios provinciales/autonómicos "
                "y suelo estatal supletorio (ET / VI ALEH) conforme al Art. 3.3 ET."
            ),
            "citas_normativas": [c.model_dump() for c in citas_list],
            "cifras_y_datos_criticos": cifras_list,
            "calculos_derivados": [c.model_dump() for c in calcs_list],
            "final_response": final_md,
            "audit_needs_retry": False,
            "node_timings_ms": timings,
            "models_used": models_used,
            "usage_events": all_usage,
        }

    def _reduce_massive_comparison_summary(
        self,
        raw_query: str,
        effective_query: str,
        ordered_terrs: list[str],
        md_rows: list[str],
        preferred_model: str,
        usage_out: list[dict[str, Any]],
    ) -> Optional[str]:
        """Fase Reduce en comparativas masivas: responde la pregunta analítica directamente sobre las filas extraídas."""
        if not md_rows:
            return None
        reduce_prompt = (
            f"PREGUNTA ORIGINAL DEL USUARIO: {raw_query}\n"
            f"CONSULTA RESUELTA: {effective_query}\n"
            f"TOTAL CONVENIOS COMPARADOS: {len(ordered_terrs)}\n\n"
            "TABLA COMPARATIVA EXTRAÍDA:\n"
            + "\n".join(md_rows)
        )
        reduce_sys = (
            "Eres un Analista Jurídico-Laboral Senior. Acabas de recibir una tabla comparativa verificada de todos los convenios indexados. "
            "Redacta una síntesis ejecutiva breve y directa en Markdown que responda exactamente la pregunta analítica del usuario "
            "(máximos, mínimos, empates, rangos o diferencias clave entre territorios) apoyándote EXCLUSIVAMENTE en los datos de la tabla adjunta. "
            "No inventes cifras ni conclusiones que no figuren en la tabla, distingue unidades cuando proceda (p. ej. días naturales vs. laborables) "
            "y advierte si varios convenios aplicaron suelo estatal supletorio o carecieron de regulación específica."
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
            txt = (summary_obj.resumen_analitico_markdown or "").strip()
            return txt or None
        except Exception as exc:
            logger.warning("Fallo en fase Reduce de comparativa masiva (se entrega solo tabla): %s", exc)
            return None

    def audit_output_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo 5 (CPU Determinista): audita cifras/citas y dispara hasta 1 reintento de síntesis si falla."""
        t0 = time.perf_counter()
        raw_query = state.get("query", "")
        effective_query = state.get("effective_query") or raw_query
        provincia = state.get("territorio_normalizado")
        docs: list[RetrievedDocument] = state.get("retrieved_docs") or []

        citas_objs = [LegalCitation.model_validate(c) for c in (state.get("citas_normativas") or [])]
        calcs_objs = [DerivedCalculation.model_validate(c) for c in (state.get("calculos_derivados") or [])]
        final_md = state.get("final_response", "")

        synthesis_obj = LegalSynthesisSchema(
            jerarquia_normativa_aplicada=state.get("jerarquia_normativa_aplicada", ""),
            citas_normativas=citas_objs,
            cifras_y_datos_criticos=list(state.get("cifras_y_datos_criticos") or []),
            calculos_derivados=calcs_objs,
            respuesta_final_markdown=final_md,
        )

        audit = self._audit_numerical_and_citation_fidelity(
            synthesis=synthesis_obj,
            docs=docs,
            user_query=f"{raw_query} {effective_query}",
            expected_territorio=provincia,
        )

        current_retry = int(state.get("audit_retry_count") or 0)
        is_massive_comp = len(state.get("territorios_normalizados") or []) > MASSIVE_COMPARISON_BATCH_THRESHOLD
        if audit.passed:
            audit_needs_retry = False
            next_retry = current_retry
        elif current_retry < 1 and not is_massive_comp:
            audit_needs_retry = True
            next_retry = current_retry + 1
            logger.warning(
                "Auditoría determinista fallida (warnings=%s). Activando autocorrección (reintento %d/1)...",
                audit.warnings,
                next_retry,
            )
        else:
            audit_needs_retry = False
            next_retry = current_retry
            if audit.warnings:
                final_md = (
                    f"{final_md}\n\n"
                    "> ⚠️ **Aviso de verificación automática:** Algunas cifras o citas requieren comprobación directa en el texto oficial citado "
                    f"({'; '.join(audit.warnings)})."
                )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        timings = dict(state.get("node_timings_ms") or {})
        timings["audit_output"] = round(float(timings.get("audit_output", 0.0)) + elapsed_ms, 2)
        models_used = dict(state.get("models_used") or {})
        models_used["audit_output"] = "deterministic-cpu-auditor"

        return {
            "audit_report": audit.model_dump(),
            "audit_retry_count": next_retry,
            "audit_needs_retry": audit_needs_retry,
            "final_response": final_md,
            "node_timings_ms": timings,
            "models_used": models_used,
        }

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
        """Nodo 5 (Guardrail Determinista de Salida): delega en `src.graph.auditor.audit_numerical_and_citation_fidelity`."""
        return _audit_numerical_and_citation_fidelity_fn(
            synthesis=synthesis,
            docs=docs,
            user_query=user_query,
            expected_territorio=expected_territorio,
        )
