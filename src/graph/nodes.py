"""Fachada compatible de los 5 nodos del grafo LangGraph (`C0`: `N1..N5`) delegada en submódulos cohesivos."""

from __future__ import annotations

from datetime import date
from typing import Any, Callable, Optional

from src.config import (
    GEMINI_FALLBACK_MODELS,
    MASSIVE_COMPARISON_BATCH_THRESHOLD,
    get_genai_client,
)
from src.domain.territories import (
    ALL_TERRITORIES_SENTINEL,
    AUTONOMOUS_COMMUNITY_EXPANSION,
    canonical_indexed_territories as _canonical_indexed_territories,
    canonicalize_territory as _canonicalize_llm_province,
    collapse_multiprovincial_territories as _collapse_multiprovincial_territories,
    format_supported_territories_display as _format_supported_territories_display,
    get_indexed_territories,
    pretty_territory_label as _pretty_territory_label,
)
from src.graph.auditor import (
    audit_collapsed_comparative_tables as _audit_collapsed_comparative_tables_fn,
    audit_numerical_and_citation_fidelity as _audit_numerical_and_citation_fidelity_fn,
    audit_table_and_pay_consistency as _audit_table_and_pay_consistency_fn,
    normalize_number_token as _normalize_number_token_fn,
    safe_eval_arithmetic_expr as _safe_eval_arithmetic_expr_fn,
)
from src.graph.comparison import execute_massive_comparison_map_reduce
from src.graph.cross_refs import (
    DISP_SUBTYPE_CANON as _DISP_SUBTYPE_CANON,
    ORDINAL_REF_MAP as _ORDINAL_REF_MAP,
    build_retrieval_queries,
    canon_ordinal_token as _canon_ordinal_token,
    canonicalize_legal_ref,
    doc_covers_cross_ref,
    doc_matches_territory_key,
    execute_retrieve_context,
    extract_missing_cross_refs,
    fetch_parallel_candidates,
    resolve_cross_ref_hop,
)
from src.graph.memory import SessionMemoryStore
from src.graph.router import (
    GLOBAL_COMPARISON_RE as _GLOBAL_COMPARISON_RE,
    GREETING_OR_FAREWELL_RE as _GREETING_OR_FAREWELL_RE,
    build_greeting_shortcut_state,
    clone_telemetry as _clone_telemetry,
    execute_respond_direct,
    execute_route_turn,
    normalize_router_aspects_and_conditions,
    render_clarification_message,
    resolve_turn_role,
    resolve_turn_territories,
    sanitize_direct_reply_and_route,
)
from src.graph.state import (
    AuditReport,
    IntentCategory,
    LegalGraphState,
    LegalSynthesisSchema,
    QueryAnalysisSchema,
    RouteDecision,
    RoutePlan,
    SessionContextSlots,
    TerritoryScope,
    TurnTelemetry,
    GraphNodeRoute,
)
from src.graph.synthesis import (
    execute_audit_output,
    execute_synthesize_response,
    validate_synthesis_response as _validate_synthesis_response,
)
from src.llm.client import (
    MODEL_COOLDOWN_UNTIL as _MODEL_COOLDOWN_UNTIL,
    NOT_FOUND_COOLDOWN_SECONDS as _NOT_FOUND_COOLDOWN_SECONDS,
    call_structured_llm as _call_structured_llm_impl,
)
from src.retrieval.schemas import RetrievedDocument
from src.retrieval.vector_store import AiHorecaVectorStore

__all__ = [
    "ALL_TERRITORIES_SENTINEL",
    "AUTONOMOUS_COMMUNITY_EXPANSION",
    "AiHorecaGraphNodes",
    "MASSIVE_COMPARISON_BATCH_THRESHOLD",
    "SessionMemoryStore",
    "_DISP_SUBTYPE_CANON",
    "_GLOBAL_COMPARISON_RE",
    "_GREETING_OR_FAREWELL_RE",
    "_MODEL_COOLDOWN_UNTIL",
    "_NOT_FOUND_COOLDOWN_SECONDS",
    "_ORDINAL_REF_MAP",
    "_call_structured_llm",
    "_canon_ordinal_token",
    "_canonical_indexed_territories",
    "_canonicalize_llm_province",
    "_clone_telemetry",
    "_collapse_multiprovincial_territories",
    "_format_supported_territories_display",
    "_pretty_territory_label",
    "_validate_synthesis_response",
    "get_indexed_territories",
]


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


def _dispatch_call_llm(*args: Any, **kwargs: Any) -> tuple[Any, str]:
    """Resuelve dinámicamente `_call_structured_llm` para preservar `patch('src.graph.nodes._call_structured_llm')`."""
    return _call_structured_llm(*args, **kwargs)


class AiHorecaGraphNodes:
    """Contenedor fachada de los 5 nodos del grafo (`N1..N5`) con instancia única de VectorStore."""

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
        return build_greeting_shortcut_state(query, slots, telemetry, t0)

    @staticmethod
    def _resolve_turn_territories(
        analysis: QueryAnalysisSchema,
        query: str,
        slots: SessionContextSlots,
        indexed_territories: set[str],
    ) -> tuple[Optional[str], Optional[str], list[str], TerritoryScope, Optional[str], IntentCategory]:
        return resolve_turn_territories(analysis, query, slots, indexed_territories)

    @staticmethod
    def _resolve_turn_role(
        analysis: QueryAnalysisSchema,
        slots: SessionContextSlots,
    ) -> tuple[Optional[str], Optional[str], Optional[str]]:
        return resolve_turn_role(analysis, slots)

    @staticmethod
    def _sanitize_direct_reply_and_route(
        analysis: QueryAnalysisSchema,
        intent: IntentCategory,
        requiere_bbdd: bool,
        missing_prov: bool,
        missing_role: bool,
    ) -> tuple[Optional[str], bool, GraphNodeRoute, RouteDecision]:
        return sanitize_direct_reply_and_route(analysis, intent, requiere_bbdd, missing_prov, missing_role)

    @staticmethod
    def _normalize_router_aspects_and_conditions(
        analysis: QueryAnalysisSchema,
        slots: SessionContextSlots,
    ) -> tuple[list[str], dict[str, str]]:
        return normalize_router_aspects_and_conditions(analysis, slots)

    def route_turn_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo N1 (`route_turn`): Guardrail + Gatekeeper + Correferencia + Traductor ALEH VI."""
        return execute_route_turn(
            state,
            indexed_territories=self.indexed_territories,
            call_llm=_dispatch_call_llm,
        )

    def _render_clarification_message(self, plan: RoutePlan) -> tuple[str, str]:
        return render_clarification_message(plan, self.indexed_territories)

    def respond_direct_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo N2 (`respond_direct`): bloqueos y aclaraciones HITL deterministas (0 BBDD, 0 LLM)."""
        return execute_respond_direct(state, indexed_territories=self.indexed_territories)

    @staticmethod
    def _build_retrieval_queries(plan: RoutePlan) -> tuple[str, str, Optional[str]]:
        return build_retrieval_queries(plan)

    def _fetch_parallel_candidates(
        self,
        *,
        plan: RoutePlan,
        enriched_query: str,
        rerank_query: str,
        role_context: Optional[str],
        on_progress: Optional[Callable[[str, dict[str, Any]], None]],
    ) -> tuple[list[RetrievedDocument], list[dict[str, Any]]]:
        return fetch_parallel_candidates(
            self.vector_store,
            plan=plan,
            enriched_query=enriched_query,
            rerank_query=rerank_query,
            role_context=role_context,
            on_progress=on_progress,
        )

    def _resolve_cross_ref_hop(
        self,
        *,
        selected_docs: list[RetrievedDocument],
        branch_docs: list[RetrievedDocument],
        plan: RoutePlan,
        enriched_query: str,
        role_context: Optional[str],
    ) -> tuple[list[RetrievedDocument], int, list[dict[str, Any]]]:
        return resolve_cross_ref_hop(
            self.vector_store,
            selected_docs=selected_docs,
            branch_docs=branch_docs,
            plan=plan,
            enriched_query=enriched_query,
            role_context=role_context,
        )

    def retrieve_context_node(self, state: LegalGraphState, config: Optional[Any] = None) -> LegalGraphState:
        """Nodo N3 (`retrieve_context`): recuperación paralela 3-capas + rerank Cohere + salto <=1."""
        return execute_retrieve_context(self.vector_store, state, config=config)

    @staticmethod
    def _doc_matches_territory_key(doc: RetrievedDocument, terr_key: str) -> bool:
        return doc_matches_territory_key(doc, terr_key)

    @staticmethod
    def _canonicalize_legal_ref(ref_type: str, raw_match: str) -> str:
        return canonicalize_legal_ref(ref_type, raw_match)

    @classmethod
    def _doc_covers_cross_ref(cls, doc: RetrievedDocument, ref: dict[str, str]) -> bool:
        return doc_covers_cross_ref(doc, ref)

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
        return extract_missing_cross_refs(
            selected_docs=selected_docs,
            territorios=territorios,
            enriched_query=enriched_query,
            role_context=role_context,
            requiere_tablas_salariales=requiere_tablas_salariales,
            branch_docs=branch_docs,
        )

    def synthesize_response_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo N4 (`synthesize_response`): síntesis jurídica estructurada con soporte de autocorrección."""
        return execute_synthesize_response(
            state,
            indexed_territories=self.indexed_territories,
            call_llm=_dispatch_call_llm,
        )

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
        """Delegado hacia `src.graph.comparison.execute_massive_comparison_map_reduce`."""
        return execute_massive_comparison_map_reduce(
            indexed_territories=self.indexed_territories,
            query=query,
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
            call_llm=_dispatch_call_llm,
        )

    def audit_output_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo N5 (`audit_output`): verifica citas/cifras en CPU y programa máx. 1 reintento."""
        return execute_audit_output(state, audit_fn=self._audit_numerical_and_citation_fidelity)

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
