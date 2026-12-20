"""Contenedor mínimo de los 5 nodos del grafo LangGraph (`N1..N5`) sin fachadas ni wrappers muertos."""

from __future__ import annotations

from typing import Any, Optional

from src.config import GEMINI_FALLBACK_MODELS, get_genai_client
from src.domain.territories import get_indexed_territories
from src.graph.cross_refs import execute_retrieve_context
from src.graph.router import execute_respond_direct, execute_route_turn
from src.graph.state import LegalGraphState
from src.graph.synthesis import execute_audit_output, execute_synthesize_response
from src.llm.client import call_structured_llm as _call_structured_llm_impl
from src.retrieval.vector_store import AiHorecaVectorStore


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
    """Punto único de invocación LLM estructurada (interceptable en tests vía `patch`)."""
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
    """Resuelve dinámicamente `_call_structured_llm` en tiempo de llamada."""
    return _call_structured_llm(*args, **kwargs)


class AiHorecaGraphNodes:
    """Contenedor de los 5 nodos del grafo (`N1..N5`) con instancia única de `AiHorecaVectorStore`."""

    def __init__(self, vector_store: Optional[AiHorecaVectorStore] = None) -> None:
        self.vector_store = vector_store or AiHorecaVectorStore()
        self.indexed_territories = get_indexed_territories()

    def route_turn_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo N1 (`route_turn`): Guardrail + Gatekeeper + Correferencia + Traductor ALEH VI."""
        return execute_route_turn(
            state,
            indexed_territories=self.indexed_territories,
            call_llm=_dispatch_call_llm,
        )

    def respond_direct_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo N2 (`respond_direct`): bloqueos y aclaraciones HITL deterministas."""
        return execute_respond_direct(state, indexed_territories=self.indexed_territories)

    def retrieve_context_node(self, state: LegalGraphState, config: Optional[Any] = None) -> LegalGraphState:
        """Nodo N3 (`retrieve_context`): recuperación paralela 3-capas + rerank Cohere + salto <=1."""
        return execute_retrieve_context(self.vector_store, state, config=config)

    def synthesize_response_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo N4 (`synthesize_response`): síntesis jurídica estructurada con autocorrección."""
        return execute_synthesize_response(
            state,
            indexed_territories=self.indexed_territories,
            call_llm=_dispatch_call_llm,
        )

    def audit_output_node(self, state: LegalGraphState) -> LegalGraphState:
        """Nodo N5 (`audit_output`): verifica citas/cifras en CPU y programa máx. 1 reintento."""
        return execute_audit_output(state)
