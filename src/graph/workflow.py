"""Compilación del grafo agéntico en LangGraph y ejecución con Memoria Multi-Sesión (SQLite) para AiHoreca."""

from __future__ import annotations

from contextlib import nullcontext
import json
import logging
from typing import Any, Iterator, Optional

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.graph.memory import SessionMemoryStore
from src.graph.nodes import AiHorecaGraphNodes
from src.graph.state import LegalGraphState
from src.retrieval.vector_store import AiHorecaVectorStore

logger = logging.getLogger(__name__)


def _route_after_analysis(state: LegalGraphState):
    """Arista condicional con fan-out paralelo Send() tras Guardrail + Gatekeeper + Traductor ALEH."""
    decision = state.get("route_decision", "block_out_of_scope")
    if decision in ("block_out_of_scope", "ask_clarification"):
        return decision
    if decision == "parallel_retrieve":
        base_payload = {
            "query": state.get("query", ""),
            "effective_query": state.get("effective_query", ""),
            "query_busqueda_hibrida": state.get("query_busqueda_hibrida", ""),
            "oficio_coloquial_detectado": state.get("oficio_coloquial_detectado"),
            "categoria_profesional_aleh": state.get("categoria_profesional_aleh"),
            "area_funcional_aleh": state.get("area_funcional_aleh"),
            "requiere_puesto_o_categoria": state.get("requiere_puesto_o_categoria"),
            "aspectos_a_resolver": list(state.get("aspectos_a_resolver") or []),
            "requiere_tablas_salariales": state.get("requiere_tablas_salariales"),
        }
        sends = [Send("retrieve_state_layers", base_payload)]
        for terr in state.get("territorios_normalizados") or []:
            if terr:
                sends.append(Send("retrieve_territory", {**base_payload, "target_territorio": terr}))
        return sends
    return "block_out_of_scope"


def _route_after_verify(state: LegalGraphState) -> str:
    """Ejecuta un máximo de 1 salto adicional (`expand_retrieval`) si faltan remisiones internas o la relevancia es baja."""
    if state.get("needs_retrieval_expansion") and int(state.get("retrieval_hop") or 0) < 1:
        return "expand_retrieval"
    return "synthesize_response"


def _route_after_audit(state: LegalGraphState):
    """Reintenta la síntesis una única vez si el auditor determinista detectó cifras no verificadas o falta de citas."""
    if state.get("audit_needs_retry"):
        return "synthesize_response"
    return END


def build_aihoreca_graph(vector_store: Optional[AiHorecaVectorStore] = None):
    """Construye y compila la máquina de estados (StateGraph) de AiHoreca."""
    nodes = AiHorecaGraphNodes(vector_store=vector_store)

    workflow = StateGraph(LegalGraphState)

    workflow.add_node("analyze_and_route", nodes.analyze_and_route_node)
    workflow.add_node("block_out_of_scope", nodes.block_out_of_scope_node)
    workflow.add_node("ask_clarification", nodes.ask_clarification_node)
    workflow.add_node("retrieve_state_layers", nodes.retrieve_state_layers_node)
    workflow.add_node("retrieve_territory", nodes.retrieve_territory_node)
    workflow.add_node("verify_retrieval", nodes.verify_retrieval_node)
    workflow.add_node("expand_retrieval", nodes.expand_retrieval_node)
    workflow.add_node("synthesize_response", nodes.synthesize_response_node)
    workflow.add_node("audit_output", nodes.audit_output_node)

    workflow.add_edge(START, "analyze_and_route")

    workflow.add_conditional_edges(
        "analyze_and_route",
        _route_after_analysis,
        [
            "block_out_of_scope",
            "ask_clarification",
            "retrieve_state_layers",
            "retrieve_territory",
        ],
    )

    workflow.add_edge("block_out_of_scope", END)
    workflow.add_edge("ask_clarification", END)

    workflow.add_edge("retrieve_state_layers", "verify_retrieval")
    workflow.add_edge("retrieve_territory", "verify_retrieval")
    workflow.add_conditional_edges(
        "verify_retrieval",
        _route_after_verify,
        {
            "expand_retrieval": "expand_retrieval",
            "synthesize_response": "synthesize_response",
        },
    )
    workflow.add_edge("expand_retrieval", "synthesize_response")
    workflow.add_edge("synthesize_response", "audit_output")
    workflow.add_conditional_edges(
        "audit_output",
        _route_after_audit,
        {
            "synthesize_response": "synthesize_response",
            END: END,
        },
    )

    return workflow.compile()


def _prepare_initial_state(
    query: str,
    session_id: Optional[str] = None,
    memory_store: Optional[SessionMemoryStore] = None,
    conversation_history: Optional[list[dict[str, str]]] = None,
    db_lock: Optional[Any] = None,
) -> tuple[Optional[SessionMemoryStore], str, LegalGraphState]:
    """Inicializa sesión SQLite, working memory slots e historial compacto para una ejecución del grafo."""
    store = memory_store or (SessionMemoryStore() if session_id else None)

    if store and session_id:
        with (db_lock or nullcontext()):
            sid = store.ensure_session(session_id)
            slots = store.get_slots(sid).model_dump()
            history = (
                conversation_history
                if conversation_history is not None
                else store.get_compact_history(sid, max_turns=4)
            )
    else:
        sid = session_id or "stateless-session"
        slots = {}
        history = conversation_history or []

    initial_state: LegalGraphState = {
        "session_id": sid,
        "query": query,
        "session_slots": slots,
        "conversation_history": history,
        "aspectos_a_resolver": [],
        "requiere_tablas_salariales": None,
        "condiciones_activas": dict(slots.get("active_condiciones") or {}),
        "territorios_normalizados": [],
        "branch_docs": [],
        "branch_timings": [],
        "retrieval_hop": 0,
        "missing_cross_refs": [],
        "needs_retrieval_expansion": False,
        "audit_retry_count": 0,
        "audit_needs_retry": False,
        "node_timings_ms": {},
        "models_used": {},
        "usage_events": [],
    }
    return store, sid, initial_state


def stream_legal_query(
    query: str,
    session_id: Optional[str] = None,
    memory_store: Optional[SessionMemoryStore] = None,
    conversation_history: Optional[list[dict[str, str]]] = None,
    compiled_graph=None,
    db_lock: Optional[Any] = None,
) -> Iterator[tuple[str, Any]]:
    """Ejecuta el grafo en streaming (`updates` + `values`), emitiendo eventos nodo a nodo y el estado final persistido."""
    graph = compiled_graph or build_aihoreca_graph()
    store, sid, initial_state = _prepare_initial_state(
        query=query,
        session_id=session_id,
        memory_store=memory_store,
        conversation_history=conversation_history,
        db_lock=db_lock,
    )

    final_state: Optional[LegalGraphState] = None
    for mode, chunk in graph.stream(initial_state, stream_mode=["updates", "values"]):
        if mode == "updates" and isinstance(chunk, dict):
            for node_name, node_delta in chunk.items():
                yield (
                    "node_update",
                    {"node": node_name, "update": node_delta or {}},
                )
        elif mode == "values" and isinstance(chunk, dict):
            final_state = chunk

    if final_state is None:
        final_state = graph.invoke(initial_state)

    if store and session_id:
        with (db_lock or nullcontext()):
            updated_slots = store.save_turn_and_update_slots(sid, final_state)
        final_state["session_slots"] = updated_slots.model_dump()

    yield ("final_state", final_state)


def run_legal_query(
    query: str,
    session_id: Optional[str] = None,
    memory_store: Optional[SessionMemoryStore] = None,
    conversation_history: Optional[list[dict[str, str]]] = None,
    compiled_graph=None,
    db_lock: Optional[Any] = None,
) -> LegalGraphState:
    """Ejecuta una consulta laboral a través del grafo agéntico con soporte de memoria persistente por `session_id`."""
    graph = compiled_graph or build_aihoreca_graph()
    store, sid, initial_state = _prepare_initial_state(
        query=query,
        session_id=session_id,
        memory_store=memory_store,
        conversation_history=conversation_history,
        db_lock=db_lock,
    )

    result_state: LegalGraphState = graph.invoke(initial_state)

    if store and session_id:
        with (db_lock or nullcontext()):
            updated_slots = store.save_turn_and_update_slots(sid, result_state)
        result_state["session_slots"] = updated_slots.model_dump()

    return result_state
