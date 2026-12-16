"""Compilación del grafo LangGraph (`C0`: 5 nodos, 7 aristas) y ejecución multi-sesión SQLite."""

from __future__ import annotations

from contextlib import nullcontext
import logging
from typing import Any, Callable, Iterator, Optional

from langgraph.graph import END, START, StateGraph

from src.graph.memory import SessionMemoryStore
from src.graph.nodes import AiHorecaGraphNodes
from src.graph.state import (
    LegalGraphState,
    SessionContext,
    SessionContextSlots,
    TurnTelemetry,
)
from src.retrieval.vector_store import AiHorecaVectorStore

logger = logging.getLogger(__name__)


def _route_after_turn(state: LegalGraphState) -> str:
    """Arista condicional E1a/E1b tras `N1 · route_turn`: atajo directo o pipeline RAG."""
    plan = state.get("plan")
    if plan is not None and plan.route == "retrieve_context":
        return "retrieve_context"
    return "respond_direct"


def _route_after_audit(state: LegalGraphState):
    """Arista condicional E5a/E5b tras `N5 · audit_output`: 1 reintento acotado o salida END."""
    audit = state.get("audit")
    if audit is not None and audit.retry_scheduled:
        return "synthesize_response"
    return END


def build_aihoreca_graph(vector_store: Optional[AiHorecaVectorStore] = None):
    """Construye y compila la máquina de estados compacta de 5 nodos (`N1..N5`) para AiHoreca."""
    nodes = AiHorecaGraphNodes(vector_store=vector_store)

    workflow = StateGraph(LegalGraphState)
    workflow.add_node("route_turn", nodes.route_turn_node)
    workflow.add_node("respond_direct", nodes.respond_direct_node)
    workflow.add_node("retrieve_context", nodes.retrieve_context_node)
    workflow.add_node("synthesize_response", nodes.synthesize_response_node)
    workflow.add_node("audit_output", nodes.audit_output_node)

    workflow.add_edge(START, "route_turn")
    workflow.add_conditional_edges(
        "route_turn",
        _route_after_turn,
        {
            "respond_direct": "respond_direct",
            "retrieve_context": "retrieve_context",
        },
    )
    workflow.add_edge("respond_direct", END)
    workflow.add_edge("retrieve_context", "synthesize_response")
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
    """Inicializa sesión SQLite, `SessionContext` e historial compacto en el estado de 8 claves."""
    store = memory_store or (SessionMemoryStore() if session_id else None)

    if store and session_id:
        with (db_lock or nullcontext()):
            sid = store.ensure_session(session_id)
            slots = store.get_slots(sid)
            history = (
                conversation_history
                if conversation_history is not None
                else store.get_compact_history(sid, max_turns=4)
            )
    else:
        sid = session_id or "stateless-session"
        slots = SessionContextSlots()
        history = conversation_history or []

    initial_state: LegalGraphState = {
        "query": query,
        "session": SessionContext(session_id=sid, slots=slots, history=history),
        "docs": [],
        "synthesis": None,
        "audit": None,
        "final_response": "",
        "telemetry": TurnTelemetry(),
    }
    return store, sid, initial_state


def stream_legal_query(
    query: str,
    session_id: Optional[str] = None,
    memory_store: Optional[SessionMemoryStore] = None,
    conversation_history: Optional[list[dict[str, str]]] = None,
    compiled_graph=None,
    db_lock: Optional[Any] = None,
    on_progress: Optional[Callable[[str, dict[str, Any]], None]] = None,
) -> Iterator[tuple[str, Any]]:
    """Ejecuta el grafo en streaming (`updates` + `values`) emitiendo eventos nodo a nodo y progreso granular."""
    graph = compiled_graph or build_aihoreca_graph()
    store, sid, initial_state = _prepare_initial_state(
        query=query,
        session_id=session_id,
        memory_store=memory_store,
        conversation_history=conversation_history,
        db_lock=db_lock,
    )

    run_config = {"configurable": {"on_progress": on_progress}} if on_progress is not None else None
    final_state: Optional[LegalGraphState] = None
    for mode, chunk in graph.stream(initial_state, config=run_config, stream_mode=["updates", "values"]):
        if mode == "updates" and isinstance(chunk, dict):
            for node_name, node_delta in chunk.items():
                yield (
                    "node_update",
                    {"node": node_name, "update": node_delta or {}},
                )
        elif mode == "values" and isinstance(chunk, dict):
            final_state = chunk

    if final_state is None:
        final_state = graph.invoke(initial_state, config=run_config)

    if store and session_id:
        with (db_lock or nullcontext()):
            updated_slots = store.save_turn_and_update_slots(sid, final_state)
        session_ctx = final_state.get("session") or SessionContext(session_id=sid)
        final_state["session"] = session_ctx.model_copy(update={"slots": updated_slots})

    yield ("final_state", final_state)


def run_legal_query(
    query: str,
    session_id: Optional[str] = None,
    memory_store: Optional[SessionMemoryStore] = None,
    conversation_history: Optional[list[dict[str, str]]] = None,
    compiled_graph=None,
    db_lock: Optional[Any] = None,
) -> LegalGraphState:
    """Ejecuta una consulta laboral a través del grafo de 5 nodos con soporte multi-sesión en SQLite."""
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
        session_ctx = result_state.get("session") or SessionContext(session_id=sid)
        result_state["session"] = session_ctx.model_copy(update={"slots": updated_slots})

    return result_state
