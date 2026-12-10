"""Capa de Servicio Unificada y Thread-Safe para AiHoreca (`src/app/service.py`).

Resuelve el bloqueo de archivo exclusivo (`file lock`) de Qdrant Local mantendo una única instancia
compartida de `AiHorecaVectorStore` + `StateGraph` + `SessionMemoryStore`, protegida mediante
un cerrojo de concurrencia (`threading.Lock`) para entornos web (Streamlit/FastAPI) y CLI.
"""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import importlib
import inspect
import json
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

import src.app.telemetry_sync
import src.config
import src.graph.memory
import src.graph.nodes
import src.graph.state
import src.graph.workflow
import src.retrieval.vector_store
from src.app.telemetry_sync import HuggingFaceTelemetrySync
from src.config import (
    BOUNDARIES_CACHE_PATH,
    EVALUATION_RESULTS_PATH,
    PROJECT_ROOT,
    SESSION_RETENTION_DAYS,
)
from src.evaluation.evaluator import audit_corpus_and_index_stats
from src.graph.memory import SessionMemoryStore
from src.graph.nodes import _format_supported_territories_display, get_indexed_territories
from src.graph.state import (
    AuditReport,
    LegalCitation,
    SessionContextSlots,
    TurnUsageSummary,
    build_turn_usage_summary,
)
from src.graph.workflow import build_aihoreca_graph, run_legal_query, stream_legal_query
from src.retrieval.schemas import RetrievedDocument
from src.retrieval.vector_store import AiHorecaVectorStore


def _to_plain_dict(obj: Any) -> Any:
    """Convierte instancias Pydantic (incluso tras recargas importlib) a dict plano compatible con validación."""
    return obj.model_dump() if hasattr(obj, "model_dump") else obj


class SessionSummary(BaseModel):
    """Resumen estructurado de una sesión almacenada en SQLite."""

    session_id: str
    title: str
    active_territorio: Optional[str] = None
    active_oficio_coloquial: Optional[str] = None
    active_categoria_aleh: Optional[str] = None
    active_area_funcional_aleh: Optional[str] = None
    pending_clarification_query: Optional[str] = None
    created_at: str
    updated_at: str
    num_turns: int = 0


class TurnExecutionPayload(BaseModel):
    """Contrato completo de salida de un turno ejecutado por el servicio de aplicación."""

    session_id: str
    user_query: str
    effective_query: str
    intent: str
    motivo_clasificacion: str = ""
    route_decision: str
    provincia_detectada: Optional[str] = None
    territorio_normalizado: Optional[str] = None
    territorios_normalizados: list[str] = Field(default_factory=list)
    retrieval_hop: int = 0
    requiere_convenio_provincial: bool = False
    oficio_coloquial_detectado: Optional[str] = None
    categoria_profesional_aleh: Optional[str] = None
    area_funcional_aleh: Optional[str] = None
    query_busqueda_hibrida: str = ""
    jerarquia_normativa_aplicada: str = ""
    citas_normativas: list[LegalCitation] = Field(default_factory=list)
    cifras_y_datos_criticos: list[str] = Field(default_factory=list)
    retrieved_docs: list[RetrievedDocument] = Field(default_factory=list)
    audit_report: AuditReport
    updated_slots: SessionContextSlots
    node_timings_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0
    models_used: dict[str, str] = Field(default_factory=dict)
    token_usage: TurnUsageSummary = Field(default_factory=TurnUsageSummary)
    final_response: str


class AiHorecaEngineService:
    """Servicio singleton thread-safe que coordina Qdrant local, LangGraph y SQLite multi-sesión."""

    _instance: Optional[AiHorecaEngineService] = None
    _instance_version: str = ""
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self._exec_lock = threading.Lock()
        self._db_lock = threading.Lock()
        self.vector_store = AiHorecaVectorStore()
        self.memory_store = SessionMemoryStore()
        self.telemetry_sync = HuggingFaceTelemetrySync(db_path=self.memory_store.db_path)
        self.telemetry_sync.restore_from_hf_if_needed(self.memory_store)
        self._last_retention_check: float = 0.0
        self._apply_retention_policy_if_due(force=True)
        self.compiled_graph = build_aihoreca_graph(vector_store=self.vector_store)
        self._corpus_stats_cache: Optional[dict[str, Any]] = None

    def get_supported_territories_display(self) -> str:
        """Devuelve la cadena legible con todos los territorios actualmente indexados."""
        inline, _ = _format_supported_territories_display(get_indexed_territories())
        return inline.replace("**", "")

    def _apply_retention_policy_if_due(self, force: bool = False) -> int:
        """Aplica la caducidad de sesiones en origen (SESSION_RETENTION_DAYS) como máximo una vez cada 12 horas."""
        now = time.monotonic()
        if not force and now - self._last_retention_check < 12 * 3600:
            return 0
        self._last_retention_check = now
        try:
            purged = self.memory_store.purge_inactive_sessions(SESSION_RETENTION_DAYS)
        except Exception:
            return 0
        if purged:
            self.telemetry_sync.trigger_async_sync()
        return purged

    @staticmethod
    def compute_code_version() -> str:
        """Calcula una huella compacta de los módulos y activos core de `src/` para recarga en caliente."""
        src_root = PROJECT_ROOT / "src"
        watched_paths = sorted(src_root.rglob("*.py")) + [
            src_root / "domain" / "territories_data.json",
            src_root / "app" / "assets" / "editorial.css",
        ]
        digest = hashlib.md5(usedforsecurity=False)
        for p in watched_paths:
            if p.exists():
                rel = p.relative_to(PROJECT_ROOT).as_posix()
                digest.update(f"{rel}:{int(p.stat().st_mtime)};".encode("utf-8"))
        return digest.hexdigest()

    @classmethod
    def get_instance(cls, code_version: Optional[str] = None) -> AiHorecaEngineService:
        """Devuelve la instancia única del motor y recarga en caliente si los módulos de `src/` cambiaron."""
        ver = code_version or cls.compute_code_version()
        cached_inst = getattr(sys, "_aihoreca_service_instance", None)
        cached_ver = getattr(sys, "_aihoreca_service_version", "")

        if cached_inst is None or cached_ver != ver:
            with cls._instance_lock:
                cached_inst = getattr(sys, "_aihoreca_service_instance", None)
                cached_ver = getattr(sys, "_aihoreca_service_version", "")
                if cached_inst is None or cached_ver != ver:
                    if cached_inst is not None:
                        reload_order = (
                            "src.config",
                            "src.domain.territories",
                            "src.domain.text_cleaning",
                            "src.llm.client",
                            "src.retrieval.table_classifier",
                            "src.retrieval.reranker",
                            "src.retrieval.vector_store",
                            "src.graph.state",
                            "src.graph.memory",
                            "src.graph.prompts",
                            "src.graph.auditor",
                            "src.graph.nodes",
                            "src.graph.workflow",
                            "src.app.telemetry_sync",
                        )
                        for mod_name in reload_order:
                            mod = sys.modules.get(mod_name)
                            if mod is not None:
                                importlib.reload(mod)
                        cls._rebind_reloaded_symbols()
                    cached_inst = cls()
                    setattr(sys, "_aihoreca_service_instance", cached_inst)
                    setattr(sys, "_aihoreca_service_version", ver)
                    cls._instance = cached_inst
                    cls._instance_version = ver
        return cached_inst

    @staticmethod
    def _rebind_reloaded_symbols() -> None:
        """Refresca las referencias importadas a nivel de módulo tras `importlib.reload()`."""
        g = globals()
        rebind_map = (
            ("src.retrieval.vector_store", ("AiHorecaVectorStore",)),
            ("src.graph.memory", ("SessionMemoryStore",)),
            ("src.app.telemetry_sync", ("HuggingFaceTelemetrySync",)),
            ("src.graph.workflow", ("build_aihoreca_graph", "run_legal_query", "stream_legal_query")),
            ("src.graph.nodes", ("_format_supported_territories_display", "get_indexed_territories")),
            ("src.graph.state", ("build_turn_usage_summary",)),
            ("src.config", ("SESSION_RETENTION_DAYS",)),
        )
        for mod_name, attr_names in rebind_map:
            mod = sys.modules.get(mod_name)
            if mod is not None:
                for attr in attr_names:
                    if hasattr(mod, attr):
                        g[attr] = getattr(mod, attr)

    def _get_db_lock(self) -> threading.Lock:
        """Devuelve `_db_lock` con respaldo sobre `_exec_lock` en instancias previas a recarga."""
        db_lock = getattr(self, "_db_lock", None)
        return db_lock if db_lock is not None else self._exec_lock

    @staticmethod
    def _accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
        try:
            sig = inspect.signature(fn)
            return kwarg_name in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            return False

    def close(self) -> None:
        """Cierra limpiamente la conexión de Qdrant local."""
        with self._exec_lock:
            self.vector_store.close()

    def create_session(self, session_id: Optional[str] = None, title: Optional[str] = None) -> str:
        """Crea o inicializa una sesión en SQLite y devuelve su `session_id`."""
        sid = session_id or f"ses-{uuid.uuid4().hex[:6]}"
        return self.memory_store.ensure_session(session_id=sid, title=title)

    def list_active_sessions(self, min_turns: int = 0) -> list[SessionSummary]:
        """Devuelve todas las sesiones persistidas en SQLite ordenadas por actividad reciente."""
        rows = self.memory_store.list_sessions(min_turns=min_turns)
        return [SessionSummary.model_validate(r) for r in rows]

    def list_visitor_sessions(self, visitor_session_ids: list[str]) -> list[SessionSummary]:
        """Devuelve únicamente las sesiones pertenecientes al visitante actual (aislamiento web multi-usuario)."""
        allowed = set(visitor_session_ids)
        if not allowed:
            return []
        rows = self.memory_store.list_sessions()
        return [SessionSummary.model_validate(r) for r in rows if r.get("session_id") in allowed]

    def get_session_slots(self, session_id: str) -> SessionContextSlots:
        """Obtiene los slots de memoria de trabajo (Working Memory) vigentes de una sesión."""
        return self.memory_store.get_slots(session_id)

    def get_session_turns(self, session_id: str) -> list[dict[str, Any]]:
        """Recupera todos los turnos de una sesión desde SQLite con sus métricas y auditoría."""
        records = self.memory_store.get_full_turns(session_id)
        return [r.model_dump() for r in records]

    def record_turn_feedback(self, session_id: str, turn_index: int, feedback: str) -> bool:
        """Registra la valoración 👍 ('OK') / 👎 ('KO') de un turno y encola sincronización remota."""
        with self._get_db_lock():
            updated = self.memory_store.update_turn_feedback(
                session_id=session_id,
                turn_index=turn_index,
                feedback=feedback,
            )
        if updated:
            self.telemetry_sync.trigger_async_sync()
        return updated

    def reset_or_delete_session(self, session_id: str) -> None:
        """Elimina una sesión y sus turnos asociados en SQLite y agenda regeneración asíncrona de logs."""
        with self._get_db_lock():
            self.memory_store.delete_session(session_id)
        self.telemetry_sync.trigger_async_sync()

    def process_chat_turn(
        self,
        session_id: str,
        query: str,
        on_node_event: Optional[Callable[[str, dict[str, Any]], None]] = None,
    ) -> TurnExecutionPayload:
        """Ejecuta un turno conversacional de forma thread-safe (con streaming opcional nodo a nodo) y devuelve la telemetría RAG."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("La consulta del usuario no puede estar vacía.")

        # Qdrant Local usa bloqueo de fichero exclusivo (`portalocker`), pero Qdrant Cloud es concurrente:
        # serializar todo el grafo en Cloud provoca inanición global si un visitante o un rerun cancelado tarda.
        db_lock = self._get_db_lock()
        lock_ctx = nullcontext() if self.vector_store.is_cloud else self._exec_lock
        with lock_ctx:
            if on_node_event is not None:
                state_out = None
                stream_kwargs: dict[str, Any] = {
                    "query": clean_query,
                    "session_id": session_id,
                    "memory_store": self.memory_store,
                    "compiled_graph": self.compiled_graph,
                }
                if self._accepts_kwarg(stream_legal_query, "db_lock"):
                    stream_kwargs["db_lock"] = db_lock
                for event_type, payload in stream_legal_query(**stream_kwargs):
                    if event_type == "node_update":
                        on_node_event(payload["node"], payload.get("update") or {})
                    elif event_type == "final_state":
                        state_out = payload
                if state_out is None:
                    raise RuntimeError("La ejecución en streaming finalizó sin estado resultante.")
            else:
                run_kwargs: dict[str, Any] = {
                    "query": clean_query,
                    "session_id": session_id,
                    "memory_store": self.memory_store,
                    "compiled_graph": self.compiled_graph,
                }
                if self._accepts_kwarg(run_legal_query, "db_lock"):
                    run_kwargs["db_lock"] = db_lock
                state_out = run_legal_query(**run_kwargs)

        # Disparar exportación local y sincronización remota asíncrona con debounce (0 ms en el camino crítico del chat)
        self.telemetry_sync.trigger_async_sync()
        with db_lock:
            self._apply_retention_policy_if_due()

        timings = state_out.get("node_timings_ms") or {}
        total_ms = round(sum(float(v) for v in timings.values()), 1)
        raw_audit = state_out.get("audit_report") or {
            "passed": True,
            "has_explicit_citations": False,
            "verified_numbers": [],
            "unverified_numbers": [],
            "warnings": [],
        }
        raw_citas = state_out.get("citas_normativas") or []
        raw_docs = state_out.get("retrieved_docs") or []
        raw_slots = state_out.get("session_slots") or self.memory_store.get_slots(session_id)

        return TurnExecutionPayload(
            session_id=session_id,
            user_query=clean_query,
            effective_query=state_out.get("effective_query") or clean_query,
            intent=state_out.get("intent", "OUT_OF_SCOPE"),
            motivo_clasificacion=state_out.get("motivo_clasificacion", ""),
            route_decision=state_out.get("route_decision", "block_out_of_scope"),
            provincia_detectada=state_out.get("provincia_detectada"),
            territorio_normalizado=state_out.get("territorio_normalizado"),
            territorios_normalizados=list(state_out.get("territorios_normalizados") or []),
            retrieval_hop=int(state_out.get("retrieval_hop") or 0),
            requiere_convenio_provincial=bool(state_out.get("requiere_convenio_provincial", False)),
            oficio_coloquial_detectado=state_out.get("oficio_coloquial_detectado"),
            categoria_profesional_aleh=state_out.get("categoria_profesional_aleh"),
            area_funcional_aleh=state_out.get("area_funcional_aleh"),
            query_busqueda_hibrida=state_out.get("query_busqueda_hibrida", ""),
            jerarquia_normativa_aplicada=state_out.get("jerarquia_normativa_aplicada", ""),
            citas_normativas=[LegalCitation.model_validate(_to_plain_dict(c)) for c in raw_citas],
            cifras_y_datos_criticos=state_out.get("cifras_y_datos_criticos") or [],
            retrieved_docs=[RetrievedDocument.model_validate(_to_plain_dict(d)) for d in raw_docs],
            audit_report=AuditReport.model_validate(_to_plain_dict(raw_audit)),
            updated_slots=SessionContextSlots.model_validate(_to_plain_dict(raw_slots)),
            node_timings_ms=timings,
            total_latency_ms=total_ms,
            models_used=state_out.get("models_used") or {},
            token_usage=TurnUsageSummary.model_validate(_to_plain_dict(build_turn_usage_summary(state_out))),
            final_response=state_out.get("final_response", ""),
        )

    def get_system_health_and_metrics(self) -> dict[str, Any]:
        """Recupera estadísticas del índice Qdrant, territorios activos y métricas del benchmark RAGAS."""
        if self._corpus_stats_cache is None:
            self._corpus_stats_cache = audit_corpus_and_index_stats()

        eval_data: dict[str, Any] = {}
        eval_path = Path(EVALUATION_RESULTS_PATH)
        if eval_path.exists():
            try:
                eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
            except Exception:
                eval_data = {}

        boundaries_data: dict[str, Any] = {}
        b_path = Path(BOUNDARIES_CACHE_PATH)
        if b_path.exists():
            try:
                boundaries_data = json.loads(b_path.read_text(encoding="utf-8"))
            except Exception:
                boundaries_data = {}

        return {
            "indexed_territories": sorted(get_indexed_territories()),
            "corpus_stats": self._corpus_stats_cache,
            "boundaries_cache": boundaries_data,
            "evaluation_benchmark": eval_data,
        }
