"""Esquemas Pydantic v2 y estado tipado del grafo LangGraph (`C0`: 5 nodos, 8 claves raíz)."""

from __future__ import annotations

from typing import Any, Literal, Optional, TypedDict

from pydantic import BaseModel, Field

from src.retrieval.schemas import RetrievedDocument

IntentCategory = Literal[
    "HOSPITALITY_CORE",
    "UNSUPPORTED_PROVINCE",
    "OUT_OF_SCOPE",
]

RouteDecision = Literal[
    "block_out_of_scope",
    "ask_clarification",
    "parallel_retrieve",
]

GraphNodeRoute = Literal[
    "respond_direct",
    "retrieve_context",
]

TerritoryScope = Literal[
    "state_only",
    "territorial",
    "all_territories",
]

SubsectorType = Literal[
    "alojamiento",
    "restauracion",
    "colectividades",
    "ocio",
]


class SessionContextSlots(BaseModel):
    """Memoria de trabajo estructurada (Working Memory Slots) aislada por `session_id`."""

    active_territorio: Optional[str] = None
    active_oficio_coloquial: Optional[str] = None
    active_categoria_aleh: Optional[str] = None
    active_area_funcional_aleh: Optional[str] = None
    pending_clarification_query: Optional[str] = None
    active_condiciones: dict[str, str] = Field(default_factory=dict)


class SessionContext(BaseModel):
    """Contexto de sesión hidratado desde SQLite para un turno del grafo."""

    session_id: str = "stateless-session"
    slots: SessionContextSlots = Field(default_factory=SessionContextSlots)
    history: list[dict[str, str]] = Field(default_factory=list)


class SessionTurnRecord(BaseModel):
    """Registro persistido de un turno conversacional dentro de una sesión."""

    turn_index: int
    timestamp: str
    user_query: str
    effective_query: str
    intent: str
    route_decision: str
    territorio: Optional[str] = None
    oficio_detectado: Optional[str] = None
    categoria_aleh: Optional[str] = None
    area_funcional_aleh: Optional[str] = None
    assistant_summary: str
    final_response: str
    audit_passed: bool = True
    user_feedback: str = "SIN_VOTO"
    feedback_at: Optional[str] = None


class RoutePlan(BaseModel):
    """Plan estructurado único producido por `N1 · route_turn` (sin campos derivables duplicados)."""

    intent: IntentCategory = "OUT_OF_SCOPE"
    route_decision: RouteDecision = "block_out_of_scope"
    scope: TerritoryScope = "state_only"
    territorios: list[str] = Field(default_factory=list)
    raw_provincia_detectada: Optional[str] = None
    effective_query: str = ""
    aspectos: list[str] = Field(default_factory=list)
    requiere_convenio_provincial: bool = False
    requiere_puesto: bool = False
    requiere_tablas: Optional[bool] = None
    subsector: Optional[SubsectorType] = None
    oficio: Optional[str] = None
    categoria_aleh: Optional[str] = None
    area_aleh: Optional[str] = None
    aviso_geo: Optional[str] = None
    direct_reply: Optional[str] = None
    condiciones_activas: dict[str, str] = Field(default_factory=dict)

    @property
    def route(self) -> GraphNodeRoute:
        return "retrieve_context" if self.route_decision == "parallel_retrieve" else "respond_direct"

    @property
    def territorio_label(self) -> Optional[str]:
        if self.scope == "all_territories":
            return "todas_las_provincias"
        if self.territorios:
            return self.territorios[0] if len(self.territorios) == 1 else ",_".join(self.territorios)
        if self.intent == "UNSUPPORTED_PROVINCE":
            return self.raw_provincia_detectada
        return None

    @property
    def requiere_bbdd(self) -> bool:
        if self.route_decision == "parallel_retrieve":
            return True
        if self.route_decision == "ask_clarification" and not self.direct_reply:
            missing_prov = bool(self.requiere_convenio_provincial and not self.territorio_label)
            missing_role = bool(self.requiere_puesto and not self.categoria_aleh)
            return missing_prov or missing_role
        return False


class QueryAnalysisSchema(BaseModel):
    """Contrato LLM del Router (`N1`): 14 campos ortogonales compatibles con Gemini response_schema."""

    intent: IntentCategory = Field(
        description="Clasificación estricta: HOSPITALITY_CORE, UNSUPPORTED_PROVINCE u OUT_OF_SCOPE."
    )
    provincias_detectadas_en_turno_actual: list[str] = Field(
        default_factory=list,
        description=(
            "Provincias o CCAA en minúsculas sin tildes ubicadas en el turno actual; usa ['todas_las_provincias'] "
            "para comparativas abiertas de toda España o [] si no se menciona ubicación."
        ),
    )
    requiere_consulta_normativa_bbdd: bool = Field(
        default=True,
        description="True si existe duda jurídico-laboral que requiera consultar normativa en BBDD; False si no.",
    )
    requiere_convenio_provincial: bool = Field(
        default=True,
        description="True si depende del convenio provincial/autonómico; False si basta ET o VI ALEH estatal.",
    )
    requiere_puesto_o_categoria: bool = Field(
        default=False,
        description="True si responder exige conocer el puesto o categoría profesional del trabajador.",
    )
    requiere_tablas_salariales: Optional[bool] = Field(
        default=None,
        description="True si exige cuantías o niveles de tablas salariales; False si la consulta es conceptual.",
    )
    subsector_establecimiento: Optional[SubsectorType] = Field(
        default=None,
        description="Subsector del establecimiento si se menciona ('alojamiento', 'restauracion', 'colectividades' u 'ocio'); null si es genérico.",
    )
    oficio_coloquial_detectado: Optional[str] = Field(
        default=None,
        description="Oficio mencionado en este turno o heredado de slots si sigue vigente; null si no consta (no adivinar).",
    )
    categoria_profesional_aleh: Optional[str] = Field(
        default=None,
        description="Denominación y Grupo Profesional (I-III) del VI ALEH para el puesto detectado, o null.",
    )
    area_funcional_aleh: Optional[str] = Field(
        default=None,
        description="Área Funcional del VI ALEH (1ª a 6ª) del puesto detectado, o null.",
    )
    consulta_autocontenida_resuelta: str = Field(
        description="Pregunta o petición operativa autocontenida del turno actual integrando contexto previo necesario."
    )
    aspectos_a_resolver: list[str] = Field(
        default_factory=list,
        description="Hasta 5 conceptos normativos concretos necesarios para responder íntegramente este turno.",
    )
    condiciones_activas_actualizadas: Optional[list[str]] = Field(
        default=None,
        description="Lista compacta 'clave: valor' con condiciones vigentes del supuesto; null si no cambian.",
    )
    respuesta_conversacional_directa: Optional[str] = Field(
        default=None,
        description="Respuesta breve solo para aclaraciones meta o peticiones de formato sin cifras ni normas nuevas.",
    )
    aviso_ambiguedad_geografica: Optional[str] = Field(
        default=None,
        description="Nota concisa sin cifras cuando el mensaje actual nombra un topónimo homónimo incompleto; null si no aplica.",
    )


class LegalCitation(BaseModel):
    """Cita normativa verificable empleada en la síntesis jurídica."""

    norma: str = Field(description="Nombre abreviado de la norma citada.")
    capa_normativa: str = Field(description="'convenio_provincial', 'aleh_estatal' o 'estatuto_trabajadores'.")
    articulo_o_tabla: str = Field(description="Artículo, disposición o anexo/tabla exacta.")
    extracto_clave: str = Field(description="Regla o dato nuclear muy breve (máx. ~120 caracteres).")


class DerivedCalculation(BaseModel):
    """Cálculo aritmético trazable a partir de cifras literales del corpus o consulta."""

    concepto: str = Field(description="Nombre breve del concepto calculado.")
    formula_aplicada: str = Field(description="Expresión aritmética pura lista para verificación AST en CPU.")
    operandos_base_del_corpus: list[str] = Field(
        default_factory=list,
        description="Cifras base del corpus, consulta o cálculo previo usadas en la fórmula.",
    )
    resultado_formateado: str = Field(description="Resultado numérico final formateado en español con su unidad.")


class LegalSynthesisSchema(BaseModel):
    """Contrato LLM podado (`N4`): 3 campos esenciales compatibles con Gemini response_schema."""

    citas_normativas: list[LegalCitation] = Field(
        default_factory=list,
        description="Citas normativas esenciales que respaldan la respuesta (máx. 6 citas clave).",
    )
    calculos_derivados: list[DerivedCalculation] = Field(
        default_factory=list,
        description="Cálculos aritméticos aplicados con su fórmula pura y operandos base verificables.",
    )
    respuesta_final_markdown: str = Field(
        description="Respuesta jurídica rigurosa en Markdown citando artículos/tablas oficiales y adaptada al supuesto."
    )


class TerritoryComparisonRow(BaseModel):
    """Fila estructurada verificable de una comparativa interprovincial para síntesis Map-Reduce."""

    territorio: str = Field(description="Clave canónica o nombre del territorio comparado.")
    norma: str = Field(description="Nombre abreviado del convenio o norma aplicada.")
    articulo_o_tabla: str = Field(description="Artículo, disposición o anexo/tabla exacta citada.")
    resumen_regla_o_calculo: str = Field(
        description="Síntesis concisa de la regla, fórmula o cuantía bruta literal de los fragmentos."
    )
    cifras_clave: list[str] = Field(
        default_factory=list,
        description="Cifras literales clave (€, %, días, horas) extraídas del territorio.",
    )
    calculos_derivados: list[DerivedCalculation] = Field(
        default_factory=list,
        description="Cálculos aritméticos trazables realizados para este territorio.",
    )


class BatchComparisonExtractionSchema(BaseModel):
    """Esquema estructurado para fase Map por lotes en comparativas interprovinciales."""

    filas: list[TerritoryComparisonRow] = Field(
        default_factory=list,
        description="Lista de filas comparativas verificadas, una por cada territorio del lote.",
    )


class MassiveComparisonSummarySchema(BaseModel):
    """Esquema estructurado para fase Reduce analítica sobre comparativas interprovinciales."""

    resumen_analitico_markdown: str = Field(
        description="Síntesis ejecutiva concisa en Markdown basada exclusivamente en las filas comparadas."
    )


class AuditReport(BaseModel):
    """Resultado determinista del Guardrail de Salida (`N5 · audit_output`)."""

    passed: bool = Field(description="True si supera todas las validaciones de citas y fidelidad numérica.")
    has_explicit_citations: bool = Field(description="True si incluye referencias normativas explícitas.")
    verified_numbers: list[str] = Field(default_factory=list)
    derived_numbers: list[str] = Field(default_factory=list)
    unverified_numbers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    retry_scheduled: bool = Field(
        default=False,
        description="True únicamente cuando N5 programa el único reintento hacia N4.",
    )


class StepUsageRecord(BaseModel):
    """Telemetría exacta de consumo de tokens y llamadas API para un paso del turno."""

    step: str
    provider: str = "gemini_llm"
    model: str = ""
    status: str = "ok"
    input_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    api_calls: int = 0
    cache_hit: bool = False
    chars: int = 0
    search_units: int = 0
    docs_reranked: int = 0
    latency_ms: float = 0.0
    attempt: int = 1
    error_detail: str = ""


class TurnTelemetry(BaseModel):
    """Telemetría unificada del turno (sustituye contadores y mapas sueltos en el estado)."""

    node_timings_ms: dict[str, float] = Field(default_factory=dict)
    models_used: dict[str, str] = Field(default_factory=dict)
    usage_events: list[dict[str, Any]] = Field(default_factory=list)
    retrieval_hop: int = 0
    audit_retries: int = 0


class TurnUsageSummary(BaseModel):
    """Resumen agregado de tokens y llamadas API de un turno completo."""

    input_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    embedding_calls: int = 0
    embedding_cache_hits: int = 0
    cohere_calls: int = 0
    cohere_search_units: int = 0
    llm_calls: int = 0
    llm_failovers: int = 0
    error_counts: dict[str, int] = Field(default_factory=dict)
    steps: list[StepUsageRecord] = Field(default_factory=list)


def _extract_usage_events(source: Any) -> list[Any]:
    """Extrae `usage_events` desde `TurnTelemetry`, `LegalGraphState` o un dict legado."""
    if source is None:
        return []
    if isinstance(source, TurnTelemetry):
        return list(source.usage_events or [])
    if isinstance(source, dict):
        if "telemetry" in source and source["telemetry"] is not None:
            tel = source["telemetry"]
            if isinstance(tel, TurnTelemetry):
                return list(tel.usage_events or [])
            if isinstance(tel, dict):
                return list(tel.get("usage_events") or [])
            if hasattr(tel, "usage_events"):
                return list(getattr(tel, "usage_events") or [])
        return list(source.get("usage_events") or [])
    if hasattr(source, "usage_events"):
        return list(getattr(source, "usage_events") or [])
    return []


def build_turn_usage_summary(state: Any) -> TurnUsageSummary:
    """Agrega la lista `usage_events` de un turno en un `TurnUsageSummary` determinista."""
    raw_events = _extract_usage_events(state)
    steps: list[StepUsageRecord] = []
    summary = TurnUsageSummary()

    for raw in raw_events:
        if isinstance(raw, StepUsageRecord):
            rec = raw
        elif isinstance(raw, dict):
            try:
                rec = StepUsageRecord.model_validate(raw)
            except Exception:
                continue
        else:
            continue

        steps.append(rec)
        summary.input_tokens += max(0, int(rec.input_tokens or 0))
        summary.output_tokens += max(0, int(rec.output_tokens or 0))
        summary.thoughts_tokens += max(0, int(rec.thoughts_tokens or 0))
        summary.cached_tokens += max(0, int(rec.cached_tokens or 0))
        ev_total = int(rec.total_tokens or 0)
        if ev_total <= 0:
            ev_total = (
                max(0, int(rec.input_tokens or 0))
                + max(0, int(rec.output_tokens or 0))
                + max(0, int(rec.thoughts_tokens or 0))
            )
        summary.total_tokens += max(0, ev_total)

        if rec.provider == "gemini_llm":
            summary.llm_calls += max(0, int(rec.api_calls or 0))
            if rec.status != "ok":
                summary.llm_failovers += 1
            if rec.status == "failed_429":
                summary.error_counts["429"] = summary.error_counts.get("429", 0) + 1
            elif rec.status == "failed_503_504":
                summary.error_counts["503_504"] = summary.error_counts.get("503_504", 0) + 1
            elif rec.status == "failed_404":
                summary.error_counts["404"] = summary.error_counts.get("404", 0) + 1
            elif rec.status == "failed_truncated":
                summary.error_counts["truncated"] = summary.error_counts.get("truncated", 0) + 1
        elif rec.provider == "gemini_embedding":
            summary.embedding_calls += max(0, int(rec.api_calls or 0))
            if rec.cache_hit or rec.status == "cache_hit":
                summary.embedding_cache_hits += 1
        elif rec.provider == "cohere_rerank":
            summary.cohere_calls += max(0, int(rec.api_calls or 0))
            summary.cohere_search_units += max(0, int(rec.search_units or 0))

    summary.steps = steps
    return summary


class LegalGraphState(TypedDict, total=False):
    """Estado compacto de la máquina de estados en LangGraph (exactamente 8 claves raíz)."""

    query: str
    session: SessionContext
    plan: RoutePlan
    docs: list[RetrievedDocument]
    synthesis: Optional[LegalSynthesisSchema]
    audit: Optional[AuditReport]
    final_response: str
    telemetry: TurnTelemetry
