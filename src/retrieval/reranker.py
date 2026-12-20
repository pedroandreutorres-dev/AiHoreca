"""Reranking neuronal (Cohere) y selección estratificada por cuotas territoriales y capas normativas."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import os
import re
import time
import unicodedata
from typing import Any, Callable, Optional
import cohere

from src.config import (
    COHERE_RERANK_MODEL,
    MASSIVE_COMPARISON_BATCH_THRESHOLD,
    QUOTA_ALEH_CHUNKS,
    QUOTA_ESTATUTO_CHUNKS,
    QUOTA_PROVINCIAL_ARTICLES,
    QUOTA_PROVINCIAL_TABLES,
    RETRIEVAL_FINAL_TOP_K,
)
from src.domain.dates import MULTILINGUAL_MONTH_PATTERN
from src.domain.territories import CANONICAL_TERRITORY_MAP, get_parent_community
from src.retrieval import table_classifier as tc
from src.retrieval.schemas import RetrievedDocument

logger = logging.getLogger(__name__)

_EXTRA_PAY_TABLE_ROW_RE = re.compile(
    r"(?i)\|[^\n]*(?:gratificaci[óo]n(?:es)?\s+extraordinaria|paga(?:s)?\s+extraordinaria)[^\n]*\|"
)
_HOURS_EXTRA_TBL_RE = re.compile(r"(?i)\bhoras?\s+extras?\b")
_SPECIAL_REGIME_RE = re.compile(
    r"(?i)\b(?:sin\s+experiencia|plan\s+de\s+etapas|r[ée]gimen\s+transitorio|en\s+formaci[óo]n|menor(?:es)?\s+de\s+18)\b"
)
_ESTAB_CLS_RE = re.compile(
    r"(?i)\b(?:categor[íi]as?|clasificaci[óo]n|descripci[óo]n|grupos?)\s+de\s+(?:los\s+)?(?:establecimientos|empresas)\b"
)
_REVISION_FILE_RE = re.compile(r"(?i)(?:_tablas|_revision|_modificacion|_paritaria)")


@dataclass
class _SelectionState:
    store: Any
    query: str
    effective_rerank_query: str
    clean_intent_q: str
    explicit_years: list[int]
    is_remuneration_query: bool
    include_seniority_tables: bool
    needs_tables: bool
    is_massive_comp: bool
    effective_table_quota: int
    total_budget: int
    active_budget: int
    role_stems: list[str]
    area_pattern: Optional[re.Pattern]
    target_subsector: Optional[str]
    target_tier: Optional[tuple[str, int]]
    aspectos_a_resolver: Optional[list[str]]
    chunk_territories: dict[str, set[str]]
    candidates: list[RetrievedDocument]
    qdrant_rank_by_id: dict[str, int] = field(default_factory=dict)
    selected: list[RetrievedDocument] = field(default_factory=list)
    selected_ids: set[str] = field(default_factory=set)
    stale_euro_ids: set[str] = field(default_factory=set)


def _deduplicate_candidates_with_territories(
    candidates: list[RetrievedDocument],
) -> tuple[list[RetrievedDocument], dict[str, set[str]]]:
    chunk_territories: dict[str, set[str]] = {}
    unique_candidates: list[RetrievedDocument] = []
    seen_ids: set[str] = set()
    for doc in candidates:
        if doc.matched_territorio:
            chunk_territories.setdefault(doc.chunk_id, set()).add(doc.matched_territorio.lower().strip())
        if doc.chunk_id not in seen_ids:
            unique_candidates.append(doc)
            seen_ids.add(doc.chunk_id)
    return unique_candidates, chunk_territories


def _doc_fallback_rank_score(doc: RetrievedDocument) -> float:
    """Devuelve la puntuación neuronal si existe o, en su defecto, el score RRF híbrido original."""
    return float(doc.rerank_score) if doc.rerank_score is not None else float(doc.score or 0.0)


def _pretrim_candidates_for_massive_rerank(
    unique_candidates: list[RetrievedDocument],
    chunk_territories: dict[str, set[str]],
    norm_territorios: list[str],
    needs_tables: bool,
) -> list[RetrievedDocument]:
    """Acota candidatos redundantes por territorio en comparativas masivas (>6) antes de Cohere sin perder cobertura."""
    kept: list[RetrievedDocument] = []
    seen_ids: set[str] = set()

    state_count = 0
    for doc in unique_candidates:
        if doc.capa_normativa in ("estatuto_trabajadores", "aleh_estatal"):
            if doc.chunk_id not in seen_ids:
                kept.append(doc)
                seen_ids.add(doc.chunk_id)
                state_count += 1
                if state_count >= 8:
                    break

    for terr_key in norm_territorios:
        tbl_count = 0
        art_count = 0
        for doc in unique_candidates:
            if doc.capa_normativa != "convenio_provincial":
                continue
            tagged = chunk_territories.get(doc.chunk_id, set())
            if tagged:
                belongs = terr_key in tagged
            else:
                doc_t = (doc.territorio or "").lower().strip()
                parent_comm = get_parent_community(terr_key)
                belongs = doc_t == terr_key or bool(parent_comm and doc_t == parent_comm)
            if not belongs:
                continue

            if doc.tipo_contenido == "tabla_salarial":
                if not needs_tables or tbl_count >= 3:
                    continue
                tbl_count += 1
            else:
                if art_count >= 3:
                    continue
                art_count += 1

            if doc.chunk_id not in seen_ids:
                kept.append(doc)
                seen_ids.add(doc.chunk_id)
            if (not needs_tables or tbl_count >= 3) and art_count >= 3:
                break

    return kept


def _will_use_cohere(store: Any, use_cohere_rerank: bool) -> bool:
    fn = getattr(store, "will_use_cohere", None)
    if callable(fn):
        return bool(fn(use_cohere_rerank))
    return bool(use_cohere_rerank and os.getenv("COHERE_API_KEY", "").strip() and not os.getenv("COHERE_API_KEY", "").strip().startswith("..."))


def _run_cohere_rerank(
    store: Any,
    unique_candidates: list[RetrievedDocument],
    effective_rerank_query: str,
    use_cohere_rerank: bool,
    usage_out: Optional[list[dict[str, Any]]],
    cohere_batch_size: int = 100,
) -> list[RetrievedDocument]:
    if not _will_use_cohere(store, use_cohere_rerank):
        return sorted(unique_candidates, key=_doc_fallback_rank_score, reverse=True)

    doc_batches = [
        unique_candidates[i : i + cohere_batch_size]
        for i in range(0, len(unique_candidates), cohere_batch_size)
    ]
    reranked_all: list[RetrievedDocument] = []
    t_rerank = time.perf_counter()
    try:
        co_client = cohere.ClientV2(
            api_key=os.getenv("COHERE_API_KEY", "").strip(),
            timeout=15.0,
        )
        for batch_idx, batch_docs in enumerate(doc_batches, start=1):
            t_batch = time.perf_counter()
            rerank_resp = co_client.rerank(
                model=COHERE_RERANK_MODEL,
                query=effective_rerank_query,
                documents=[c.text for c in batch_docs],
                top_n=len(batch_docs),
            )
            elapsed_rerank_ms = round((time.perf_counter() - t_batch) * 1000, 1)
            meta = getattr(rerank_resp, "meta", None)
            billed = getattr(meta, "billed_units", None)
            search_units = int(getattr(billed, "search_units", None) or 1)
            if usage_out is not None:
                usage_out.append(
                    {
                        "step": "rerank_cohere" if len(doc_batches) == 1 else f"rerank_cohere_batch_{batch_idx}",
                        "provider": "cohere_rerank",
                        "model": COHERE_RERANK_MODEL,
                        "status": "ok",
                        "api_calls": 1,
                        "search_units": search_units,
                        "docs_reranked": len(batch_docs),
                        "latency_ms": elapsed_rerank_ms,
                    }
                )
            for item in rerank_resp.results:
                doc = batch_docs[item.index].model_copy()
                doc.rerank_score = float(item.relevance_score)
                reranked_all.append(doc)
        reranked_all.sort(key=_doc_fallback_rank_score, reverse=True)
        return reranked_all
    except Exception as exc:
        elapsed_rerank_ms = round((time.perf_counter() - t_rerank) * 1000, 1)
        if usage_out is not None:
            usage_out.append(
                {
                    "step": "rerank_cohere",
                    "provider": "cohere_rerank",
                    "model": COHERE_RERANK_MODEL,
                    "status": "failed_other",
                    "api_calls": 1,
                    "search_units": 0,
                    "docs_reranked": len(unique_candidates),
                    "latency_ms": elapsed_rerank_ms,
                    "error_detail": str(exc)[:180],
                }
            )
        logger.warning(
            "Aviso: fallo o clave ausente en Cohere Rerank (%s). Usando ordenación RRF híbrida.",
            exc,
        )
        reranked_ids = {d.chunk_id for d in reranked_all}
        combined = reranked_all + [d for d in unique_candidates if d.chunk_id not in reranked_ids]
        return sorted(combined, key=_doc_fallback_rank_score, reverse=True)


def _select_state_only_documents(
    candidates: list[RetrievedDocument],
    final_top_k: int,
) -> list[RetrievedDocument]:
    state_selected: list[RetrievedDocument] = []
    state_seen_ids: set[str] = set()
    seen_aleh_bases: set[str] = set()
    for doc in candidates:
        if doc.capa_normativa == "estatuto_trabajadores" and doc.chunk_id not in state_seen_ids:
            state_selected.append(doc)
            state_seen_ids.add(doc.chunk_id)
            if len(state_selected) >= min(QUOTA_ESTATUTO_CHUNKS, final_top_k):
                break
    aleh_picked = 0
    for doc in candidates:
        if len(state_selected) >= final_top_k:
            break
        if doc.capa_normativa == "aleh_estatal" and doc.chunk_id not in state_seen_ids:
            if aleh_picked >= 1 and doc.rerank_score is not None and doc.rerank_score < 0.15:
                continue
            base_art = re.sub(r"\s*\(Parte\s+\d+/\d+\)$", "", doc.articulo).strip()
            if base_art not in seen_aleh_bases:
                state_selected.append(doc)
                state_seen_ids.add(doc.chunk_id)
                seen_aleh_bases.add(base_art)
                aleh_picked += 1
    for doc in candidates:
        if len(state_selected) >= final_top_k:
            break
        if doc.chunk_id not in state_seen_ids and (
            doc.rerank_score is None or doc.rerank_score >= 0.15
        ):
            state_selected.append(doc)
            state_seen_ids.add(doc.chunk_id)
    state_selected.sort(key=lambda d: d.rerank_score or 0.0, reverse=True)
    return state_selected


def _compute_selection_budgets(
    norm_territorios: list[str],
    final_top_k: int,
    needs_tables: bool,
) -> tuple[bool, int, int]:
    is_massive_comp = len(norm_territorios) > MASSIVE_COMPARISON_BATCH_THRESHOLD
    effective_table_quota = (
        (2 if needs_tables else 0) if is_massive_comp else (QUOTA_PROVINCIAL_TABLES if needs_tables else 0)
    )
    if len(norm_territorios) == 1:
        total_budget = (
            final_top_k
            if needs_tables
            else min(final_top_k, QUOTA_PROVINCIAL_ARTICLES + 1 + QUOTA_ESTATUTO_CHUNKS)
        )
    elif is_massive_comp:
        compact_art_quota = 2
        per_terr_cap = compact_art_quota + effective_table_quota
        total_budget = len(norm_territorios) * per_terr_cap + QUOTA_ALEH_CHUNKS + QUOTA_ESTATUTO_CHUNKS
    else:
        per_terr_table_quota = QUOTA_PROVINCIAL_TABLES if needs_tables else 0
        per_terr_quota = QUOTA_PROVINCIAL_ARTICLES + per_terr_table_quota
        total_budget = min(
            24,
            max(
                final_top_k if needs_tables else (len(norm_territorios) * per_terr_quota + 3),
                len(norm_territorios) * per_terr_quota + QUOTA_ALEH_CHUNKS + QUOTA_ESTATUTO_CHUNKS,
            ),
        )
    return is_massive_comp, effective_table_quota, total_budget


def _pick_documents(
    ctx: _SelectionState,
    predicate: Callable[[RetrievedDocument], bool],
    limit: int,
    pool: Optional[list[RetrievedDocument]] = None,
) -> None:
    count = 0
    source_docs = pool if pool is not None else ctx.candidates
    for doc in source_docs:
        if count >= limit or len(ctx.selected) >= ctx.active_budget:
            break
        if doc.chunk_id not in ctx.selected_ids and predicate(doc):
            ctx.selected.append(doc)
            ctx.selected_ids.add(doc.chunk_id)
            count += 1


def _belongs_to_territory(ctx: _SelectionState, doc: RetrievedDocument, terr_key: str) -> bool:
    if doc.capa_normativa != "convenio_provincial":
        return False
    tagged = ctx.chunk_territories.get(doc.chunk_id, set())
    if tagged:
        return terr_key in tagged
    doc_t = (doc.territorio or "").lower().strip()
    if doc_t == terr_key:
        return True
    parent_comm = get_parent_community(terr_key)
    return bool(parent_comm and doc_t == parent_comm)


def _is_normative_text(doc: RetrievedDocument) -> bool:
    return doc.tipo_contenido in ("articulo", "anexo_o_disposicion")


def _strip_accents_lower(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


_GRAMMATICAL_CONNECTORS: frozenset[str] = frozenset(
    {
        "a", "al", "con", "de", "del", "e", "el", "en", "la", "las", "lo", "los",
        "o", "para", "por", "sin", "sobre", "su", "sus", "u", "un", "una", "unas",
        "uno", "unos", "y",
    }
)

_PURE_GRAMMATICAL_WORDS: frozenset[str] = _GRAMMATICAL_CONNECTORS | frozenset(
    {
        # Pronombres, determinantes, demostrativos, posesivos, indefinidos, interrogativos y cuantificadores
        "algo", "algun", "alguna", "algunas", "alguno", "algunos", "ambas", "ambos",
        "aquel", "aquella", "aquellas", "aquello", "aquellos", "aqui", "asi", "aun",
        "aunque", "bajo", "cada", "casi", "como", "contra", "cual", "cuales", "cuando",
        "cuanta", "cuantas", "cuanto", "cuantos", "desde", "donde", "dos", "durante",
        "ella", "ellas", "ello", "ellos", "entre", "esa", "esas", "ese", "eso", "esos",
        "esta", "estas", "este", "esto", "estos", "hacia", "hasta", "le", "les", "mas",
        "me", "mi", "mia", "mias", "mio", "mios", "mis", "misma", "mismas", "mismo",
        "mismos", "mucha", "muchas", "mucho", "muchos", "muy", "nada", "nadie", "ni",
        "ningun", "ninguna", "ninguno", "no", "nos", "nuestra", "nuestras", "nuestro",
        "nuestros", "os", "otra", "otras", "otro", "otros", "pero", "poca", "pocas",
        "poco", "pocos", "porque", "pues", "que", "quien", "quienes", "se", "segun",
        "segundo", "si", "sino", "solo", "tal", "tales", "tambien", "tampoco", "tan",
        "tanta", "tantas", "tanto", "tantos", "te", "ti", "toda", "todas", "todo",
        "todos", "tras", "tu", "tus", "tuya", "tuyas", "tuyo", "tuyos", "usted",
        "ustedes", "varias", "varios", "vosotros", "ya", "yo",
        # Verbos copulativos, auxiliares, modales y de formulación genérica de consulta
        "abona", "abonan", "abonar", "abono", "afecta", "afectan", "aplica", "aplican",
        "aplicar", "aprobada", "aprobadas", "aprobado", "aprobados", "cobra", "cobran",
        "cobrar", "cobro", "computa", "computan", "computo", "consiste", "consulta",
        "consultar", "contempla", "corresponde", "corresponden", "corresponder",
        "correspondiente", "cumple", "cumplir", "dame", "dar", "debe", "deben", "deber",
        "decir", "dice", "dime", "disfruta", "disfrutan", "disfrutar", "disfrutada",
        "disfrutadas", "disfrutado", "disfrutados", "era", "eran", "eres", "es", "esta",
        "estaba", "establece", "establecen", "estan", "estar", "estoy", "existe",
        "existen", "explica", "explicar", "forma", "fue", "fueron", "funciona", "ha",
        "haber", "habia", "hace", "hacen", "hacer", "han", "hay", "he", "incluir",
        "incluye", "incluyendo", "incorpora", "indica", "indicar", "obtener", "pagan",
        "pagar", "poder", "preve", "puede", "pueden", "puedo", "querer", "quiero",
        "recoge", "regula", "regular", "retribuye", "retribuyen", "saber", "sea",
        "sean", "ser", "sera", "siendo", "son", "soy", "tener", "tengo", "tenia",
        "teniendo", "tiene", "tienen", "ver",
    }
)

_QUERY_LEXICAL_STOPWORDS: frozenset[str] = _PURE_GRAMMATICAL_WORDS | frozenset(
    {
        # Términos de envoltorio genérico presentes de forma uniforme en el dominio laboral/hostelero
        "acuerdo", "actual", "actuales", "actualizada", "actualizado", "adicional",
        "adicionales", "ambito", "anexo", "anexos", "ano", "anos", "anual", "anuales",
        "aplicable", "aplicables", "articulo", "articulos", "base", "calificacion",
        "caso", "casos", "categoria", "categorias", "centro", "comparar", "comparativa",
        "complemento", "complementos", "concreto", "condicion", "condiciones",
        "convenio", "convenios", "criterio", "criterios", "cuantia", "cuantias",
        "derecho", "derechos", "dia", "diaria", "diario", "dias", "disposicion",
        "distincion", "economica", "economicas", "economico", "economicos", "empresa",
        "empresas", "establecimiento", "establecimientos", "estatal", "estatuto",
        "estrella", "estrellas", "extra", "extraordinaria", "extraordinarias",
        "extraordinario", "extraordinarios", "extras", "fecha", "franja", "franjas",
        "garantizada", "garantizado", "garantizados", "general", "grupo", "grupos",
        "hora", "horaria", "horarias", "horario", "horarios", "horas", "hosteleria",
        "hotel", "hoteles", "importe", "importes", "incremento", "incrementos",
        "informacion", "laboral", "laborales", "maxima", "maximo", "medida", "medidas",
        "mensual", "mensuales", "mes", "meses", "minima", "minimo", "nivel", "niveles",
        "norma", "normal", "normales", "normativa", "numero", "paga", "pagas",
        "persona", "personas", "plan", "plus", "porcentaje", "porcentajes",
        "profesional", "profesionales", "provincia", "provincial", "publicada",
        "publicadas", "publicado", "puesto", "puestos", "recargo", "recargos",
        "restaurante", "restaurantes", "retribucion", "retribuciones", "retributiva",
        "retributivas", "retributivo", "retributivos", "salarial", "salariales",
        "salario", "salarios", "sector", "semana", "semanal", "semanales", "semanas",
        "semestre", "servicio", "servicios", "sueldo", "sueldos", "tabla", "tablas",
        "tenedor", "tenedores", "texto", "tiempo", "tipo", "trabaja", "trabajado",
        "trabajados", "trabajador", "trabajadora", "trabajadores", "trabajo",
        "ultraactividad", "valor", "vigente", "vigentes",
    }
)

_LEXICAL_SKIP_HEADER_RE = re.compile(
    r"(?i)\b(?:preambulo|encabezado|indice|ambito|comision\s+paritaria|inaplicacion)\b"
)
_LEXICAL_AMOUNT_RE = re.compile(
    r"(?i)(?:\b\d{1,3}(?:\.\d{3})*,\d{2}\b|\b\d+(?:[.,]\d+)?\s*(?:%|€|euros?|dias?|dies|egun\w*|horas?|hores|ordu\w*|minutos?|mes(?:es|os)?|anos?|anys?)\b)"
)

_TERRITORY_ALIASES_NORM: dict[str, tuple[str, ...]] = {}
for _alias_raw, _canon_raw in CANONICAL_TERRITORY_MAP.items():
    _al_norm = _strip_accents_lower(_alias_raw)
    if len(_al_norm) >= 3:
        _TERRITORY_ALIASES_NORM.setdefault(_canon_raw, []).append(_al_norm)  # type: ignore[arg-type]
_TERRITORY_ALIASES_NORM = {
    k: tuple(sorted(set(vals), key=len, reverse=True))
    for k, vals in _TERRITORY_ALIASES_NORM.items()
}


def _strip_active_territory_aliases(text_norm: str, territorios: list[str]) -> str:
    """Elimina menciones exactas de topónimos y municipios del territorio activo antes de extraer features."""
    out = text_norm
    for terr in territorios:
        for alias in _TERRITORY_ALIASES_NORM.get((terr or "").lower().strip(), ()):
            out = re.sub(rf"\b{re.escape(alias)}\b", " ", out)
    return out


def _lexical_stem(token: str) -> str:
    """Normalización morfológica puramente gramatical (español y lenguas cooficiales)."""
    w = _strip_accents_lower(token).strip()
    if len(w) <= 3:
        return w
    if w.endswith(("ciones", "siones")) and len(w) >= 7:
        return w[:-4] + "o"
    if w.endswith(("cion", "sion")) and len(w) >= 6:
        return w[:-2] + "o"
    if w.endswith("idades") and len(w) >= 12:
        return w[:-6]
    if w.endswith("idad") and len(w) >= 10:
        return w[:-4]
    if w.endswith("es") and len(w) >= 6 and not w.endswith(("ies", "ues")):
        w = w[:-2]
    elif w.endswith("s") and len(w) >= 5:
        w = w[:-1]
    if len(w) >= 6 and w[-1] in ("o", "a", "e") and w[-2] not in ("i", "u"):
        w = w[:-1]
    return w


_NON_AUX_PILLAR_WORDS: frozenset[str] = frozenset(
    {
        "jornada", "jornadas", "xornada", "descanso", "descansos",
        "vacacion", "vacaciones", "vacacions", "denuncia", "prorroga",
        "vigencia", "vixencia", "capital",
    }
)
_AUX_HEAD_WORDS: frozenset[str] = frozenset(
    {
        "plus", "pluses", "plusos", "complemento", "complementos", "bolsa",
        "paga", "pagas", "premio", "premios", "ayuda", "ayudas",
        "servicio", "servicios", "servizos", "serveis", "salario", "garantia",
    }
)
_GENERIC_CORE_BIGRAMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("salario", "base"), ("salario", "mensual"), ("salario", "anual"),
        ("base", "mensual"), ("base", "anual"), ("pagas", "extraordinarias"),
        ("paga", "extraordinaria"), ("pagas", "anuales"), ("horas", "extraordinarias"),
        ("hora", "extraordinaria"), ("horas", "extras"), ("jornada", "anual"),
        ("jornada", "laboral"), ("jornada", "maxima"), ("jornada", "ordinaria"),
        ("descanso", "semanal"), ("nivel", "salarial"), ("nivel", "retributivo"),
        ("nivel", "profesional"), ("grupo", "profesional"),
    }
)


def extract_auxiliary_query_matchers(
    clean_intent_q: str,
    territorios: list[str],
    role_stems: list[str],
    aspectos_a_resolver: Optional[list[str]] = None,
) -> tuple[re.Pattern[str], ...]:
    """Construye matchers dinámicos sin catálogo cerrado para conceptos retributivos auxiliares."""
    raw_src = " ".join([clean_intent_q or ""] + list(aspectos_a_resolver or []))
    acronyms = set(re.findall(r"\b[A-Z]{3,}\b", raw_src))
    cleaned = _strip_active_territory_aliases(_strip_accents_lower(raw_src), territorios)
    cleaned = re.sub(
        rf"\b(?:\d{{1,2}}\s*(?:de\s+|d['’]\s*)?)?(?:{MULTILINGUAL_MONTH_PATTERN})\s*(?:de(?:l)?\s*)?20\d{{2}}\b",
        " ",
        cleaned,
    )
    excluded: set[str] = set()
    for terr in territorios:
        excluded.update(re.findall(r"[a-z0-9]+", _strip_accents_lower(terr)))
    for stem in role_stems:
        clean_stem = _strip_accents_lower(stem)
        if len(clean_stem) >= 3:
            excluded.add(clean_stem)

    def _is_excluded(tok_n: str) -> bool:
        if re.fullmatch(r"20\d{2}", tok_n) or tok_n in excluded:
            return True
        return any(len(es) >= 3 and tok_n.startswith(es) for es in excluded)

    tokens = [
        (tok.upper() if tok.upper() in acronyms else tok, tok)
        for tok in re.findall(r"[a-z]+|\d+", cleaned)
    ]
    patterns: list[re.Pattern[str]] = []
    seen_pats: set[str] = set()

    def _add_pattern(pat: str) -> None:
        if pat not in seen_pats:
            seen_pats.add(pat)
            patterns.append(re.compile(pat, flags=re.IGNORECASE))

    n_tok = len(tokens)
    for idx in range(n_tok - 1):
        _r1, n1 = tokens[idx]
        if n1 in _PURE_GRAMMATICAL_WORDS or _is_excluded(n1) or len(n1) < 3:
            continue
        next_idx = idx + 1
        if next_idx < n_tok - 1 and tokens[next_idx][1] in _GRAMMATICAL_CONNECTORS:
            next_idx += 1
        _r2, n2 = tokens[next_idx]
        if n2 in _PURE_GRAMMATICAL_WORDS or _is_excluded(n2) or len(n2) < 3:
            continue
        if (n1, n2) in _GENERIC_CORE_BIGRAMS:
            continue
        if n1 in _QUERY_LEXICAL_STOPWORDS and n2 in _QUERY_LEXICAL_STOPWORDS and n1 not in _AUX_HEAD_WORDS:
            continue
        s1, s2 = _lexical_stem(n1), _lexical_stem(n2)
        if len(s1) >= 3 and len(s2) >= 3 and s1 != s2:
            _add_pattern(
                rf"\b{re.escape(s1)}[a-z]*(?:\s+(?:de|del|la|el|los|las|por|en|a|al))?\s+{re.escape(s2)}"
            )

    for raw_t, tok_n in tokens:
        is_acronym = raw_t.isupper() and len(raw_t) >= 3
        if (
            (not is_acronym and len(tok_n) < 4)
            or tok_n in _QUERY_LEXICAL_STOPWORDS
            or tok_n in _NON_AUX_PILLAR_WORDS
            or _is_excluded(tok_n)
        ):
            continue
        stem = tok_n if is_acronym else _lexical_stem(tok_n)
        if len(stem) >= 3:
            _add_pattern(rf"\b{re.escape(stem)}")

    return tuple(patterns)


def count_query_auxiliary_concept_matches(
    doc: RetrievedDocument,
    matchers: tuple[re.Pattern[str], ...],
) -> int:
    """Cuenta dinámicamente cuántos conceptos retributivos consultados cubre el cuerpo o título propio de la tabla."""
    if not matchers:
        return 0
    body = (doc.text or "").split("\n\n", 1)[-1]
    surface_norm = _strip_accents_lower(f"{doc.articulo or ''}\n{body}")
    return sum(1 for rx in matchers if rx.search(surface_norm))


def doc_matches_query_auxiliary_concepts(
    doc: RetrievedDocument,
    matchers: tuple[re.Pattern[str], ...],
) -> bool:
    """Comprueba dinámicamente si una tabla auxiliar cubre términos informativos consultados."""
    return count_query_auxiliary_concept_matches(doc, matchers) > 0


_GENERIC_WRAPPER_BIGRAMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("salario", "base"), ("salario", "mensual"), ("salario", "anual"),
        ("base", "mensual"), ("base", "anual"), ("convenio", "colectivo"),
        ("convenio", "provincial"), ("tabla", "salarial"), ("tablas", "salariales"),
        ("nivel", "salarial"), ("nivel", "retributivo"), ("nivel", "profesional"),
        ("grupo", "profesional"), ("categoria", "profesional"), ("area", "funcional"),
    }
)
_SPLIT_PART_SUFFIX_RE = re.compile(r"\s*\(Parte\s+\d+/\d+\)\s*$")
_ART_HEADING_PREFIX_RE = re.compile(r"^art(?:[ií]culo|igo|icle|\.)?\s*\d+[º°ª.\-\s]*(?:bis|ter)?[.\-\s]*")


def _article_companion_pickup(
    ctx: _SelectionState,
    terr_cands: list[RetrievedDocument],
    picked_doc: RetrievedDocument,
    matched_rx: Optional[re.Pattern[str]],
) -> None:
    """Completa un artículo con su parte hermana cuantitativa, revisión reciente o anexo referido."""
    if _SPLIT_PART_SUFFIX_RE.search(picked_doc.articulo or ""):
        base_part = _SPLIT_PART_SUFFIX_RE.sub("", picked_doc.articulo or "").strip()
        picked_has_amounts = bool(_LEXICAL_AMOUNT_RE.search(picked_doc.text or ""))
        if base_part and (not picked_has_amounts or matched_rx is not None):
            _pick_documents(
                ctx,
                lambda d, bp=base_part, r=matched_rx: _is_normative_text(d)
                and _SPLIT_PART_SUFFIX_RE.sub("", d.articulo or "").strip() == bp
                and bool(_LEXICAL_AMOUNT_RE.search(d.text or ""))
                and (r is None or bool(r.search(_strip_accents_lower(d.text or "")))),
                1,
                terr_cands,
            )
    if matched_rx is not None and not _REVISION_FILE_RE.search(picked_doc.source_file or ""):
        _pick_newest_matching(
            ctx,
            terr_cands,
            lambda d, r=matched_rx: _is_normative_text(d)
            and bool(_REVISION_FILE_RE.search(d.source_file or ""))
            and not re.match(r"(?i)^pre[áa]mbulo\b", (d.articulo or "").strip())
            and (
                bool(re.match(r"(?i)^art", (d.articulo or "").strip()))
                or bool(re.search(r"(?i)\b\d{1,3}(?:\.\d{3})*,\d{2}\b|\b\d+(?:[.,]\d+)?\s*(?:€|euros?)", d.text))
            )
            and bool(r.search(_strip_accents_lower(f"{d.titulo_o_capitulo or ''} {d.articulo or ''} {d.text or ''}"))),
        )
    if picked_doc.tipo_contenido == "articulo" and re.search(r"(?i)\banex[oa]s?\b", picked_doc.text or ""):
        base_pat = matched_rx.pattern if matched_rx is not None else r"."
        _pick_newest_matching(
            ctx,
            terr_cands,
            lambda d, pat=base_pat: d.tipo_contenido == "anexo_o_disposicion"
            and not re.match(r"(?i)^art[íi]culo\b", (d.articulo or "").strip())
            and not tc.is_classification_level_table(d, ctx.include_seniority_tables)
            and bool(re.search(pat, _strip_accents_lower(f"{d.titulo_o_capitulo or ''} {d.articulo or ''} {d.text or ''}"))),
        )


def _extract_lexical_article_features(
    ctx: _SelectionState,
    terr_key: str,
    corpus_views: list[tuple[RetrievedDocument, str, str]],
) -> list[tuple[re.Pattern[str], float, int, str]]:
    """Extrae bigramas y unigramas discriminativos ES/CA/GL/EU con pesos BM25/IDF sobre consulta y aspectos."""
    excluded_tokens: set[str] = set(re.findall(r"[a-z0-9]+", _strip_accents_lower(terr_key)))
    for stem in ctx.role_stems:
        clean_stem = _strip_accents_lower(stem)
        if len(clean_stem) >= 3:
            excluded_tokens.add(clean_stem)

    def _is_excluded_tok(tok_norm: str) -> bool:
        if re.fullmatch(r"20\d{2}", tok_norm) or tok_norm in excluded_tokens:
            return True
        return any(len(s) >= 4 and tok_norm.startswith(s) for s in excluded_tokens)

    raw_source = " ".join([ctx.clean_intent_q or ""] + list(ctx.aspectos_a_resolver or []))
    acronyms = set(re.findall(r"\b[A-Z]{3,}\b", raw_source))
    cleaned_norm_source = _strip_active_territory_aliases(_strip_accents_lower(raw_source), [terr_key])
    cleaned_norm_source = re.sub(
        rf"\b(?:\d{{1,2}}\s*(?:de\s+|d['’]\s*)?)?(?:{MULTILINGUAL_MONTH_PATTERN})\s*(?:de(?:l)?\s*)?20\d{{2}}\b",
        " ",
        cleaned_norm_source,
    )
    norm_tokens: list[tuple[str, str]] = [
        (tok.upper() if tok.upper() in acronyms else tok, tok)
        for tok in re.findall(r"[a-z]{3,}|\d+", cleaned_norm_source)
    ]

    n_docs = len(corpus_views)
    features: list[tuple[re.Pattern[str], float, int, str]] = []
    seen_patterns: set[str] = set()

    def _register_feature(pat_str: str, boost: float, max_df_cap: int, stem_hint: str = "") -> None:
        if pat_str in seen_patterns:
            return
        seen_patterns.add(pat_str)
        rx = re.compile(pat_str, flags=re.IGNORECASE)
        tfs = [len(rx.findall(f"{art_n}\n{body_n}")) for _d, art_n, body_n in corpus_views]
        df = sum(1 for count in tfs if count > 0)
        if df == 0 or df > max_df_cap:
            return
        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) * boost
        features.append((rx, idf, max(tfs), stem_hint))

    unigram_cap = max(10, int(n_docs * 0.40))
    phrase_cap = max(6, int(n_docs * 0.25))

    for clause in re.split(r"[,.;:?¿!¡()\n]+", cleaned_norm_source):
        clause_tokens = [tok for tok in re.findall(r"[a-z]{3,}|\d+", clause)]
        n_ctok = len(clause_tokens)
        for idx in range(n_ctok - 1):
            n1 = clause_tokens[idx]
            if n1 in _PURE_GRAMMATICAL_WORDS or _is_excluded_tok(n1) or len(n1) < 3:
                continue
            next_idx = idx + 1
            connector_used = False
            if next_idx < n_ctok - 1 and clause_tokens[next_idx] in _GRAMMATICAL_CONNECTORS:
                connector_used = True
                next_idx += 1
            n2 = clause_tokens[next_idx]
            if n2 in _PURE_GRAMMATICAL_WORDS or _is_excluded_tok(n2) or len(n2) < 3:
                continue
            if (n1, n2) in _GENERIC_WRAPPER_BIGRAMS:
                continue
            allow_compound = n2.startswith(("extra", "semanal", "anual"))
            if n1 in _QUERY_LEXICAL_STOPWORDS and n2 in _QUERY_LEXICAL_STOPWORDS and not connector_used and not allow_compound:
                continue
            s1, s2 = _lexical_stem(n1), _lexical_stem(n2)
            if s1.startswith("pag") and s2.startswith("extra"):
                _register_feature(
                    r"\b(?:pag[au](?:s|es)?|gratificaci[o]?n(?:es|s)?)\s+extra\w*",
                    boost=1.35,
                    max_df_cap=phrase_cap,
                )
                continue
            if len(s1) >= 3 and len(s2) >= 3 and s1 != s2:
                _register_feature(
                    rf"\b{re.escape(s1)}[a-z]*(?:\s+(?:de|del|la|el|los|las|por|en|a|al))?\s+{re.escape(s2)}",
                    boost=1.20,
                    max_df_cap=phrase_cap,
                )

    for raw, tok_n in norm_tokens:
        is_acronym = raw.isupper() and len(raw) >= 3
        if (not is_acronym and len(tok_n) < 4) or tok_n in _QUERY_LEXICAL_STOPWORDS or _is_excluded_tok(tok_n):
            continue
        stem = tok_n if is_acronym else _lexical_stem(tok_n)
        if len(stem) >= 3:
            _register_feature(rf"\b{re.escape(stem)}", boost=1.0, max_df_cap=unigram_cap, stem_hint=stem)

    if ctx.is_remuneration_query and not features:
        _register_feature(
            r"\b(?:gratificaci[o]?n(?:es|s)?\s+extraordinari\w*|pag[au](?:s|es)?\s+extra(?:ordinari\w*)?)",
            boost=0.55,
            max_df_cap=phrase_cap,
        )
    return features


def _select_query_lexically_matched_articles(
    ctx: _SelectionState,
    terr_key: str,
    terr_cands: list[RetrievedDocument],
) -> None:
    """Selector único continuo MMR-BM25/IDF + cognados ibero-romances sobre consulta y aspectos."""
    if len(ctx.selected) >= ctx.active_budget:
        return

    asks_scope = bool(
        re.search(
            r"(?i)\b(?:qu[ée]\s+convenio\s+se\s+aplica|[áa]mbito\s+(?:territorial|funcional|personal))\b",
            ctx.query or "",
        )
    )
    norm_cands = [
        d
        for d in terr_cands
        if _is_normative_text(d)
        and d.chunk_id not in ctx.stale_euro_ids
        and not tc.is_classification_level_table(d, ctx.include_seniority_tables)
        and (asks_scope or not _LEXICAL_SKIP_HEADER_RE.search(_strip_accents_lower(d.articulo or "")))
    ]
    if not norm_cands:
        return

    corpus_views: list[tuple[RetrievedDocument, str, str]] = [
        (
            d,
            _strip_accents_lower(d.articulo or ""),
            _strip_accents_lower((d.text or "").split("\n\n", 1)[-1]),
        )
        for d in norm_cands
    ]
    features = _extract_lexical_article_features(ctx, terr_key, corpus_views)

    if not features:
        return

    def _cognate_hits(stem_hint: str, art_n: str, body_n: str) -> tuple[float, int]:
        if not stem_hint or len(stem_hint) < 4:
            return 0.0, 0
        h_ok = any(tc.token_matches_iberian_stem(t, stem_hint) for t in re.findall(r"[a-z]{4,}", art_n))
        b_cnt = sum(1 for t in re.findall(r"[a-z]{4,}", body_n) if tc.token_matches_iberian_stem(t, stem_hint))
        return (1.0 if h_ok else 0.0), b_cnt

    def _is_head_noun_match(rx: re.Pattern[str], title_clean: str) -> bool:
        m = rx.search(title_clean)
        return bool(m and m.start() <= 6)

    heading_features = {id(rx) for rx, _idf, _m, _sh in features if any(rx.search(art_n) for _d, art_n, _b in corpus_views)}
    head_noun_features = {
        id(rx)
        for rx, _idf, _m, _sh in features
        if any(_is_head_noun_match(rx, _ART_HEADING_PREFIX_RE.sub("", art_n).strip()) for _d, art_n, _b in corpus_views)
    }

    def _covered_by_selected_heading_phrase(stem_hint: str, title_s: str) -> bool:
        if not stem_hint:
            return False
        esc = re.escape(stem_hint)
        return any(not psh and esc in prx.pattern and bool(prx.search(title_s)) for prx, _pidf, _pm, psh in features)

    def _feature_covered(rx: re.Pattern[str], max_corpus_tf: int, stem_hint: str) -> bool:
        req_body_tf = 2 if max_corpus_tf >= 2 else 1
        require_head = id(rx) in heading_features
        require_head_noun = id(rx) in head_noun_features
        for sel_doc in ctx.selected:
            if not (_belongs_to_territory(ctx, sel_doc, terr_key) and _is_normative_text(sel_doc)):
                continue
            art_s = _strip_accents_lower(sel_doc.articulo or "")
            title_s = _ART_HEADING_PREFIX_RE.sub("", art_s).strip()
            if require_head_noun:
                if _is_head_noun_match(rx, title_s) or _covered_by_selected_heading_phrase(stem_hint, title_s):
                    return True
                continue
            if rx.search(art_s):
                return True
            if require_head:
                continue
            body_s = _strip_accents_lower((sel_doc.text or "").split("\n\n", 1)[-1])
            if len(rx.findall(body_s)) >= req_body_tf:
                return True
            if stem_hint:
                ch, cb = _cognate_hits(stem_hint, art_s, body_s)
                if ch > 0 or cb >= req_body_tf:
                    return True
        return False

    companions_queue: list[tuple[RetrievedDocument, Optional[re.Pattern[str]]]] = []
    while len(ctx.selected) < ctx.active_budget:
        uncovered = [(rx, idf, sh) for rx, idf, m_tf, sh in features if not _feature_covered(rx, m_tf, sh)]
        if not uncovered:
            break
        best_doc: Optional[RetrievedDocument] = None
        best_gain = 0.0
        best_rx: Optional[re.Pattern[str]] = None
        for rank_idx, (doc, art_n, body_n) in enumerate(corpus_views):
            if doc.chunk_id in ctx.selected_ids:
                continue
            title_clean = _ART_HEADING_PREFIX_RE.sub("", art_n).strip()
            title_words = len(re.findall(r"[a-z]{3,}", title_clean))
            h_weight = 3.2 / (1.0 + 0.15 * max(0, title_words - 2))
            gain = 0.0
            top_rx_for_doc: Optional[re.Pattern[str]] = None
            top_rx_val = 0.0
            for rx, idf, stem_hint in uncovered:
                m_head = rx.search(title_clean)
                h_hit = (1.45 if m_head.start() <= 6 else 0.70) if m_head else 0.0
                b_tf = len(rx.findall(body_n))
                if h_hit == 0.0 and b_tf == 0 and stem_hint:
                    h_hit, b_tf = _cognate_hits(stem_hint, art_n, body_n)
                if h_hit == 0.0 and b_tf == 0:
                    continue
                term_score = idf * (h_weight * h_hit + (b_tf / (b_tf + 1.2)))
                gain += term_score
                if term_score > top_rx_val:
                    top_rx_val = term_score
                    top_rx_for_doc = rx
            if gain <= 0.0:
                continue
            if _LEXICAL_AMOUNT_RE.search(body_n):
                gain *= 1.15
            if re.search(r"\(Parte\s+[2-9]\d*/", doc.articulo or ""):
                gain *= 0.65
            gain += 1e-4 / (1.0 + rank_idx)
            if gain > best_gain:
                best_gain = gain
                best_doc = doc
                best_rx = top_rx_for_doc
        if best_doc is None:
            break
        ctx.selected.append(best_doc)
        ctx.selected_ids.add(best_doc.chunk_id)
        companions_queue.append((best_doc, best_rx))

    for comp_doc, comp_rx in companions_queue:
        if len(ctx.selected) >= ctx.active_budget:
            break
        _article_companion_pickup(ctx, terr_cands, comp_doc, comp_rx)


def _has_explicit_level_scale(doc: RetrievedDocument) -> bool:
    """Detecta fragmentos que enumeran una escala explícita de niveles/grupos (Nivel/Nivell/Grupo 1..6 o I..VI)."""
    matches = {
        m.group(1).lower()
        for m in re.finditer(
            r"(?im)(?:^|\n|\|)\s*(?:#+\s*|\*\*|_+)?(?:nivell?|grupo|grup)\s+([1-6]|i{1,3}|iv|vi?)\b",
            doc.text or "",
        )
    }
    return len(matches) >= 2


def _pick_newest_matching(
    ctx: _SelectionState,
    terr_cands: list[RetrievedDocument],
    pred: Callable[[RetrievedDocument], bool],
) -> None:
    scored = [
        (idx, d)
        for idx, d in enumerate(terr_cands)
        if d.chunk_id not in ctx.selected_ids and d.chunk_id not in ctx.stale_euro_ids and pred(d)
    ]
    if scored:
        scored.sort(key=lambda item: (-(tc.extract_chunk_year(item[1]) or 0), item[0]))
        _pick_documents(ctx, lambda _d: True, 1, [d for _, d in scored])


def _select_territory_articles(
    ctx: _SelectionState,
    terr_key: str,
    terr_cands: list[RetrievedDocument],
    effective_article_quota: int,
) -> None:
    """Selecciona artículos y disposiciones territoriales con un único selector continuo MMR-BM25/IDF y respaldo Cohere."""

    def _t_normative_count() -> int:
        return sum(
            1
            for s in ctx.selected
            if _belongs_to_territory(ctx, s, terr_key)
            and (
                s.tipo_contenido == "articulo"
                or (
                    s.tipo_contenido == "anexo_o_disposicion"
                    and not tc.is_classification_level_table(s, ctx.include_seniority_tables)
                )
            )
        )

    art_budget = ctx.active_budget
    if ctx.is_massive_comp:
        ctx.active_budget = min(art_budget, len(ctx.selected) + effective_article_quota)
    try:
        _select_query_lexically_matched_articles(ctx, terr_key, terr_cands)
    finally:
        ctx.active_budget = art_budget

    _pick_documents(
        ctx,
        lambda d: d.tipo_contenido == "articulo"
        and d.chunk_id not in ctx.stale_euro_ids
        and not (ctx.needs_tables and tc.is_classification_level_table(d, ctx.include_seniority_tables)),
        max(0, effective_article_quota - _t_normative_count()),
        terr_cands,
    )


def _pick_top_scored_table(
    ctx: _SelectionState,
    pool: list[RetrievedDocument],
    predicate: Callable[[RetrievedDocument], bool],
    *,
    slot_kind: str,
    preferred_euro_ids: set[str],
    limit: int = 1,
    aux_matchers: tuple[re.Pattern[str], ...] = (),
    include_stale: bool = False,
) -> None:
    """Selecciona las `limit` mejores tablas según el scorer aditivo continuo único."""
    if limit <= 0 or len(ctx.selected) >= ctx.active_budget:
        return
    eligible = [
        d
        for d in pool
        if d.chunk_id not in ctx.selected_ids
        and (include_stale or d.chunk_id not in ctx.stale_euro_ids)
        and predicate(d)
    ]
    if not eligible:
        return
    eligible.sort(
        key=lambda d: tc.score_table_candidate(
            d,
            slot_kind=slot_kind,
            preferred_euro_ids=preferred_euro_ids,
            stale_euro_ids=ctx.stale_euro_ids,
            target_subsector=ctx.target_subsector,
            target_tier=ctx.target_tier,
            area_pattern=ctx.area_pattern,
            role_stems=ctx.role_stems,
            aux_match_count=count_query_auxiliary_concept_matches(d, aux_matchers) if aux_matchers else 0,
            has_explicit_level_scale=_has_explicit_level_scale(d) if slot_kind == "classification" else False,
            is_estab_cls=False,
            include_seniority_tables=ctx.include_seniority_tables,
        ),
        reverse=True,
    )
    _pick_documents(ctx, lambda _d: True, limit, eligible)


def _select_territory_tables(
    ctx: _SelectionState,
    terr_key: str,
    terr_cands: list[RetrievedDocument],
    preferred_euro_ids: set[str],
    needs_dual_cls_tables: bool,
    has_separate_extra_pay_table: bool,
    has_separate_concepts_table: bool,
    has_separate_hours_extra_table: bool,
    asks_aux_concepts: bool,
    aux_matchers: tuple[re.Pattern[str], ...],
) -> None:
    """Selecciona tablas monetarias, de clasificación y auxiliares por slots mediante scorer aditivo continuo."""

    def _t_tbl_count() -> int:
        return sum(
            1
            for s in ctx.selected
            if _belongs_to_territory(ctx, s, terr_key)
            and (s.tipo_contenido == "tabla_salarial" or tc.is_classification_level_table(s, ctx.include_seniority_tables))
        )

    def _t_euro_tbl_count() -> int:
        return sum(
            1
            for s in ctx.selected
            if _belongs_to_territory(ctx, s, terr_key)
            and s.tipo_contenido == "tabla_salarial"
            and tc.is_monetary_table(s)
        )

    _is_base_euro = lambda d: d.tipo_contenido == "tabla_salarial" and tc.is_monetary_table(d) and not tc.is_auxiliary_concepts_table(d)
    _pick_top_scored_table(ctx, terr_cands, _is_base_euro, slot_kind="salary_matrix", preferred_euro_ids=preferred_euro_ids, limit=1)
    if _t_euro_tbl_count() == 0:
        _pick_top_scored_table(
            ctx,
            terr_cands,
            lambda d: d.tipo_contenido == "tabla_salarial" and tc.is_monetary_table(d),
            slot_kind="salary_matrix",
            preferred_euro_ids=preferred_euro_ids,
            limit=1,
            include_stale=True,
        )

    if _t_tbl_count() < ctx.effective_table_quota:
        _select_classification_tables_for_territory(
            ctx=ctx,
            terr_key=terr_key,
            terr_cands=terr_cands,
            needs_dual_cls_tables=needs_dual_cls_tables,
            has_separate_secondary_euro=bool(has_separate_extra_pay_table or has_separate_concepts_table or has_separate_hours_extra_table),
            t_tbl_count_fn=_t_tbl_count,
        )

    if has_separate_extra_pay_table:
        _pick_top_scored_table(
            ctx,
            terr_cands,
            lambda d: d.tipo_contenido == "tabla_salarial" and tc.is_monetary_table(d) and bool(_EXTRA_PAY_TABLE_ROW_RE.search(d.text)),
            slot_kind="extra_pay",
            preferred_euro_ids=preferred_euro_ids,
            limit=1,
        )

    if has_separate_concepts_table:
        _pick_top_scored_table(
            ctx,
            terr_cands,
            lambda d: d.tipo_contenido == "tabla_salarial"
            and tc.is_monetary_table(d)
            and tc.is_auxiliary_concepts_table(d)
            and not _HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}"),
            slot_kind="auxiliary_concepts",
            preferred_euro_ids=preferred_euro_ids,
            limit=1,
            aux_matchers=aux_matchers,
        )

    if has_separate_hours_extra_table and _t_tbl_count() < ctx.effective_table_quota:
        _pick_top_scored_table(
            ctx,
            terr_cands,
            lambda d: d.tipo_contenido == "tabla_salarial" and tc.is_monetary_table(d) and bool(_HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")),
            slot_kind="hours_extra",
            preferred_euro_ids=preferred_euro_ids,
            limit=1,
        )

    rem_tbl = max(0, ctx.effective_table_quota - _t_tbl_count())
    if rem_tbl > 0:
        has_matched_subsector = bool(
            ctx.target_subsector
            and any(
                _belongs_to_territory(ctx, s, terr_key)
                and s.tipo_contenido == "tabla_salarial"
                and tc.is_monetary_table(s)
                and tc.doc_matches_establishment_subsector(s, ctx.target_subsector)
                for s in ctx.selected
            )
        )
        has_area_tbl = bool(
            ctx.area_pattern
            and any(
                _belongs_to_territory(ctx, s, terr_key)
                and s.tipo_contenido == "tabla_salarial"
                and tc.doc_matches_area(s, ctx.area_pattern)
                for s in ctx.selected
            )
        )
        _pick_top_scored_table(
            ctx,
            terr_cands,
            lambda d: d.tipo_contenido == "tabla_salarial"
            and (
                (
                    not tc.is_auxiliary_concepts_table(d)
                    and (_t_euro_tbl_count() == 0 or not has_area_tbl or tc.doc_matches_area(d, ctx.area_pattern))
                    and (not has_matched_subsector or tc.doc_matches_establishment_subsector(d, ctx.target_subsector))
                )
                or (tc.is_auxiliary_concepts_table(d) and (_t_euro_tbl_count() == 0 or (asks_aux_concepts and doc_matches_query_auxiliary_concepts(d, aux_matchers))))
            ),
            slot_kind="salary_matrix",
            preferred_euro_ids=preferred_euro_ids,
            limit=rem_tbl,
        )


def _is_establishment_classification_doc(doc: RetrievedDocument, ctx: _SelectionState) -> bool:
    """Identifica tablas/anexos de clasificación de establecimientos sin enumerar vocabulario turístico."""
    if not tc.is_classification_level_table(doc, ctx.include_seniority_tables):
        return False
    head_surface = f"{doc.titulo_o_capitulo} {doc.articulo}"
    if re.search(
        r"(?i)\b(?:grupos?\s+profesionales|puestos?\s+de\s+trabajo|[áa]rea\s+funcional|ocupaciones|del\s+personal)\b",
        head_surface,
    ) and not _ESTAB_CLS_RE.search(head_surface):
        return False
    surface = f"{head_surface} {doc.text[:1500]}"
    if _ESTAB_CLS_RE.search(surface):
        return True
    if ctx.target_tier is not None and tc.doc_matches_establishment_tier(doc, ctx.target_tier[0], ctx.target_tier[1]):
        return True
    if tc.matches_role_stem(doc, ctx.role_stems):
        return False
    return bool(
        (ctx.target_subsector and tc.doc_matches_establishment_subsector(doc, ctx.target_subsector))
        or any(pat.search(doc.text[:1500]) for _, pat in tc.QUERY_SUBSECTOR_PATTERNS)
    )


def _select_classification_tables_for_territory(
    ctx: _SelectionState,
    terr_key: str,
    terr_cands: list[RetrievedDocument],
    needs_dual_cls_tables: bool,
    has_separate_secondary_euro: bool,
    t_tbl_count_fn: Callable[[], int],
) -> None:
    def _is_cls(d: RetrievedDocument) -> bool:
        return tc.is_classification_level_table(d, ctx.include_seniority_tables)

    def _cls_count() -> int:
        return sum(1 for s in ctx.selected if _belongs_to_territory(ctx, s, terr_key) and _is_cls(s))

    _pick_top_scored_table(
        ctx,
        terr_cands,
        _is_cls,
        slot_kind="classification",
        preferred_euro_ids=set(),
        limit=1,
        include_stale=True,
    )

    if needs_dual_cls_tables and len(ctx.selected) + 1 + int(has_separate_secondary_euro) <= ctx.active_budget:
        selected_cls_sections = {
            (s.titulo_o_capitulo.strip(), s.tipo_contenido)
            for s in ctx.selected
            if _belongs_to_territory(ctx, s, terr_key) and _is_cls(s)
        }
        if selected_cls_sections:
            dual_cands = [
                d
                for d in terr_cands
                if d.chunk_id not in ctx.selected_ids
                and _is_cls(d)
                and (d.titulo_o_capitulo.strip(), d.tipo_contenido) not in selected_cls_sections
            ]
            dual_cands.sort(
                key=lambda d: tc.score_table_candidate(
                    d,
                    slot_kind="classification",
                    target_tier=ctx.target_tier,
                    role_stems=ctx.role_stems,
                    is_estab_cls=_is_establishment_classification_doc(d, ctx),
                    include_seniority_tables=ctx.include_seniority_tables,
                ),
                reverse=True,
            )
            _pick_documents(ctx, lambda _d: True, 1, dual_cands)

    if _cls_count() == 0:
        _cls_fallback_kw = re.compile(
            r"(?i)\b(?:anexo|annex|eranskin\w*|nivel|nivell|maila\w*|categor|kategor|grupo|grup|talde\w*|clasificaci|classificaci|sailkapen|establec|puesto)\b"
        )
        _pick_documents(
            ctx,
            lambda d: d.tipo_contenido in ("tabla_salarial", "articulo", "anexo_o_disposicion")
            and not tc.is_monetary_table(d)
            and not re.search(r"(?i)pre[áa]mbulo|encabezado|[íi]ndice", d.articulo)
            and (
                (d.tipo_contenido == "tabla_salarial" and bool(_cls_fallback_kw.search(f"{d.titulo_o_capitulo} {d.articulo} {d.text[:350]}")))
                or (d.tipo_contenido in ("articulo", "anexo_o_disposicion") and (_has_explicit_level_scale(d) or "\n|" in (d.text or "").split("\n\n", 1)[-1]))
            ),
            max(0, ctx.effective_table_quota - t_tbl_count_fn()),
            terr_cands,
        )


def _prepare_territory_table_context(
    ctx: _SelectionState,
    terr_key: str,
    terr_cands: list[RetrievedDocument],
) -> tuple[list[RetrievedDocument], set[str], bool, bool, bool, bool, tuple[re.Pattern[str], ...]]:
    """Precalcula tablas vigentes, marcas obsoletas y flags estructurales de desdoblamiento para el territorio."""
    prov_euro_tables = [d for d in terr_cands if d.tipo_contenido == "tabla_salarial" and tc.is_monetary_table(d)]
    preferred_euro_ids = tc.select_preferred_monetary_tables(prov_euro_tables, ctx.explicit_years)
    if not _SPECIAL_REGIME_RE.search(ctx.clean_intent_q):
        pref_pool = [d for d in prov_euro_tables if d.chunk_id in preferred_euro_ids] if preferred_euro_ids else prov_euro_tables
        general_non_aux = [d for d in pref_pool if not tc.is_auxiliary_concepts_table(d) and not _SPECIAL_REGIME_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")]
        special_non_aux = [d for d in prov_euro_tables if not tc.is_auxiliary_concepts_table(d) and _SPECIAL_REGIME_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")]
        if general_non_aux and special_non_aux:
            special_ids = {d.chunk_id for d in special_non_aux}
            ctx.stale_euro_ids.update(special_ids)
            preferred_euro_ids -= special_ids

    if preferred_euro_ids:
        base_pref_years = [tc.extract_chunk_year(d) for d in prov_euro_tables if d.chunk_id in preferred_euro_ids and not tc.is_auxiliary_concepts_table(d)]
        pref_min_year = min(base_pref_years or [tc.extract_chunk_year(d) for d in prov_euro_tables if d.chunk_id in preferred_euro_ids], default=0)
        ctx.stale_euro_ids.update(d.chunk_id for d in prov_euro_tables if d.chunk_id not in preferred_euro_ids)
        if pref_min_year > 0:
            ctx.stale_euro_ids.update(
                d.chunk_id
                for d in terr_cands
                if 0 < tc.extract_chunk_year(d) < pref_min_year
                and (
                    (d.tipo_contenido == "anexo_o_disposicion" and tc.is_monetary_table(d))
                    or (d.tipo_contenido == "articulo" and bool(re.match(r"(?i)^(?:tablas?|taules?|t[áa]boas?)\s+salarial", (d.articulo or "").strip())))
                )
            )

    distinct_cls_sections = {
        (d.titulo_o_capitulo.strip(), d.tipo_contenido)
        for d in terr_cands
        if tc.is_classification_level_table(d, ctx.include_seniority_tables)
    }
    has_establishment_cls = any(_is_establishment_classification_doc(d, ctx) for d in terr_cands)
    needs_dual_cls_tables = ctx.is_remuneration_query and bool(prov_euro_tables) and len(distinct_cls_sections) >= 2 and has_establishment_cls
    asks_extra_pay = bool(re.search(r"(?i)pagas?\s+extra(?:ordinaria)?s?|gratificaci[óo]n(?:es)?\s+extraordinaria", ctx.clean_intent_q))
    has_separate_extra_pay_table = bool(
        asks_extra_pay
        and len(prov_euro_tables) >= 2
        and any(_EXTRA_PAY_TABLE_ROW_RE.search(d.text) and (not preferred_euro_ids or d.chunk_id in preferred_euro_ids) for d in prov_euro_tables)
    )
    asks_hours_extra = bool(re.search(r"(?i)horas?\s+extra(?:ordinaria)?s?", ctx.clean_intent_q))
    has_separate_hours_extra_table = bool(
        ctx.is_remuneration_query
        and asks_hours_extra
        and len(prov_euro_tables) >= 2
        and any(_HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}") and tc.is_auxiliary_concepts_table(d) and (not preferred_euro_ids or d.chunk_id in preferred_euro_ids) for d in prov_euro_tables)
    )
    aux_matchers = extract_auxiliary_query_matchers(ctx.clean_intent_q, [terr_key], ctx.role_stems, ctx.aspectos_a_resolver)
    has_separate_concepts_table = bool(
        ctx.is_remuneration_query
        and aux_matchers
        and len(prov_euro_tables) >= 2
        and any(
            tc.is_auxiliary_concepts_table(d)
            and not _HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")
            and doc_matches_query_auxiliary_concepts(d, aux_matchers)
            and (not preferred_euro_ids or d.chunk_id in preferred_euro_ids)
            for d in prov_euro_tables
        )
    )
    return (
        prov_euro_tables,
        preferred_euro_ids,
        needs_dual_cls_tables,
        has_separate_extra_pay_table,
        has_separate_concepts_table,
        has_separate_hours_extra_table,
        aux_matchers,
    )


def _select_documents_for_territory(ctx: _SelectionState, terr_key: str) -> None:
    terr_cands = [d for d in ctx.candidates if _belongs_to_territory(ctx, d, terr_key)]
    if not terr_cands:
        return
    if any(d.rerank_score is not None for d in terr_cands):
        terr_cands = sorted(
            terr_cands,
            key=lambda d: float(d.rerank_score or 0.0) + 0.20 / (1.0 + ctx.qdrant_rank_by_id.get(d.chunk_id, 50)),
            reverse=True,
        )

    (
        prov_euro_tables,
        preferred_euro_ids,
        needs_dual_cls_tables,
        has_separate_extra_pay_table,
        has_separate_concepts_table,
        has_separate_hours_extra_table,
        aux_matchers,
    ) = _prepare_territory_table_context(ctx, terr_key, terr_cands)

    distinct_cls_sections = sum(1 for d in terr_cands if tc.is_classification_level_table(d, ctx.include_seniority_tables))
    effective_article_quota = max(
        1,
        QUOTA_PROVINCIAL_ARTICLES
        - (1 if needs_dual_cls_tables else 0)
        - (1 if (has_separate_extra_pay_table or has_separate_concepts_table) else 0),
    )
    if ctx.is_massive_comp:
        effective_article_quota = min(effective_article_quota, 2)

    terr_budget = (
        min(ctx.active_budget, len(ctx.selected) + effective_article_quota + ctx.effective_table_quota)
        if ctx.is_massive_comp
        else ctx.active_budget
    )
    cls_slots = 2 if needs_dual_cls_tables else (1 if (distinct_cls_sections and ctx.is_remuneration_query) else 0)
    needed_table_slots = (
        (1 if prov_euro_tables else 0)
        + cls_slots
        + (1 if (has_separate_extra_pay_table or has_separate_concepts_table or has_separate_hours_extra_table) else 0)
    )
    if ctx.needs_tables and needed_table_slots > 0:
        has_hybrid = any(tc.is_monetary_table(d) and tc.is_classification_level_table(d, ctx.include_seniority_tables) for d in terr_cands)
        effective_needed = needed_table_slots - (1 if (has_hybrid and needed_table_slots >= 4) else 0)
        max_tbl_reserve = (
            min(effective_needed, 4)
            if (needs_dual_cls_tables or has_separate_concepts_table or has_separate_extra_pay_table)
            else ctx.effective_table_quota
        )
        ctx.active_budget = max(len(ctx.selected) + 1, terr_budget - min(effective_needed, max_tbl_reserve))
    else:
        ctx.active_budget = terr_budget

    _select_territory_articles(ctx, terr_key, terr_cands, effective_article_quota)
    ctx.active_budget = terr_budget
    if not ctx.needs_tables:
        return

    _select_territory_tables(
        ctx=ctx,
        terr_key=terr_key,
        terr_cands=terr_cands,
        preferred_euro_ids=preferred_euro_ids,
        needs_dual_cls_tables=needs_dual_cls_tables,
        has_separate_extra_pay_table=has_separate_extra_pay_table,
        has_separate_concepts_table=has_separate_concepts_table,
        has_separate_hours_extra_table=has_separate_hours_extra_table,
        asks_aux_concepts=bool(aux_matchers),
        aux_matchers=aux_matchers,
    )

    if ctx.target_subsector and any(
        _belongs_to_territory(ctx, s, terr_key)
        and s.tipo_contenido == "tabla_salarial"
        and tc.is_monetary_table(s)
        and tc.doc_matches_establishment_subsector(s, ctx.target_subsector)
        for s in ctx.selected
    ):
        other_subs = [s for s in tc.DOC_SUBSECTOR_INCLUDE if s != ctx.target_subsector]
        ctx.stale_euro_ids.update(
            d.chunk_id
            for d in terr_cands
            if d.tipo_contenido == "tabla_salarial"
            and not tc.doc_matches_establishment_subsector(d, ctx.target_subsector)
            and any(tc.doc_matches_establishment_subsector(d, os_sub) for os_sub in other_subs)
        )

    if ctx.target_tier is not None and any(
        _belongs_to_territory(ctx, s, terr_key)
        and s.tipo_contenido == "tabla_salarial"
        and tc.is_monetary_table(s)
        and not tc.is_auxiliary_concepts_table(s)
        and tc.doc_matches_establishment_tier(s, ctx.target_tier[0], ctx.target_tier[1])
        for s in ctx.selected
    ):
        ctx.stale_euro_ids.update(
            d.chunk_id
            for d in terr_cands
            if d.tipo_contenido == "tabla_salarial"
            and tc.is_monetary_table(d)
            and not tc.is_auxiliary_concepts_table(d)
            and tc.doc_declares_conflicting_establishment_tier(d, ctx.target_tier[0], ctx.target_tier[1])
        )

    if not ctx.is_massive_comp and len(ctx.selected) < terr_budget:
        ctx.active_budget = terr_budget
        _select_query_lexically_matched_articles(ctx, terr_key, terr_cands)


def _select_state_quota_and_fill(ctx: _SelectionState, norm_territorios: list[str]) -> None:
    aleh_quota = 1 if (not ctx.needs_tables and len(norm_territorios) == 1) else QUOTA_ALEH_CHUNKS
    _pick_documents(ctx, lambda d: d.capa_normativa == "aleh_estatal", 1)
    _pick_documents(ctx, lambda d: d.capa_normativa == "estatuto_trabajadores", 1)
    if aleh_quota > 1:
        chosen_aleh_bases = {
            re.sub(r"\s*\(Parte\s+\d+/\d+\)$", "", d.articulo).strip()
            for d in ctx.selected
            if d.capa_normativa == "aleh_estatal"
        }
        before_aleh2 = sum(1 for d in ctx.selected if d.capa_normativa == "aleh_estatal")
        _pick_documents(
            ctx,
            lambda d: d.capa_normativa == "aleh_estatal"
            and re.sub(r"\s*\(Parte\s+\d+/\d+\)$", "", d.articulo).strip() not in chosen_aleh_bases,
            aleh_quota - 1,
        )
        after_aleh2 = sum(1 for d in ctx.selected if d.capa_normativa == "aleh_estatal")
        if after_aleh2 - before_aleh2 < aleh_quota - 1:
            _pick_documents(
                ctx,
                lambda d: d.capa_normativa == "aleh_estatal",
                (aleh_quota - 1) - (after_aleh2 - before_aleh2),
            )
    if QUOTA_ESTATUTO_CHUNKS > 1:
        _pick_documents(ctx, lambda d: d.capa_normativa == "estatuto_trabajadores", QUOTA_ESTATUTO_CHUNKS - 1)
    _pick_documents(
        ctx,
        lambda d: d.tipo_contenido != "tabla_salarial"
        and d.chunk_id not in ctx.stale_euro_ids
        and (d.rerank_score is None or d.rerank_score >= 0.05),
        max(0, ctx.total_budget - len(ctx.selected)),
    )
    if ctx.needs_tables and len(ctx.selected) < ctx.total_budget:
        _pick_documents(
            ctx,
            lambda d: d.tipo_contenido == "tabla_salarial"
            and d.chunk_id not in ctx.stale_euro_ids
            and d.table_kind != "other_table"
            and (d.rerank_score is None or d.rerank_score >= 0.05),
            max(0, ctx.total_budget - len(ctx.selected)),
        )


def rerank_and_select_by_territory(
    store: Any,
    candidates: list[RetrievedDocument],
    query: str,
    territorios: list[str],
    final_top_k: int = RETRIEVAL_FINAL_TOP_K,
    use_cohere_rerank: bool = True,
    rerank_query: Optional[str] = None,
    role_context: Optional[str] = None,
    usage_out: Optional[list[dict[str, Any]]] = None,
    aspectos_a_resolver: Optional[list[str]] = None,
    requiere_tablas_salariales: Optional[bool] = None,
) -> list[RetrievedDocument]:
    """Ejecuta 1 sola llamada Cohere Rerank sobre candidatos deduplicados y aplica cuotas independientes por territorio."""
    if not candidates:
        return []

    unique_candidates, chunk_territories = _deduplicate_candidates_with_territories(candidates)
    qdrant_rank_by_id: dict[str, int] = {}
    terr_rank_counters: dict[str, int] = {}
    for doc in unique_candidates:
        t_tag = (doc.matched_territorio or doc.territorio or "general").strip().lower()
        pos = terr_rank_counters.get(t_tag, 0)
        qdrant_rank_by_id[doc.chunk_id] = pos
        terr_rank_counters[t_tag] = pos + 1
    effective_rerank_query = (rerank_query or query).strip()
    norm_territorios = list(dict.fromkeys(t.lower().strip() for t in territorios if t and t.strip()))

    clean_intent_q = tc.clean_intent_query(query, effective_rerank_query, role_context=role_context)
    explicit_years = [2000 + int(m.group(1)) for m in re.finditer(r"\b2\.?0([2-9]\d)\b", clean_intent_q)]
    is_remuneration_query = (
        tc.is_remuneration_query(clean_intent_q)
        if requiere_tablas_salariales is None
        else bool(requiere_tablas_salariales)
    )
    include_seniority_tables = bool(
        re.search(
            r"(?i)antig[üu]edad|trienios?|cuatrienios?|quinquenios?|bienios?",
            clean_intent_q,
        )
    )
    if requiere_tablas_salariales is False:
        needs_tables = False
    elif requiere_tablas_salariales is True:
        needs_tables = True
    else:
        needs_tables = (
            tc.needs_table_retrieval(query, effective_rerank_query, role_context=role_context)
            or include_seniority_tables
        )

    is_massive_comp, effective_table_quota, total_budget = _compute_selection_budgets(
        norm_territorios=norm_territorios,
        final_top_k=final_top_k,
        needs_tables=needs_tables,
    ) if norm_territorios else (False, 0, final_top_k)

    candidates_for_rerank = unique_candidates
    if is_massive_comp and _will_use_cohere(store, use_cohere_rerank):
        candidates_for_rerank = _pretrim_candidates_for_massive_rerank(
            unique_candidates=unique_candidates,
            chunk_territories=chunk_territories,
            norm_territorios=norm_territorios,
            needs_tables=needs_tables,
        )

    reranked_candidates = _run_cohere_rerank(
        store=store,
        unique_candidates=candidates_for_rerank,
        effective_rerank_query=effective_rerank_query,
        use_cohere_rerank=use_cohere_rerank,
        usage_out=usage_out,
        cohere_batch_size=250 if is_massive_comp else 100,
    )

    if not norm_territorios:
        return _select_state_only_documents(reranked_candidates, final_top_k)

    if len(norm_territorios) == 1 and len(reranked_candidates) <= total_budget:
        if not needs_tables:
            return [d for d in reranked_candidates if d.tipo_contenido != "tabla_salarial"][:total_budget]
        return reranked_candidates[:total_budget]

    role_stems = tc.resolve_role_stems_for_docs(
        role_context,
        [d for d in reranked_candidates if d.tipo_contenido == "tabla_salarial"],
    )
    ctx = _SelectionState(
        store=store,
        query=query,
        effective_rerank_query=effective_rerank_query,
        clean_intent_q=clean_intent_q,
        explicit_years=explicit_years,
        is_remuneration_query=is_remuneration_query,
        include_seniority_tables=include_seniority_tables,
        needs_tables=needs_tables,
        is_massive_comp=is_massive_comp,
        effective_table_quota=effective_table_quota,
        total_budget=total_budget,
        active_budget=total_budget,
        role_stems=role_stems,
        area_pattern=tc.extract_aleh_area_pattern(role_context),
        target_subsector=tc.extract_query_establishment_subsector(clean_intent_q),
        target_tier=tc.extract_query_establishment_tier(clean_intent_q),
        aspectos_a_resolver=aspectos_a_resolver,
        chunk_territories=chunk_territories,
        candidates=reranked_candidates,
        qdrant_rank_by_id=qdrant_rank_by_id,
    )

    reserved_state_slots = (
        (1 if any(d.capa_normativa == "aleh_estatal" for d in reranked_candidates) else 0)
        + (1 if any(d.capa_normativa == "estatuto_trabajadores" for d in reranked_candidates) else 0)
    )
    base_active_budget = max(1, total_budget - reserved_state_slots)
    try:
        for terr_key in norm_territorios:
            ctx.active_budget = base_active_budget
            _select_documents_for_territory(ctx, terr_key)
    finally:
        ctx.active_budget = total_budget

    _select_state_quota_and_fill(ctx, norm_territorios)
    ctx.selected.sort(key=_doc_fallback_rank_score, reverse=True)
    return ctx.selected
