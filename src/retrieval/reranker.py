"""Reranking neuronal (Cohere) y selección estratificada por cuotas territoriales y capas normativas."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import re
import time
import unicodedata
from typing import Any, Callable, Optional
import cohere

from src.config import (
    COHERE_RERANK_MODEL,
    QUOTA_ALEH_CHUNKS,
    QUOTA_ESTATUTO_CHUNKS,
    QUOTA_PROVINCIAL_ARTICLES,
    QUOTA_PROVINCIAL_TABLES,
    RETRIEVAL_FINAL_TOP_K,
)
from src.domain.territories import CATALUNYA_SIBLING_PROVINCES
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
    r"(?i)\b(?:categor[íi]as?|clasificaci[óo]n|descripci[óo]n|grupos?)\s+de\s+(?:los\s+)?(?:establecimientos|empresas)\b|\b(?:estrellas|tenedores)\b"
)
_REVISION_FILE_RE = re.compile(r"(?i)(?:_tablas|_revision|_modificacion|_paritaria)")

_SPECIFIC_ARTICLE_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        r"(?i)horas?\s+extra(?:ordinaria)?s?",
        r"(?i)horas?\s+extra(?:ordinaria)?s?",
    ),
    (
        r"(?i)nocturnidad(?:e)?|(?:jornada|xornada)\s+nocturna|horas?\s+nocturnas|(?:traba[jl]{1,2}os?|complemento|plus)\s+nocturn[oa]s?|de\s+10\s+(?:da|de\s+la)\s+noite|12\s+(?:da|de\s+la)\s+noite",
        r"(?i)nocturnidad(?:e)?|(?:jornada|xornada)\s+nocturna|horas?\s+nocturnas|(?:traba[jl]{1,2}os?|complemento|plus)\s+nocturn[oa]s?|de\s+10\s+(?:da|de\s+la)\s+noite|12\s+(?:da|de\s+la)\s+noite",
    ),
    (
        r"(?i)vacaci[óo]n(?:es|s)",
        r"(?i)vacaci[óo]n(?:es|s)",
    ),
    (
        r"(?i)(?:jornada|xornada)\s+(?:ordinaria|de\s+traba(?:jo|llo)|laboral|anual|semanal|m[áa]xima)|horas?\s+(?:anua(?:les|is)|semanales)",
        r"(?i)^(?!.*(?:fraccionamiento|reducci[óo]n|adaptaci[óo]n|registro|parcial|irregular)).*\b(?:jornada|xornada)\b",
    ),
    (
        r"(?i)tiemp[oa]\s+parcial|tempo\s+parcial",
        r"(?i)tiemp[oa]\s+parcial|tempo\s+parcial",
    ),
    (
        r"(?i)descansos?\s+semanal(?:es)?",
        r"(?i)descansos?\s+semanal(?:es)?",
    ),
    (
        r"(?i)economato",
        r"(?i)economato|cooperativas?\s+de\s+consumo",
    ),
    (
        r"(?i)\bmanutenci[óo]n\b",
        r"(?i)manutenci[óo]n",
    ),
    (
        r"(?i)(?:manutenci[óo]n\s+y\s+alojamiento|(?:plus|complemento|suplemento|importe|compensaci[óo]n|por)\s+(?:de\s+|sustitutorio\s+de\s+)?alojamiento)",
        r"(?i)\balojamiento\b",
    ),
    (
        r"(?i)(?:plus|complemento)(?:\s+\w+){0,2}\s+formaci[óo]n",
        r"(?i)formaci[óo]n",
    ),
    (
        r"(?i)ropa\s+de\s+trabajo|uniform(?:e|idad)",
        r"(?i)ropa\s+de\s+trabajo|uniform(?:e|idad)",
    ),
    (
        r"(?i)comisi[óo]n\s+(?:mixta\s+|mista\s+)?paritaria",
        r"(?i)comisi[óo]n\s+(?:mixta\s+|mista\s+)?paritaria",
    ),
    (
        r"(?i)paga\s+[úu]nica",
        r"(?i)paga\s+[úu]nica",
    ),
    (
        r"(?i)plus\s+(?:de\s+)?transporte",
        r"(?i)plus\s+(?:de\s+)?transporte",
    ),
    (
        r"(?i)asuntos?\s+propios?",
        r"(?i)asuntos?\s+propios?",
    ),
    (
        r"(?i)\b(?:d[íi]as?\s+)?festiv[oa]s?\b|fiestas?\s+abonables|domingos?\s+y\s+festivos?",
        r"(?i)domingos?\s+y\s+festivos?|fiestas?\s+abonables|festivos?",
    ),
    (
        r"(?i)\bdomingos?\b",
        r"(?i)plus\s+(?:de\s+)?compensaci[óo]n|domingos?\s+trabajados?|domingos?\s+y\s+festivos?",
    ),
    (
        r"(?i)\blgtbi\+?\b|rd\s*1026/2024",
        r"(?i)\blgtbi\+?\b|rd\s*1026/2024|diversidad\s+sexogen[ée]rica",
    ),
    (
        r"(?i)\bbocadillo\b|pausa\s+(?:en\s+|de\s+)?(?:la\s+)?jornada",
        r"(?i)distribuci[óo]n\s+(?:diaria|de\s+la\s+jornada)|\bbocadillo\b",
    ),
    (
        r"(?i)plus\s+(?:de\s+)?(?:desplazamiento|distancia)",
        r"(?i)desplazamiento|distancia",
    ),
    (
        r"(?i)(?:desgaste\s+de\s+)?herramientas",
        r"(?i)herramientas",
    ),
    (
        r"(?i)plus\s+(?:de\s+)?convenio",
        r"(?i)plus\s+(?:de\s+)?convenio",
    ),
    (
        r"(?i)plus(?:es)?(?:\s+\w+){0,2}\s+(?:asistencia|puntualidad|productividad|domingos?)",
        r"(?i)domingos?|puntualidad|productividad|asistencia",
    ),
    (
        r"(?i)paga\s+(?:del\s+sector|de\s+beneficios|de\s+octubre|de\s+septiembre)",
        r"(?i)paga\s+(?:del\s+sector|de\s+beneficios|de\s+octubre|de\s+septiembre)",
    ),
    (
        r"(?i)(?:gastos?\s+de\s+|plus\s+(?:de\s+)?)?locomoci[óo]n|kilometraje",
        r"(?i)locomoci[óo]n|kilometraje",
    ),
    (
        r"(?i)antig[üu]edad|trienios?|cuatrienios?|quinquenios?|bienios?",
        r"(?i)antig[üu]edad|trienios?|cuatrienios?|quinquenios?|bienios?",
    ),
    (
        r"(?i)plus(?:es)?\s+(?:[úu]nico\s+)?extrasalarial(?:es)?",
        r"(?i)plus(?:\s+[úu]nico)?\s+extrasalarial|percepciones?\s+extrasalariales?",
    ),
    (
        r"(?i)movilidad\s+sostenible|ley\s+9/2025",
        r"(?i)movilidad\s+sostenible",
    ),
    (
        r"(?i)\bsmi\b|salario\s+m[íi]nimo\s+interprofesional",
        r"(?i)\bsmi\b|salario\s+m[íi]nimo|garant[íi]a\s+smi",
    ),
    (
        r"(?i)plus(?:es)?\s+(?:de\s+|por\s+)?residencia",
        r"(?i)(?:plus|complemento)\s+(?:de\s+|por\s+)?residencia",
    ),
    (
        r"(?i)(?:plus(?:es)?|complemento|premio|compensaci[óo]n)\s+(?:de\s+|por\s+)?vinculaci[óo]n|(?<!\bno\s)\bvinculaci[óo]n\s+(?:a\s+la\s+empresa|en\s+el\s+servicio)",
        r"(?i)(?:plus|complemento|premio|compensaci[óo]n)\s+(?:de\s+|por\s+)?vinculaci[óo]n|(?<!\bno\s)\bvinculaci[óo]n\b",
    ),
    (
        r"(?i)(?:complemento|salario)\s+garantizado|garant[íi]a\s+m[íi]nima",
        r"(?i)(?:complemento|salario)\s+garantizado|garant[íi]a\s+m[íi]nima",
    ),
    (
        r"(?i)bolsa\s+de\s+vacaciones",
        r"(?i)bolsa\s+de\s+vacaciones",
    ),
    (
        r"(?i)servicios?\s+extras?",
        r"(?i)servicios?\s+extras?|servicios?\s+extraordinarios?",
    ),
    (
        r"(?i)[úu]tiles\s+y\s+herramientas|desgaste\s+de\s+herramientas",
        r"(?i)[úu]tiles\s+y\s+herramientas|desgaste\s+de\s+herramientas",
    ),
    (
        r"(?i)conceptos?\s+no\s+salariales?|concepto\s+econ[óo]mico",
        r"(?i)conceptos?\s+no\s+salariales?|concepto\s+econ[óo]mico",
    ),
)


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


def _run_cohere_rerank(
    store: Any,
    unique_candidates: list[RetrievedDocument],
    effective_rerank_query: str,
    use_cohere_rerank: bool,
    usage_out: Optional[list[dict[str, Any]]],
) -> list[RetrievedDocument]:
    if not store._will_use_cohere(use_cohere_rerank):
        return sorted(unique_candidates, key=lambda d: d.rerank_score or 0.0, reverse=True)

    cohere_batch_size = 80
    doc_batches = [
        unique_candidates[i : i + cohere_batch_size]
        for i in range(0, len(unique_candidates), cohere_batch_size)
    ]
    reranked_all: list[RetrievedDocument] = []
    t_rerank = time.perf_counter()
    try:
        co_client = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY", "").strip())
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
        reranked_all.sort(key=lambda d: d.rerank_score or 0.0, reverse=True)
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
        return sorted(unique_candidates, key=lambda d: d.rerank_score or 0.0, reverse=True)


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
    is_massive_comp = len(norm_territorios) > 6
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
    return terr_key in CATALUNYA_SIBLING_PROVINCES and doc_t == "catalunya"


def _is_normative_text(doc: RetrievedDocument) -> bool:
    return doc.tipo_contenido in ("articulo", "anexo_o_disposicion")


def _select_territory_articles(
    ctx: _SelectionState,
    terr_key: str,
    terr_cands: list[RetrievedDocument],
    effective_article_quota: int,
    asks_extra_pay: bool,
) -> None:
    store = ctx.store

    def _t_normative_count() -> int:
        return sum(
            1
            for s in ctx.selected
            if _belongs_to_territory(ctx, s, terr_key)
            and (
                s.tipo_contenido == "articulo"
                or (
                    s.tipo_contenido == "anexo_o_disposicion"
                    and not store._is_classification_level_table(s, ctx.include_seniority_tables)
                )
            )
        )

    if ctx.is_remuneration_query:
        extra_pay_art_pat = r"(?i)gratificaci[óo]n(?:es|s)?\s+extraordinarias?|pagas?\s+extra(?:ordinaria)?s?"
        matched_specific_specs = [
            (q_pat, a_pat)
            for q_pat, a_pat in _SPECIFIC_ARTICLE_PATTERNS
            if re.search(q_pat, f"{ctx.query} {ctx.effective_rerank_query}")
        ]
        if asks_extra_pay or not matched_specific_specs:
            before_extra = len(ctx.selected)
            _pick_documents(
                ctx,
                lambda d: _is_normative_text(d) and bool(re.search(extra_pay_art_pat, d.articulo)),
                1,
                terr_cands,
            )
            if len(ctx.selected) == before_extra:
                _pick_documents(
                    ctx,
                    lambda d: _is_normative_text(d) and bool(re.search(extra_pay_art_pat, d.text)),
                    1,
                    terr_cands,
                )
            if asks_extra_pay and _t_normative_count() < effective_article_quota:
                _pick_documents(
                    ctx,
                    lambda d: _is_normative_text(d)
                    and bool(
                        re.search(
                            r"(?i)paga\s+(?:de\s+(?:beneficios|octubre|septiembre|marzo)|del\s+sector)",
                            d.articulo,
                        )
                    ),
                    1,
                    terr_cands,
                )
        for _q_pat, art_pat in matched_specific_specs:
            before_spec = len(ctx.selected)
            _pick_documents(
                ctx,
                lambda d, p=art_pat: d.tipo_contenido == "articulo"
                and bool(re.match(r"(?i)^art", d.articulo.strip()))
                and bool(re.search(p, d.articulo))
                and not re.search(r"\(Parte\s+[2-9]\d*/", d.articulo),
                1,
                terr_cands,
            )
            if len(ctx.selected) == before_spec:
                _pick_documents(
                    ctx,
                    lambda d, p=art_pat: _is_normative_text(d)
                    and bool(re.search(p, d.articulo))
                    and not re.search(r"\(Parte\s+[2-9]\d*/", d.articulo),
                    1,
                    terr_cands,
                )
            if len(ctx.selected) == before_spec:
                _pick_documents(
                    ctx,
                    lambda d, p=art_pat: _is_normative_text(d) and bool(re.search(p, d.articulo)),
                    1,
                    terr_cands,
                )
            if len(ctx.selected) == before_spec:
                _pick_documents(
                    ctx,
                    lambda d, p=art_pat: _is_normative_text(d)
                    and not re.search(r"(?i)ámbito|preámbulo|comisi[óo]n\s+paritaria|inaplicaci[óo]n", d.articulo)
                    and not re.search(r"\(Parte\s+[2-9]\d*/", d.articulo)
                    and bool(re.search(p, d.text.split("\n\n", 1)[-1])),
                    1,
                    terr_cands,
                )
            if len(ctx.selected) == before_spec:
                _pick_documents(
                    ctx,
                    lambda d, p=art_pat: _is_normative_text(d)
                    and bool(re.search(p, f"{d.articulo} {d.text[:500]}"))
                    and not re.search(r"\(Parte\s+[2-9]\d*/", d.articulo),
                    1,
                    terr_cands,
                )
            if len(ctx.selected) == before_spec:
                _pick_documents(
                    ctx,
                    lambda d, p=art_pat: _is_normative_text(d)
                    and bool(re.search(p, f"{d.articulo} {d.text[:500]}")),
                    1,
                    terr_cands,
                )
            if len(ctx.selected) == before_spec:
                matching_selected = [
                    s
                    for s in ctx.selected
                    if _belongs_to_territory(ctx, s, terr_key)
                    and _is_normative_text(s)
                    and bool(re.search(art_pat, f"{s.articulo} {s.text}"))
                ]
                if not matching_selected:
                    _pick_documents(
                        ctx,
                        lambda d, p=art_pat: _is_normative_text(d)
                        and bool(re.search(p, d.text))
                        and not re.search(r"\(Parte\s+[2-9]\d*/", d.articulo),
                        1,
                        terr_cands,
                    )
                    if len(ctx.selected) == before_spec:
                        _pick_documents(
                            ctx,
                            lambda d, p=art_pat: _is_normative_text(d) and bool(re.search(p, d.text)),
                            1,
                            terr_cands,
                        )
                else:
                    base_part_re = re.compile(r"\s*\(Parte\s+\d+/\d+\)\s*$")
                    selected_split_bases = {
                        base_part_re.sub("", s.articulo).strip()
                        for s in matching_selected
                        if base_part_re.search(s.articulo)
                        and not re.search(art_pat, s.articulo)
                    }
                    if selected_split_bases and _t_normative_count() < effective_article_quota:
                        _pick_documents(
                            ctx,
                            lambda d, p=art_pat, bases=selected_split_bases: _is_normative_text(d)
                            and base_part_re.sub("", d.articulo).strip() in bases
                            and bool(re.search(p, d.text))
                            and bool(
                                re.search(
                                    r"(?i)\b\d+(?:[.,]\d+)?\s*(?:d[íi]as?|horas?|mes(?:es)?|a[ñn]os?|%|€)",
                                    d.text,
                                )
                            ),
                            1,
                            terr_cands,
                        )
            if len(ctx.selected) > before_spec:
                picked_doc = ctx.selected[-1]
                if not _REVISION_FILE_RE.search(picked_doc.source_file or ""):
                    rev_cands = [
                        (idx, d)
                        for idx, d in enumerate(terr_cands)
                        if d.chunk_id not in ctx.selected_ids
                        and d.chunk_id not in ctx.stale_euro_ids
                        and _is_normative_text(d)
                        and _REVISION_FILE_RE.search(d.source_file or "")
                        and not re.match(r"(?i)^pre[áa]mbulo\b", (d.articulo or "").strip())
                        and (
                            bool(re.match(r"(?i)^art", (d.articulo or "").strip()))
                            or bool(
                                re.search(
                                    r"(?i)\b\d{1,3}(?:\.\d{3})*,\d{2}\b|\b\d+(?:[.,]\d+)?\s*(?:€|euros?)",
                                    d.text,
                                )
                            )
                        )
                        and re.search(art_pat, f"{d.titulo_o_capitulo} {d.articulo} {d.text}")
                    ]
                    if rev_cands:
                        rev_cands.sort(
                            key=lambda item: (-(store._extract_chunk_year(item[1]) or 0), item[0])
                        )
                        _pick_documents(ctx, lambda _d: True, 1, [d for _, d in rev_cands])
                if (
                    picked_doc.tipo_contenido == "articulo"
                    and re.search(r"(?i)\banex[oa]s?\b", picked_doc.text)
                ):
                    annex_cands = [
                        (idx, d)
                        for idx, d in enumerate(terr_cands)
                        if d.chunk_id not in ctx.selected_ids
                        and d.chunk_id not in ctx.stale_euro_ids
                        and d.tipo_contenido == "anexo_o_disposicion"
                        and not re.match(r"(?i)^art[íi]culo\b", (d.articulo or "").strip())
                        and not store._is_classification_level_table(d, ctx.include_seniority_tables)
                        and re.search(art_pat, f"{d.titulo_o_capitulo} {d.articulo} {d.text}")
                    ]
                    if annex_cands:
                        annex_cands.sort(
                            key=lambda item: (-(store._extract_chunk_year(item[1]) or 0), item[0])
                        )
                        _pick_documents(ctx, lambda _d: True, 1, [d for _, d in annex_cands])

    if ctx.aspectos_a_resolver and _t_normative_count() < effective_article_quota:
        for asp in ctx.aspectos_a_resolver:
            if _t_normative_count() >= effective_article_quota:
                break
            nfkd = unicodedata.normalize("NFKD", str(asp or "").lower())
            plain_asp = "".join(c for c in nfkd if not unicodedata.combining(c))
            asp_tokens = [
                tok
                for tok in re.findall(r"[a-z0-9]{4,}", plain_asp)
                if tok not in store._ASPECT_STOPWORDS
            ]
            if not asp_tokens:
                continue
            already_covered = any(
                _belongs_to_territory(ctx, s, terr_key)
                and _is_normative_text(s)
                and all(
                    tok[:6] in "".join(c for c in unicodedata.normalize("NFKD", f"{s.articulo} {s.text[:600]}".lower()) if not unicodedata.combining(c))
                    for tok in asp_tokens[:2]
                )
                for s in ctx.selected
            )
            if not already_covered:
                _pick_documents(
                    ctx,
                    lambda d, toks=asp_tokens[:2]: _is_normative_text(d)
                    and all(
                        tok[:6] in "".join(c for c in unicodedata.normalize("NFKD", f"{d.articulo} {d.text[:600]}".lower()) if not unicodedata.combining(c))
                        for tok in toks
                    ),
                    1,
                    terr_cands,
                )

    _pick_documents(
        ctx,
        lambda d: d.tipo_contenido == "articulo"
        and not (ctx.needs_tables and store._is_classification_level_table(d, ctx.include_seniority_tables)),
        max(0, effective_article_quota - _t_normative_count()),
        terr_cands,
    )


def _select_territory_tables(
    ctx: _SelectionState,
    terr_key: str,
    terr_cands: list[RetrievedDocument],
    prov_euro_tables: list[RetrievedDocument],
    preferred_euro_ids: set[str],
    needs_dual_cls_tables: bool,
    has_separate_extra_pay_table: bool,
    has_separate_concepts_table: bool,
    has_separate_hours_extra_table: bool,
    asks_aux_concepts: bool,
    matches_asked_aux_terms: Callable[[RetrievedDocument], bool],
) -> None:
    store = ctx.store
    role_stems = ctx.role_stems
    area_pattern = ctx.area_pattern
    target_subsector = ctx.target_subsector
    target_tier = ctx.target_tier

    def _t_tbl_count() -> int:
        return sum(
            1
            for s in ctx.selected
            if _belongs_to_territory(ctx, s, terr_key)
            and (
                s.tipo_contenido == "tabla_salarial"
                or store._is_classification_level_table(s, ctx.include_seniority_tables)
            )
        )

    def _t_euro_tbl_count() -> int:
        return sum(
            1
            for s in ctx.selected
            if _belongs_to_territory(ctx, s, terr_key)
            and s.tipo_contenido == "tabla_salarial"
            and store._is_monetary_table(s)
        )

    def _pick_with_period_preference(base_pred: Callable[[RetrievedDocument], bool], limit: int = 1) -> None:
        if limit <= 0:
            return
        rem = limit
        if preferred_euro_ids:
            before_pick = len(ctx.selected)
            _pick_documents(
                ctx,
                lambda d: d.chunk_id in preferred_euro_ids and base_pred(d),
                limit,
                terr_cands,
            )
            rem -= len(ctx.selected) - before_pick
        if rem > 0:
            _pick_documents(
                ctx,
                lambda d: base_pred(d) and d.chunk_id not in ctx.stale_euro_ids,
                rem,
                terr_cands,
            )

    if area_pattern and target_subsector:
        if role_stems:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and not store._is_auxiliary_concepts_table(d)
                and store._doc_matches_area(d, area_pattern)
                and store._doc_matches_establishment_subsector(d, target_subsector)
                and store._matches_primary_role_stem(d, role_stems),
                1,
            )
            if _t_euro_tbl_count() == 0:
                _pick_with_period_preference(
                    lambda d: d.tipo_contenido == "tabla_salarial"
                    and store._is_monetary_table(d)
                    and not store._is_auxiliary_concepts_table(d)
                    and bool(area_pattern.search(d.text))
                    and store._doc_matches_establishment_subsector(d, target_subsector)
                    and store._matches_primary_role_stem(d, role_stems),
                    1,
                )
        if _t_euro_tbl_count() == 0:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and not store._is_auxiliary_concepts_table(d)
                and store._doc_matches_area(d, area_pattern)
                and store._doc_matches_establishment_subsector(d, target_subsector),
                1,
            )

    if _t_euro_tbl_count() == 0 and target_subsector:
        if target_tier is not None:
            if role_stems:
                _pick_with_period_preference(
                    lambda d: d.tipo_contenido == "tabla_salarial"
                    and store._is_monetary_table(d)
                    and not store._is_auxiliary_concepts_table(d)
                    and store._doc_matches_establishment_subsector(d, target_subsector)
                    and store._doc_matches_establishment_tier(d, target_tier[0], target_tier[1])
                    and store._matches_primary_role_stem(d, role_stems),
                    1,
                )
            if _t_euro_tbl_count() == 0:
                _pick_with_period_preference(
                    lambda d: d.tipo_contenido == "tabla_salarial"
                    and store._is_monetary_table(d)
                    and not store._is_auxiliary_concepts_table(d)
                    and store._doc_matches_establishment_subsector(d, target_subsector)
                    and store._doc_matches_establishment_tier(d, target_tier[0], target_tier[1]),
                    1,
                )
        if _t_euro_tbl_count() == 0 and target_tier is not None:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and not store._is_auxiliary_concepts_table(d)
                and store._doc_matches_establishment_subsector(d, target_subsector)
                and not store._doc_declares_conflicting_establishment_tier(d, target_tier[0], target_tier[1]),
                1,
            )
        if _t_euro_tbl_count() == 0 and role_stems:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and not store._is_auxiliary_concepts_table(d)
                and store._doc_matches_establishment_subsector(d, target_subsector)
                and store._matches_primary_role_stem(d, role_stems),
                1,
            )
            if _t_euro_tbl_count() == 0:
                _pick_with_period_preference(
                    lambda d: d.tipo_contenido == "tabla_salarial"
                    and store._is_monetary_table(d)
                    and not store._is_auxiliary_concepts_table(d)
                    and store._doc_matches_establishment_subsector(d, target_subsector)
                    and store._matches_role_stem(d, role_stems),
                    1,
                )
        if _t_euro_tbl_count() == 0:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and not store._is_auxiliary_concepts_table(d)
                and store._doc_matches_establishment_subsector(d, target_subsector),
                1,
            )
        if _t_euro_tbl_count() == 0:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and store._doc_matches_establishment_subsector(d, target_subsector),
                1,
            )

    if _t_euro_tbl_count() == 0 and area_pattern:
        if role_stems:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and not store._is_auxiliary_concepts_table(d)
                and store._doc_matches_area(d, area_pattern)
                and store._matches_primary_role_stem(d, role_stems),
                1,
            )
            if _t_euro_tbl_count() == 0:
                _pick_with_period_preference(
                    lambda d: d.tipo_contenido == "tabla_salarial"
                    and store._is_monetary_table(d)
                    and not store._is_auxiliary_concepts_table(d)
                    and store._doc_matches_area(d, area_pattern)
                    and store._matches_role_stem(d, role_stems),
                    1,
                )
        if _t_euro_tbl_count() == 0:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and not store._is_auxiliary_concepts_table(d)
                and store._doc_matches_area(d, area_pattern),
                1,
            )

    if _t_euro_tbl_count() == 0 and role_stems:
        _pick_with_period_preference(
            lambda d: d.tipo_contenido == "tabla_salarial"
            and store._is_monetary_table(d)
            and not store._is_auxiliary_concepts_table(d)
            and store._matches_role_stem(d, role_stems),
            1,
        )

    if _t_euro_tbl_count() == 0:
        _pick_with_period_preference(
            lambda d: d.tipo_contenido == "tabla_salarial"
            and store._is_monetary_table(d)
            and not store._is_auxiliary_concepts_table(d),
            1,
        )

    if _t_euro_tbl_count() == 0:
        _pick_with_period_preference(
            lambda d: d.tipo_contenido == "tabla_salarial" and store._is_monetary_table(d),
            1,
        )

    if _t_tbl_count() < ctx.effective_table_quota:
        _select_classification_tables_for_territory(
            ctx=ctx,
            terr_key=terr_key,
            terr_cands=terr_cands,
            needs_dual_cls_tables=needs_dual_cls_tables,
            has_separate_extra_pay_table=has_separate_extra_pay_table,
            has_separate_concepts_table=has_separate_concepts_table,
            has_separate_hours_extra_table=has_separate_hours_extra_table,
            t_tbl_count_fn=_t_tbl_count,
        )

    if has_separate_extra_pay_table:
        _pick_with_period_preference(
            lambda d: d.tipo_contenido == "tabla_salarial"
            and store._is_monetary_table(d)
            and bool(_EXTRA_PAY_TABLE_ROW_RE.search(d.text)),
            1,
        )

    if has_separate_concepts_table:
        before_aux = len(ctx.selected)
        if target_subsector and role_stems:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and store._is_auxiliary_concepts_table(d)
                and not _HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")
                and matches_asked_aux_terms(d)
                and store._doc_matches_establishment_subsector(d, target_subsector)
                and store._matches_role_stem(d, role_stems),
                1,
            )
        if len(ctx.selected) == before_aux and target_subsector:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and store._is_auxiliary_concepts_table(d)
                and not _HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")
                and matches_asked_aux_terms(d)
                and store._doc_matches_establishment_subsector(d, target_subsector),
                1,
            )
        if len(ctx.selected) == before_aux:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and store._is_auxiliary_concepts_table(d)
                and not _HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")
                and matches_asked_aux_terms(d),
                1,
            )
        if len(ctx.selected) == before_aux:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and store._is_auxiliary_concepts_table(d)
                and not _HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}"),
                1,
            )

    if has_separate_hours_extra_table and _t_tbl_count() < ctx.effective_table_quota:
        before_he = len(ctx.selected)
        if target_subsector and role_stems:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and _HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")
                and store._doc_matches_establishment_subsector(d, target_subsector)
                and store._matches_primary_role_stem(d, role_stems),
                1,
            )
            if len(ctx.selected) == before_he:
                _pick_with_period_preference(
                    lambda d: d.tipo_contenido == "tabla_salarial"
                    and store._is_monetary_table(d)
                    and _HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")
                    and store._doc_matches_establishment_subsector(d, target_subsector)
                    and store._matches_role_stem(d, role_stems),
                    1,
                )
        if len(ctx.selected) == before_he and role_stems:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and _HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")
                and store._matches_primary_role_stem(d, role_stems),
                1,
            )
            if len(ctx.selected) == before_he:
                _pick_with_period_preference(
                    lambda d: d.tipo_contenido == "tabla_salarial"
                    and store._is_monetary_table(d)
                    and _HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")
                    and store._matches_role_stem(d, role_stems),
                    1,
                )
        if len(ctx.selected) == before_he:
            _pick_with_period_preference(
                lambda d: d.tipo_contenido == "tabla_salarial"
                and store._is_monetary_table(d)
                and _HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}"),
                1,
            )

    if _t_tbl_count() < ctx.effective_table_quota and target_subsector and role_stems:
        _pick_with_period_preference(
            lambda d: d.tipo_contenido == "tabla_salarial"
            and store._is_monetary_table(d)
            and not store._is_auxiliary_concepts_table(d)
            and store._doc_matches_establishment_subsector(d, target_subsector)
            and store._matches_primary_role_stem(d, role_stems),
            max(0, ctx.effective_table_quota - _t_tbl_count()),
        )

    if _t_tbl_count() < ctx.effective_table_quota and target_subsector:
        _pick_with_period_preference(
            lambda d: d.tipo_contenido == "tabla_salarial"
            and not store._is_auxiliary_concepts_table(d)
            and store._doc_matches_establishment_subsector(d, target_subsector),
            max(0, ctx.effective_table_quota - _t_tbl_count()),
        )

    _pick_with_period_preference(
        lambda d: d.tipo_contenido == "tabla_salarial"
        and not store._is_auxiliary_concepts_table(d)
        and (
            _t_euro_tbl_count() == 0
            or not area_pattern
            or not any(
                _belongs_to_territory(ctx, s, terr_key)
                and store._doc_matches_area(s, area_pattern)
                for s in ctx.selected
            )
            or store._doc_matches_area(d, area_pattern)
        ),
        max(0, ctx.effective_table_quota - _t_tbl_count()),
    )

    has_area_tbl = bool(
        area_pattern
        and any(
            _belongs_to_territory(ctx, s, terr_key)
            and s.tipo_contenido == "tabla_salarial"
            and store._doc_matches_area(s, area_pattern)
            for s in ctx.selected
        )
    )
    _pick_with_period_preference(
        lambda d: d.tipo_contenido == "tabla_salarial"
        and (
            (
                not store._is_auxiliary_concepts_table(d)
                and (
                    _t_euro_tbl_count() == 0
                    or not has_area_tbl
                    or store._doc_matches_area(d, area_pattern)
                )
            )
            or (
                store._is_auxiliary_concepts_table(d)
                and (
                    _t_euro_tbl_count() == 0
                    or (asks_aux_concepts and matches_asked_aux_terms(d))
                )
            )
        ),
        max(0, ctx.effective_table_quota - _t_tbl_count()),
    )


def _select_classification_tables_for_territory(
    ctx: _SelectionState,
    terr_key: str,
    terr_cands: list[RetrievedDocument],
    needs_dual_cls_tables: bool,
    has_separate_extra_pay_table: bool,
    has_separate_concepts_table: bool,
    has_separate_hours_extra_table: bool,
    t_tbl_count_fn: Callable[[], int],
) -> None:
    store = ctx.store
    role_stems = ctx.role_stems
    target_subsector = ctx.target_subsector
    target_tier = ctx.target_tier

    def _has_cls_selected() -> bool:
        return any(
            _belongs_to_territory(ctx, s, terr_key)
            and store._is_classification_level_table(s, ctx.include_seniority_tables)
            for s in ctx.selected
        )

    if target_subsector:
        _pick_documents(
            ctx,
            lambda d: store._is_classification_level_table(d, ctx.include_seniority_tables)
            and store._doc_matches_establishment_subsector(d, target_subsector)
            and store._matches_primary_role_stem(d, role_stems),
            1,
            terr_cands,
        )
        if not _has_cls_selected():
            _pick_documents(
                ctx,
                lambda d: store._is_classification_level_table(d, ctx.include_seniority_tables)
                and store._doc_matches_establishment_subsector(d, target_subsector)
                and store._matches_role_stem(d, role_stems),
                1,
                terr_cands,
            )
        if not _has_cls_selected():
            _pick_documents(
                ctx,
                lambda d: store._is_classification_level_table(d, ctx.include_seniority_tables)
                and store._doc_matches_establishment_subsector(d, target_subsector),
                1,
                terr_cands,
            )

    if not _has_cls_selected():
        _pick_documents(
            ctx,
            lambda d: store._is_classification_level_table(d, ctx.include_seniority_tables)
            and store._matches_primary_role_stem(d, role_stems),
            1,
            terr_cands,
        )
    if not _has_cls_selected():
        _pick_documents(
            ctx,
            lambda d: store._is_classification_level_table(d, ctx.include_seniority_tables)
            and store._matches_role_stem(d, role_stems),
            1,
            terr_cands,
        )
    if not _has_cls_selected():
        _pick_documents(
            ctx,
            lambda d: store._is_classification_level_table(d, ctx.include_seniority_tables),
            1,
            terr_cands,
        )

    reserve_secondary_euro = (
        1
        if (has_separate_extra_pay_table or has_separate_concepts_table or has_separate_hours_extra_table)
        else 0
    )
    if needs_dual_cls_tables and len(ctx.selected) + 1 + reserve_secondary_euro <= ctx.active_budget:
        selected_cls_sections = {
            (s.titulo_o_capitulo.strip(), s.tipo_contenido)
            for s in ctx.selected
            if _belongs_to_territory(ctx, s, terr_key)
            and store._is_classification_level_table(s, ctx.include_seniority_tables)
        }
        if selected_cls_sections:
            def _cls_count() -> int:
                return sum(
                    1
                    for s in ctx.selected
                    if _belongs_to_territory(ctx, s, terr_key)
                    and store._is_classification_level_table(s, ctx.include_seniority_tables)
                )

            if target_tier is not None:
                _pick_documents(
                    ctx,
                    lambda d: store._is_classification_level_table(d, ctx.include_seniority_tables)
                    and (d.titulo_o_capitulo.strip(), d.tipo_contenido) not in selected_cls_sections
                    and store._doc_matches_establishment_tier(d, target_tier[0], target_tier[1]),
                    1,
                    terr_cands,
                )
            if _cls_count() < 2:
                _pick_documents(
                    ctx,
                    lambda d: store._is_classification_level_table(d, ctx.include_seniority_tables)
                    and (d.titulo_o_capitulo.strip(), d.tipo_contenido) not in selected_cls_sections
                    and bool(_ESTAB_CLS_RE.search(f"{d.titulo_o_capitulo} {d.articulo} {d.text[:1500]}")),
                    1,
                    terr_cands,
                )
            if _cls_count() < 2:
                _pick_documents(
                    ctx,
                    lambda d: store._is_classification_level_table(d, ctx.include_seniority_tables)
                    and (d.titulo_o_capitulo.strip(), d.tipo_contenido) not in selected_cls_sections
                    and store._matches_role_stem(d, role_stems),
                    1,
                    terr_cands,
                )
            if _cls_count() < 2:
                _pick_documents(
                    ctx,
                    lambda d: store._is_classification_level_table(d, ctx.include_seniority_tables)
                    and (d.titulo_o_capitulo.strip(), d.tipo_contenido) not in selected_cls_sections,
                    1,
                    terr_cands,
                )

    if not _has_cls_selected():
        _pick_documents(
            ctx,
            lambda d: d.tipo_contenido == "tabla_salarial"
            and not store._is_monetary_table(d)
            and not re.search(r"(?i)pre[áa]mbulo|encabezado|[íi]ndice", d.articulo)
            and bool(
                re.search(
                    r"(?i)\b(?:anexo|nivel|categor|grupo|clasificaci|establec|puesto)\b",
                    f"{d.titulo_o_capitulo} {d.articulo} {d.text[:350]}",
                )
            ),
            max(0, ctx.effective_table_quota - t_tbl_count_fn()),
            terr_cands,
        )


def _select_documents_for_territory(ctx: _SelectionState, terr_key: str) -> None:
    store = ctx.store
    terr_cands = [d for d in ctx.candidates if _belongs_to_territory(ctx, d, terr_key)]
    if not terr_cands:
        return

    prov_euro_tables = [
        d
        for d in terr_cands
        if d.tipo_contenido == "tabla_salarial" and store._is_monetary_table(d)
    ]
    preferred_euro_ids = store._select_preferred_monetary_tables(prov_euro_tables, ctx.explicit_years)
    if not _SPECIAL_REGIME_RE.search(ctx.clean_intent_q):
        pref_pool = (
            [d for d in prov_euro_tables if d.chunk_id in preferred_euro_ids]
            if preferred_euro_ids
            else prov_euro_tables
        )
        general_non_aux = [
            d
            for d in pref_pool
            if not store._is_auxiliary_concepts_table(d)
            and not _SPECIAL_REGIME_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")
        ]
        special_non_aux = [
            d
            for d in prov_euro_tables
            if not store._is_auxiliary_concepts_table(d)
            and _SPECIAL_REGIME_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")
        ]
        if general_non_aux and special_non_aux:
            special_ids = {d.chunk_id for d in special_non_aux}
            ctx.stale_euro_ids.update(special_ids)
            if preferred_euro_ids:
                preferred_euro_ids -= special_ids

    if preferred_euro_ids:
        base_pref_years = [
            store._extract_chunk_year(d)
            for d in prov_euro_tables
            if d.chunk_id in preferred_euro_ids and not store._is_auxiliary_concepts_table(d)
        ]
        pref_min_year = min(
            base_pref_years
            or [store._extract_chunk_year(d) for d in prov_euro_tables if d.chunk_id in preferred_euro_ids],
            default=0,
        )
        ctx.stale_euro_ids.update(
            d.chunk_id for d in prov_euro_tables if d.chunk_id not in preferred_euro_ids
        )
        if pref_min_year > 0:
            ctx.stale_euro_ids.update(
                d.chunk_id
                for d in terr_cands
                if d.tipo_contenido == "anexo_o_disposicion"
                and store._is_monetary_table(d)
                and 0 < store._extract_chunk_year(d) < pref_min_year
            )

    distinct_cls_sections = {
        (d.titulo_o_capitulo.strip(), d.tipo_contenido)
        for d in terr_cands
        if store._is_classification_level_table(d, ctx.include_seniority_tables)
    }
    has_establishment_cls = any(
        store._is_classification_level_table(d, ctx.include_seniority_tables)
        and bool(_ESTAB_CLS_RE.search(f"{d.titulo_o_capitulo} {d.articulo} {d.text[:1500]}"))
        for d in terr_cands
    )
    needs_dual_cls_tables = (
        ctx.is_remuneration_query
        and bool(prov_euro_tables)
        and len(distinct_cls_sections) >= 2
        and has_establishment_cls
    )
    asks_extra_pay = bool(
        re.search(
            r"(?i)pagas?\s+extra(?:ordinaria)?s?|gratificaci[óo]n(?:es)?\s+extraordinaria",
            ctx.clean_intent_q,
        )
    )
    has_separate_extra_pay_table = bool(
        asks_extra_pay
        and len(prov_euro_tables) >= 2
        and any(
            _EXTRA_PAY_TABLE_ROW_RE.search(d.text)
            and (not preferred_euro_ids or d.chunk_id in preferred_euro_ids)
            for d in prov_euro_tables
        )
    )
    asks_hours_extra = bool(re.search(r"(?i)horas?\s+extra(?:ordinaria)?s?", ctx.clean_intent_q))
    has_separate_hours_extra_table = bool(
        ctx.is_remuneration_query
        and asks_hours_extra
        and len(prov_euro_tables) >= 2
        and any(
            _HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")
            and store._is_auxiliary_concepts_table(d)
            and (not preferred_euro_ids or d.chunk_id in preferred_euro_ids)
            for d in prov_euro_tables
        )
    )
    asks_aux_concepts = bool(
        re.search(
            r"(?i)\b(?:plus(?:es)?\s+(?:de\s+|por\s+)?(?:cultural|transporte|altura|asistencia|puntualidad|productividad|convenio|vestuario|ropa|nocturnidad|nocturno|domingos?|festivos?|formaci[óo]n|calzado|idiomas?|residencia|vinculaci[óo]n|smi)|plus\s+nocturno|horas?\s+nocturnas?|salario\s+en\s+especie|(?:complemento|salario)\s+garantizado|garant[íi]a\s+m[íi]nima|complemento\s+(?:lineal(?:\s+de(?:l)?\s+convenio)?|de\s+(?:calzado|formaci[óo]n|residencia|vinculaci[óo]n))|mantenimiento\s+de\s+ropa|limpieza\s+de\s+uniformes?|compensaci[óo]n\s+(?:en\s+met[áa]lico\s+)?de\s+ropa|paga\s+de\s+octubre|bolsa\s+de\s+vacaciones|servicios?\s+extras?(?:ordinarios)?|conceptos?\s+(?:no\s+salariales?|econ[óo]micos?)|domingos?\s+y\s+festivos?|nocturnidad|manutenci[óo]n|calzado|herramientas|[úu]tiles(?:\s+y\s+herramientas)?|ropa\s+de\s+trabajo|seguro\s+de\s+vida|premio\s+(?:de|por)\s+(?:matrimonio|natalidad|nacimiento|jubilaci[óo]n)|quebranto\s+de\s+moneda|alojamiento)\b",
            ctx.clean_intent_q,
        )
    )
    asked_aux_stems = [
        "complemento lineal"
        if re.fullmatch(r"(?i)complemento\s+lineal(?:\s+de(?:l)?\s+convenio)?", tok)
        else (
            "plus convenio"
            if re.fullmatch(r"(?i)plus(?:\s+de)?\s+convenio", tok)
            else tok[:6].lower()
        )
        for tok in re.findall(
            r"(?i)(?:complemento\s+lineal(?:\s+de(?:l)?\s+convenio)?|plus(?:\s+de)?\s+convenio|cultural|transporte|asistencia|puntualidad|productividad|vestuario|ropa|nocturn|manutenci|especie|calzad|uniform|formaci|idioma|herramienta|[úu]tiles|seguro|matrimonio|natalidad|nacimiento|jubilaci|quebranto|alojamiento|doming|festiv|octubr|residen|vinculac|garantiz|garant[íi]a|vacacion|extras|smi)",
            ctx.clean_intent_q,
        )
    ]

    def _matches_asked_aux_terms(doc: RetrievedDocument) -> bool:
        if not asked_aux_stems:
            return True
        body_low = doc.text.split("\n\n", 1)[-1].lower()
        return any(st in body_low for st in asked_aux_stems)

    has_separate_concepts_table = bool(
        ctx.is_remuneration_query
        and asks_aux_concepts
        and len(prov_euro_tables) >= 2
        and any(
            store._is_auxiliary_concepts_table(d)
            and not _HOURS_EXTRA_TBL_RE.search(f"{d.titulo_o_capitulo} {d.articulo}")
            and _matches_asked_aux_terms(d)
            and (not preferred_euro_ids or d.chunk_id in preferred_euro_ids)
            for d in prov_euro_tables
        )
    )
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
    ctx.active_budget = terr_budget
    cls_table_slots = (
        2
        if needs_dual_cls_tables
        else (1 if (distinct_cls_sections and ctx.is_remuneration_query) else 0)
    )
    needed_table_slots = (
        (1 if prov_euro_tables else 0)
        + cls_table_slots
        + (
            1
            if (has_separate_extra_pay_table or has_separate_concepts_table or has_separate_hours_extra_table)
            else 0
        )
    )
    if ctx.needs_tables and needed_table_slots > 0:
        ctx.active_budget = max(len(ctx.selected) + 1, terr_budget - min(needed_table_slots, ctx.effective_table_quota))

    _select_territory_articles(ctx, terr_key, terr_cands, effective_article_quota, asks_extra_pay)
    ctx.active_budget = terr_budget
    if not ctx.needs_tables:
        return

    _select_territory_tables(
        ctx=ctx,
        terr_key=terr_key,
        terr_cands=terr_cands,
        prov_euro_tables=prov_euro_tables,
        preferred_euro_ids=preferred_euro_ids,
        needs_dual_cls_tables=needs_dual_cls_tables,
        has_separate_extra_pay_table=has_separate_extra_pay_table,
        has_separate_concepts_table=has_separate_concepts_table,
        has_separate_hours_extra_table=has_separate_hours_extra_table,
        asks_aux_concepts=asks_aux_concepts,
        matches_asked_aux_terms=_matches_asked_aux_terms,
    )

    if ctx.target_subsector and any(
        _belongs_to_territory(ctx, s, terr_key)
        and s.tipo_contenido == "tabla_salarial"
        and store._is_monetary_table(s)
        and store._doc_matches_establishment_subsector(s, ctx.target_subsector)
        for s in ctx.selected
    ):
        other_subs = [s for s in store._DOC_SUBSECTOR_INCLUDE if s != ctx.target_subsector]
        ctx.stale_euro_ids.update(
            d.chunk_id
            for d in terr_cands
            if d.tipo_contenido == "tabla_salarial"
            and not store._doc_matches_establishment_subsector(d, ctx.target_subsector)
            and any(store._doc_matches_establishment_subsector(d, os_sub) for os_sub in other_subs)
        )

    if ctx.target_tier is not None and any(
        _belongs_to_territory(ctx, s, terr_key)
        and s.tipo_contenido == "tabla_salarial"
        and store._is_monetary_table(s)
        and not store._is_auxiliary_concepts_table(s)
        and store._doc_matches_establishment_tier(s, ctx.target_tier[0], ctx.target_tier[1])
        for s in ctx.selected
    ):
        ctx.stale_euro_ids.update(
            d.chunk_id
            for d in terr_cands
            if d.tipo_contenido == "tabla_salarial"
            and store._is_monetary_table(d)
            and not store._is_auxiliary_concepts_table(d)
            and store._doc_declares_conflicting_establishment_tier(d, ctx.target_tier[0], ctx.target_tier[1])
        )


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
        lambda d: (ctx.needs_tables or d.tipo_contenido != "tabla_salarial")
        and d.chunk_id not in ctx.stale_euro_ids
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
    effective_rerank_query = (rerank_query or query).strip()
    reranked_candidates = _run_cohere_rerank(
        store=store,
        unique_candidates=unique_candidates,
        effective_rerank_query=effective_rerank_query,
        use_cohere_rerank=use_cohere_rerank,
        usage_out=usage_out,
    )

    norm_territorios = list(dict.fromkeys(t.lower().strip() for t in territorios if t and t.strip()))
    if not norm_territorios:
        return _select_state_only_documents(reranked_candidates, final_top_k)

    clean_intent_q = store._clean_intent_query(query, effective_rerank_query, role_context=role_context)
    explicit_years = [2000 + int(m.group(1)) for m in re.finditer(r"\b2\.?0(2[3-9])\b", clean_intent_q)]
    is_remuneration_query = (
        store._is_remuneration_query(clean_intent_q)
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
            store._needs_table_retrieval(query, effective_rerank_query, role_context=role_context)
            or include_seniority_tables
        )

    is_massive_comp, effective_table_quota, total_budget = _compute_selection_budgets(
        norm_territorios=norm_territorios,
        final_top_k=final_top_k,
        needs_tables=needs_tables,
    )
    if len(norm_territorios) == 1 and len(reranked_candidates) <= total_budget:
        if not needs_tables:
            return [d for d in reranked_candidates if d.tipo_contenido != "tabla_salarial"][:total_budget]
        return reranked_candidates[:total_budget]

    role_stems = store._resolve_role_stems_for_docs(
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
        area_pattern=store._extract_aleh_area_pattern(role_context),
        target_subsector=store._extract_query_establishment_subsector(clean_intent_q),
        target_tier=store._extract_query_establishment_tier(clean_intent_q),
        aspectos_a_resolver=aspectos_a_resolver,
        chunk_territories=chunk_territories,
        candidates=reranked_candidates,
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
    ctx.selected.sort(key=lambda d: d.rerank_score or 0.0, reverse=True)
    return ctx.selected
