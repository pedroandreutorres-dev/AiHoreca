"""Recuperación paralela 3-capas y resolución de remisiones cruzadas (`N3 · retrieve_context`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import time
from typing import Any, Callable, Optional

from src.config import (
    MASSIVE_COMPARISON_BATCH_THRESHOLD,
    RETRIEVAL_FINAL_TOP_K,
    RETRIEVAL_TOP_K_PER_LAYER,
)
from src.domain.territories import AUTONOMOUS_COMMUNITY_EXPANSION, normalize_text
from src.graph.router import clone_telemetry
from src.graph.state import LegalGraphState, RoutePlan
from src.retrieval import table_classifier as tc
from src.retrieval.schemas import RetrievedDocument
from src.retrieval.vector_store import AiHorecaVectorStore

ORDINAL_REF_MAP: dict[str, str] = {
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

DISP_SUBTYPE_CANON: dict[str, str] = {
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


def canon_ordinal_token(raw_tok: str) -> str:
    clean = re.sub(r"[ºª.]", "", (raw_tok or "").strip().lower())
    if clean in ORDINAL_REF_MAP:
        return ORDINAL_REF_MAP[clean]
    m_num = re.fullmatch(r"(\d+)[a-z]?", clean)
    return m_num.group(1) if m_num else clean


def doc_matches_territory_key(doc: RetrievedDocument, terr_key: str) -> bool:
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


def canonicalize_legal_ref(ref_type: str, raw_match: str) -> str:
    """Normaliza referencias cruzadas internas ES/CA/GL/EU."""
    flat = re.sub(r"\s+", " ", normalize_text(raw_match)).strip(" .,:;()")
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
                return f"disposicion {DISP_SUBTYPE_CANON.get(m.group(1), m.group(1))} {canon_ordinal_token(m.group(2))}".strip()
            raw_sub = (m.group(4) or m.group(5) or "").strip()
            raw_ord = (m.group(3) or m.group(6) or "1").strip()
            return f"disposicion {DISP_SUBTYPE_CANON.get(raw_sub, raw_sub)} {canon_ordinal_token(raw_ord)}".strip()
    return flat


def doc_covers_cross_ref(doc: RetrievedDocument, ref: dict[str, str]) -> bool:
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
    surface = normalize_text(f"{doc.titulo_o_capitulo} | {doc.articulo} | {heading_line}")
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
            lambda m: canonicalize_legal_ref("disposicion", m.group(0)),
            surface,
        )
        return bool(re.search(rf"(?<!\w){re.escape(ref_label)}(?!\w)", surface_disp))

    return bool(re.search(rf"(?<!\w){re.escape(ref_label)}(?!\w)", surface))


def extract_missing_cross_refs(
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
        terr_docs = [d for d in selected_docs if doc_matches_territory_key(d, terr)]
        max_terr_score = max(((d.rerank_score or 0.0) for d in terr_docs), default=0.0)
        branch_terr_count = sum(1 for bd in branch_docs if doc_matches_territory_key(bd, terr)) if branch_docs else 0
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
            and not any(tok in normalize_text(d.articulo) for tok in ("preambulo", "encabezado", "indice"))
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
                norm_label = canonicalize_legal_ref(ref_type, raw_match)
                if not norm_label or any(doc_covers_cross_ref(td, {"ref_type": ref_type, "ref_label": norm_label}) for td in terr_docs):
                    continue
                dedup_key = (terr, ref_type, norm_label)
                if dedup_key not in seen_keys:
                    seen_keys.add(dedup_key)
                    missing_refs.append({"territorio": terr, "ref_type": ref_type, "ref_label": norm_label, "raw_label": raw_match})
                    per_terr_added += 1

    return missing_refs[:3]


def build_retrieval_queries(plan: RoutePlan) -> tuple[str, str, Optional[str]]:
    """Construye en CPU la query de búsqueda híbrida, rerank y contexto del puesto sin keyword-stuffing."""
    effective_query = (plan.effective_query or "").strip()
    role_parts = [p for p in (plan.oficio, plan.categoria_aleh, plan.area_aleh) if p]
    role_context = " | ".join(role_parts) if (plan.requiere_puesto is not False and role_parts) else None
    rerank_query = f"{effective_query} ({role_context})" if role_context else effective_query

    eff_low = normalize_text(effective_query)
    extra_aspects = [a for a in plan.aspectos if a and normalize_text(a) not in eff_low]
    enriched_parts = [effective_query, *extra_aspects[:3]]
    if role_context:
        enriched_parts.append(role_context)
    enriched_query = " ".join(p for p in enriched_parts if p).strip() or effective_query
    return enriched_query, rerank_query, role_context


def fetch_parallel_candidates(
    vector_store: AiHorecaVectorStore,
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
        docs = vector_store.retrieve_state_layer_candidates(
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
        docs = vector_store.retrieve_territory_candidates(
            query=enriched_query,
            provincia=terr,
            top_k_per_layer=RETRIEVAL_TOP_K_PER_LAYER,
            use_cohere_rerank=True,
            role_context=role_context,
            usage_out=local_usage,
            topic_source_query=rerank_query,
            aspectos_a_resolver=list(plan.aspectos),
            requiere_tablas_salariales=plan.requiere_tablas,
            subsector_hint=plan.subsector,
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


def resolve_cross_ref_hop(
    vector_store: AiHorecaVectorStore,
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

    missing_refs = extract_missing_cross_refs(
        selected_docs=selected_docs,
        territorios=list(plan.territorios),
        enriched_query=enriched_query,
        role_context=role_context,
        requiere_tablas_salariales=plan.requiere_tablas,
        branch_docs=branch_docs,
    )
    if not missing_refs:
        return selected_docs, 0, []

    split_territories = vector_store.get_split_subsector_territories()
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
            and doc_matches_territory_key(bdoc, terr)
            and (ref_type == "low_coverage" or doc_covers_cross_ref(bdoc, ref))
        ][:2]

        if not found_for_ref:
            target_query = (
                ref.get("query_hint") or enriched_query
                if ref_type == "low_coverage"
                else f"{raw_or_label} {terr} {enriched_query[:80]}".strip()
            )
            subsector = (
                tc.extract_query_agreement_subsector(
                    plan.effective_query,
                    role_context=role_context,
                    subsector_hint=plan.subsector,
                )
                if terr in split_territories
                else None
            )
            hits = vector_store.hybrid_search(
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
                if h.chunk_id not in seen_ids and (ref_type == "low_coverage" or doc_covers_cross_ref(h, ref)):
                    found_for_ref.append(h.model_copy(update={"matched_territorio": terr}))
                    if len(found_for_ref) >= 2:
                        break

        for doc_add in found_for_ref:
            if doc_add.chunk_id not in seen_ids and len(added_docs) < 3:
                added_docs.append(doc_add)
                seen_ids.add(doc_add.chunk_id)

    return selected_docs + added_docs, 1, hop_usage


def execute_retrieve_context(
    vector_store: AiHorecaVectorStore,
    state: LegalGraphState,
    config: Optional[Any] = None,
) -> LegalGraphState:
    """Nodo N3 (`retrieve_context`): recuperación paralela 3-capas + rerank Cohere + salto <=1."""
    t0 = time.perf_counter()
    plan = state.get("plan") or RoutePlan()
    telemetry = clone_telemetry(state)
    enriched_query, rerank_query, role_context = build_retrieval_queries(plan)

    configurable = (config or {}).get("configurable", {}) if isinstance(config, dict) else {}
    on_progress = configurable.get("on_progress")

    branch_docs, fetch_usage = fetch_parallel_candidates(
        vector_store,
        plan=plan,
        enriched_query=enriched_query,
        rerank_query=rerank_query,
        role_context=role_context,
        on_progress=on_progress,
    )

    rerank_usage: list[dict[str, Any]] = []
    selected_docs = (
        vector_store.rerank_and_select_by_territory(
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
            subsector_hint=plan.subsector,
        )
        if branch_docs
        else []
    )

    final_docs, hop_used, hop_usage = resolve_cross_ref_hop(
        vector_store,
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
