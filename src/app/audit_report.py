"""Formateo de transcripciones de sesión y renderizado del informe diario de auditoría (`src/app/audit_report.py`)."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sqlite3
from typing import Any, Optional

from src.app.pricing import (
    PricingCatalog,
    TurnCostBreakdown,
    compute_turn_cost,
    load_pricing_catalog,
    resolve_model_rate,
)
from src.config import (
    PAID_TIER_FLASH_SYNTHESIS_MODEL,
    PAID_TIER_LITE_ROUTER_MODEL,
    PAID_TIER_LITE_SYNTHESIS_MODEL,
    SESSION_RETENTION_DAYS,
)
from src.graph.state import TurnUsageSummary

FEEDBACK_POSITIVE = "OK"
FEEDBACK_NEGATIVE = "KO"
FEEDBACK_NONE = "SIN_VOTO"


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _turn_metrics(t: sqlite3.Row) -> dict[str, Any]:
    row_keys = set(t.keys())
    audit = _parse_json_dict(t["audit_json"] if "audit_json" in row_keys else "{}")
    timings = _parse_json_dict(t["timings_json"] if "timings_json" in row_keys else "{}")
    models = _parse_json_dict(t["models_json"] if "models_json" in row_keys else "{}")
    usage_raw = _parse_json_dict(t["usage_json"] if "usage_json" in row_keys else "{}")
    try:
        usage = TurnUsageSummary.model_validate(usage_raw) if usage_raw else TurnUsageSummary()
    except Exception:
        usage = TurnUsageSummary()

    territorios_norm = usage_raw.get("territorios_normalizados") or []
    if not isinstance(territorios_norm, list):
        territorios_norm = []
    if not territorios_norm and t["territorio"]:
        territorios_norm = [p.strip() for p in str(t["territorio"]).split(",") if p.strip()]

    return {
        "audit": audit,
        "timings": timings,
        "models": models,
        "usage": usage,
        "has_usage_telemetry": bool(usage.steps or usage.total_tokens or usage.embedding_calls or usage.cohere_calls),
        "retrieval_hop": int(usage_raw.get("retrieval_hop") or 0),
        "audit_retry_count": int(usage_raw.get("audit_retry_count") or 0),
        "territorios_norm": territorios_norm,
        "provincia_detectada": usage_raw.get("provincia_detectada"),
        "latency_ms": round(sum(float(v) for v in timings.values()), 1),
        "unverified": audit.get("unverified_numbers") or [],
        "passed": bool(audit.get("passed", True)),
        "feedback": t["user_feedback"] or FEEDBACK_NONE,
    }


def _feedback_icon(fb: str) -> str:
    return {"OK": "👍 OK", "KO": "👎 KO"}.get(fb, "Sin voto")


def archive_session_transcripts(
    db_path: Path,
    archive_dir: Path,
    pricing_catalog: Optional[PricingCatalog] = None,
) -> int:
    """Exporta y actualiza la transcripción completa y legible de cada sesión en disco."""
    if not db_path.exists():
        return 0

    catalog = pricing_catalog or load_pricing_catalog(fetch_live=False)
    archive_dir.mkdir(parents=True, exist_ok=True)
    archived_count = 0

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        sessions = conn.execute("SELECT * FROM sessions ORDER BY created_at ASC").fetchall()

        for s in sessions:
            sid = s["session_id"]
            created = s["created_at"] or ""
            date_prefix = created[:10] if len(created) >= 10 else "sin_fecha"
            safe_sid = sid.replace("/", "_").replace("\\", "_")
            out_file = archive_dir / f"{date_prefix}_{safe_sid}.txt"

            turns = conn.execute(
                "SELECT * FROM session_turns WHERE session_id = ? ORDER BY turn_index ASC",
                (sid,),
            ).fetchall()

            n_ok = sum(1 for t in turns if t["user_feedback"] == FEEDBACK_POSITIVE)
            n_ko = sum(1 for t in turns if t["user_feedback"] == FEEDBACK_NEGATIVE)

            turn_costs: list[tuple[sqlite3.Row, dict[str, Any], TurnCostBreakdown]] = []
            sess_real_usd = 0.0
            sess_lite_usd = 0.0
            sess_flash_usd = 0.0
            for t in turns:
                m = _turn_metrics(t)
                tc = compute_turn_cost(m["usage"], catalog) if m["has_usage_telemetry"] else TurnCostBreakdown()
                sess_real_usd += tc.coste_total_real_usd
                sess_lite_usd += tc.coste_total_tier_lite_usd
                sess_flash_usd += tc.coste_total_tier_flash_usd
                turn_costs.append((t, m, tc))

            lines: list[str] = [
                "=" * 80,
                f"SESIÓN: {sid}",
                f"TÍTULO: {s['title']}",
                f"INICIO: {s['created_at']} | ÚLTIMA ACTIVIDAD: {s['updated_at']}",
                f"TERRITORIO: {s['active_territorio'] or 'No fijado'} | "
                f"OFICIO: {s['active_oficio_coloquial'] or 'No fijado'} | "
                f"CATEGORÍA ALEH: {s['active_categoria_aleh'] or 'No fijado'}",
                f"TOTAL TURNOS: {len(turns)} | FEEDBACK ACUMULADO: 👍 {n_ok} / 👎 {n_ko}",
                f"COSTE ESTIMADO API PAGO (fuente={catalog.source}): "
                f"Real ${sess_real_usd:.5f} | Tier Lite ${sess_lite_usd:.5f} | Tier Flash ${sess_flash_usd:.5f}",
                f"CADUCIDAD: se elimina {SESSION_RETENTION_DAYS} días después de la última actividad.",
                "=" * 80,
                "",
            ]

            for t, m, tc in turn_costs:
                models = m["models"]
                u: TurnUsageSummary = m["usage"]
                v_count = len(m["audit"].get("verified_numbers") or []) + len(
                    m["audit"].get("derived_numbers") or []
                )
                feedback_str = _feedback_icon(m["feedback"])
                if t["feedback_at"]:
                    feedback_str += f" ({t['feedback_at']})"

                turn_lines = [
                    f"[Turno {t['turn_index']} - {t['timestamp']}]",
                    f"Usuario: {t['user_query']}",
                    f"(Efectiva: {t['effective_query']} | Intención: {t['intent']} | Ruta: {t['route_decision']})",
                    "",
                    f"Asistente (Modelo síntesis: {models.get('synthesize_response') or models.get('legal_synthesis_and_audit', 'n/d')}):",
                    t["final_response"],
                    "",
                    f"Feedback usuario: {feedback_str}",
                    f"Métricas turno: Latencia {m['latency_ms']} ms | Auditoría numérica: "
                    f"{'APROBADO' if m['passed'] else 'CON INCIDENCIAS'} "
                    f"({v_count} verificados, {len(m['unverified'])} no verificados)",
                ]
                if m["has_usage_telemetry"]:
                    turn_lines.append(
                        f"Tokens turno: Input {u.input_tokens:,} | Output {u.output_tokens:,} | "
                        f"Thoughts {u.thoughts_tokens:,} | Cache {u.cached_tokens:,} | Total {u.total_tokens:,}"
                    )
                    turn_lines.append(
                        f"APIs turno: LLM {u.llm_calls} calls (failovers {u.llm_failovers}) | "
                        f"Embeddings {u.embedding_calls} calls ({u.embedding_cache_hits} cache_hit, {u.embedding_chars:,} chars) | "
                        f"Cohere {u.cohere_calls} calls ({u.cohere_search_units} search_units, {u.cohere_docs_reranked} docs) | "
                        f"B2 hops {m['retrieval_hop']} | A1 retries {m['audit_retry_count']}"
                    )
                    turn_lines.append(
                        f"Coste estimado turno (API pago): Real ${tc.coste_total_real_usd:.5f} | "
                        f"Tier Lite ${tc.coste_total_tier_lite_usd:.5f} | Tier Flash ${tc.coste_total_tier_flash_usd:.5f} "
                        f"(Gemini ${tc.coste_gemini_real_usd:.5f}, Emb ${tc.coste_embeddings_usd:.5f}, Cohere ${tc.coste_cohere_usd:.5f})"
                    )
                    if u.steps:
                        turn_lines.append("Detalle paso a paso:")
                        for s_idx, s in enumerate(u.steps, start=1):
                            err_part = f" | error={s.error_detail}" if s.error_detail else ""
                            turn_lines.append(
                                f"  {s_idx}. [{s.step}] {s.provider}/{s.model or '-'} ({s.status}): "
                                f"in={s.input_tokens:,}, out={s.output_tokens:,}, thoughts={s.thoughts_tokens:,}, "
                                f"cache={s.cached_tokens:,}, total={s.total_tokens:,}, api_calls={s.api_calls}, "
                                f"cache_hit={s.cache_hit}, chars={s.chars}, search_units={s.search_units}, "
                                f"docs={s.docs_reranked}, latency={s.latency_ms}ms{err_part}"
                            )
                else:
                    turn_lines.append("Tokens turno: sin telemetría detallada (turno previo a Bloque D)")

                turn_lines.extend(["-" * 80, ""])
                lines.extend(turn_lines)

            out_file.write_text("\n".join(lines), encoding="utf-8")
            archived_count += 1
    finally:
        conn.close()

    return archived_count


def render_daily_audit_markdown(
    *,
    reports_dir: Path,
    now_local: datetime,
    force_all: bool,
    last_turn_id: int,
    max_id: int,
    n_new: int,
    late_entries: list[dict[str, Any]],
    sessions_involved: set[str],
    feedback_count: dict[str, int],
    satisfaction: str,
    avg_lat: float,
    p95_lat: float,
    unverified_total: int,
    total_input_tokens: int,
    total_output_tokens: int,
    total_thoughts_tokens: int,
    total_cached_tokens: int,
    total_tokens: int,
    avg_tokens_per_turn: float,
    avg_tokens_rag: float,
    p95_tokens_per_turn: int,
    total_llm_calls: int,
    total_llm_failovers: int,
    total_429: int,
    total_503_504: int,
    total_truncated: int,
    total_other_failovers: int,
    total_embedding_calls: int,
    total_embedding_cache_hits: int,
    total_embedding_chars: int,
    total_cohere_calls: int,
    total_cohere_search_units: int,
    total_cohere_docs_reranked: int,
    intents_count: dict[str, int],
    routes_count: dict[str, int],
    territorios_count: dict[str, int],
    short_circuits_count: int,
    rag_turns_count: int,
    a1_retry_turns: int,
    a1_recovered_turns: int,
    b2_hop_turns: int,
    multi_territory_turns: int,
    model_stats: dict[tuple[str, str], dict[str, Any]],
    stage_stats: dict[str, dict[str, Any]],
    catalog: PricingCatalog,
    turn_tokens_with_usage: list[int],
    total_cost_real_usd: float,
    total_cost_gemini_real_usd: float,
    total_cost_embeddings_usd: float,
    total_cost_cohere_usd: float,
    total_cost_tier_lite_usd: float,
    total_cost_tier_flash_usd: float,
    session_batch_costs: dict[str, dict[str, Any]],
    per_turn_usage_rows: list[tuple[Any, dict[str, Any]]],
    unsupported_prov_counts: dict[str, int],
    flagged: list[dict[str, Any]],
) -> Path:
    """Construye y escribe el informe Markdown diario de auditoría de telemetría."""
    md: list[str] = [
        f"## Ejecución {now_local.strftime('%H:%M')} (Europe/Madrid)",
        "",
        f"- **Turnos nuevos auditados**: {n_new}"
        + (f" (IDs `{last_turn_id + 1}`–`{max_id}`)" if n_new else ""),
        f"- **Votos tardíos sobre turnos ya auditados**: {len(late_entries)}",
        f"- **Sesiones involucradas**: {len(sessions_involved)}",
        f"- **Feedback (turnos nuevos)**: 👍 {feedback_count[FEEDBACK_POSITIVE]} | "
        f"👎 {feedback_count[FEEDBACK_NEGATIVE]} | Sin voto: {feedback_count[FEEDBACK_NONE]} "
        f"| Satisfacción sobre votados: {satisfaction}",
        f"- **Latencia**: media {avg_lat} ms | P95 {p95_lat} ms",
        f"- **Cifras no verificadas por el auditor numérico**: {unverified_total}",
        f"- **Consumo de tokens (server `usage_metadata`)**: Entrada `{total_input_tokens:,}` | "
        f"Salida `{total_output_tokens:,}` | Thoughts `{total_thoughts_tokens:,}` | "
        f"Cache `{total_cached_tokens:,}` | **Total `{total_tokens:,}`**",
        f"- **Promedio / P95 por turno con telemetría**: media `{avg_tokens_per_turn:,.1f}` tok/turno | "
        f"media turnos RAG `{avg_tokens_rag:,.1f}` tok/turno | P95 `{p95_tokens_per_turn:,}` tok/turno",
        f"- **Llamadas API reales**: LLM `{total_llm_calls}` (failovers `{total_llm_failovers}`: "
        f"429=`{total_429}`, 503/504=`{total_503_504}`, truncados=`{total_truncated}`, otros=`{total_other_failovers}`) | "
        f"Embeddings `{total_embedding_calls}` calls (`{total_embedding_cache_hits}` cache_hit, `{total_embedding_chars:,}` chars) | "
        f"Cohere `{total_cohere_calls}` calls (`{total_cohere_search_units}` search_units, `{total_cohere_docs_reranked}` docs)",
        "",
    ]

    if n_new:
        md.extend(["### Distribución", "", "| Dimensión | Valor | Turnos |", "|---|---|---|"])
        for k, v in sorted(intents_count.items(), key=lambda x: -x[1]):
            md.append(f"| Intención | `{k}` | {v} |")
        for k, v in sorted(routes_count.items(), key=lambda x: -x[1]):
            md.append(f"| Ruta | `{k}` | {v} |")
        for k, v in sorted(territorios_count.items(), key=lambda x: -x[1]):
            md.append(f"| Territorio | {k} | {v} |")
        md.append("")

        embed_total_reqs = total_embedding_calls + total_embedding_cache_hits
        embed_hit_pct = round(100 * total_embedding_cache_hits / embed_total_reqs, 1) if embed_total_reqs else 0.0
        short_pct = round(100 * short_circuits_count / n_new, 1)
        rag_pct = round(100 * rag_turns_count / n_new, 1)
        md.extend([
            "### Eficiencia del grafo y fiabilidad API",
            "",
            f"- **Cortocircuitos deterministas** (`block_out_of_scope` + `ask_clarification`): {short_circuits_count}/{n_new} ({short_pct}%) | **RAG completo**: {rag_turns_count}/{n_new} ({rag_pct}%)",
            f"- **Guardrail A1 (autocorrección)**: {a1_retry_turns} turnos con reintento ({a1_recovered_turns} recuperados con auditoría aprobada)",
            f"- **Expansión B2 (2º salto por remisiones)**: {b2_hop_turns} turnos con salto dirigido | **Consultas multi-territorio**: {multi_territory_turns}",
            f"- **Caché single-flight de embeddings**: {total_embedding_cache_hits}/{embed_total_reqs} hits ({embed_hit_pct}% ahorro de llamadas `gemini-embedding-001`)",
            "",
        ])

        if model_stats:
            md.extend([
                "### Consumo por modelo y proveedor",
                "",
                "| Proveedor | Modelo | API Calls | OK | Cache Hit | Fallos (429 / 503-504 / Trunc / Otros) | Entrada (tok) | Salida (tok) | Thoughts (tok) | Cache (tok) | Total (tok) | Extra (Chars / Search Units) |",
                "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
            ])
            for (prov, mod_name), st_m in sorted(
                model_stats.items(),
                key=lambda x: (-x[1]["total_tokens"], -x[1]["api_calls"], x[0][0], x[0][1]),
            ):
                fails_str = f"{st_m['fail_429']} / {st_m['fail_503_504']} / {st_m['fail_trunc']} / {st_m['fail_other']}"
                extra_parts: list[str] = []
                if st_m["chars"]:
                    extra_parts.append(f"{st_m['chars']:,} chars")
                if st_m["search_units"]:
                    extra_parts.append(f"{st_m['search_units']} units ({st_m['docs_reranked']} docs)")
                extra_str = ", ".join(extra_parts) if extra_parts else "—"
                md.append(
                    f"| `{prov}` | `{mod_name}` | {st_m['api_calls']} | {st_m['ok']} | {st_m['cache_hits']} | "
                    f"{fails_str} | {st_m['input_tokens']:,} | {st_m['output_tokens']:,} | "
                    f"{st_m['thoughts_tokens']:,} | {st_m['cached_tokens']:,} | {st_m['total_tokens']:,} | {extra_str} |"
                )
            md.append("")

        if stage_stats:
            md.extend([
                "### Consumo por etapa / paso del grafo",
                "",
                "| Etapa (`step`) | Eventos | API Calls | Cache Hits | Errores | Entrada (tok) | Salida (tok) | Thoughts (tok) | Total (tok) | Latencia media (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for step_key, st_s in sorted(
                stage_stats.items(),
                key=lambda x: (-x[1]["total_tokens"], -x[1]["api_calls"], x[0]),
            ):
                avg_step_ms = (
                    round(sum(st_s["latencies"]) / len(st_s["latencies"]), 1)
                    if st_s["latencies"]
                    else 0.0
                )
                md.append(
                    f"| `{step_key}` | {st_s['events']} | {st_s['api_calls']} | {st_s['cache_hits']} | "
                    f"{st_s['errors']} | {st_s['input_tokens']:,} | {st_s['output_tokens']:,} | "
                    f"{st_s['thoughts_tokens']:,} | {st_s['total_tokens']:,} | {avg_step_ms} |"
                )
            md.append("")

        r_lr = resolve_model_rate(catalog, PAID_TIER_LITE_ROUTER_MODEL)
        r_ls = resolve_model_rate(catalog, PAID_TIER_LITE_SYNTHESIS_MODEL)
        r_fs = resolve_model_rate(catalog, PAID_TIER_FLASH_SYNTHESIS_MODEL)
        r_em = resolve_model_rate(catalog, "gemini-embedding-001")
        n_telem = len(turn_tokens_with_usage)
        avg_lite_turn = (total_cost_tier_lite_usd / n_telem) if n_telem else 0.0
        avg_flash_turn = (total_cost_tier_flash_usd / n_telem) if n_telem else 0.0
        n_sess_batch = max(1, len(session_batch_costs))
        avg_lite_sess = total_cost_tier_lite_usd / n_sess_batch
        avg_flash_sess = total_cost_tier_flash_usd / n_sess_batch
        md.extend([
            "### Estimación de costes en API de pago (Unit Economics)",
            "",
            f"- **Fuente tarifas**: `{catalog.source}` (vigencia `{catalog.as_of_date}`, cambio `1 USD = {catalog.usd_to_eur} EUR`)",
            f"- **Tarifas comprobadas (1M tok)**: Router `{PAID_TIER_LITE_ROUTER_MODEL}` (`${r_lr.input_per_1m if r_lr else 0:.2f}` in / `${r_lr.output_per_1m if r_lr else 0:.2f}` out) · "
            f"Síntesis Lite `{PAID_TIER_LITE_SYNTHESIS_MODEL}` (`${r_ls.input_per_1m if r_ls else 0:.2f}` in / `${r_ls.output_per_1m if r_ls else 0:.2f}` out) · "
            f"Síntesis Flash `{PAID_TIER_FLASH_SYNTHESIS_MODEL}` (`${r_fs.input_per_1m if r_fs else 0:.2f}` in / `${r_fs.output_per_1m if r_fs else 0:.2f}` out) · "
            f"Embeddings (`${r_em.input_per_1m if r_em else 0.15:.2f}`) · Cohere Rerank (`${catalog.cohere_usd_per_1k_units:.2f}` / 1k units)",
            f"- **Coste total del lote (real modelos ejecutados)**: **`${total_cost_real_usd:.5f} USD`** (`{total_cost_real_usd * catalog.usd_to_eur:.5f} €`) "
            f"— Gemini LLM `${total_cost_gemini_real_usd:.5f}` | Embeddings `${total_cost_embeddings_usd:.5f}` | Cohere `${total_cost_cohere_usd:.5f}`",
            f"- **Simulación Stack Tier Lite (`3.1-flash-lite` + `3.5-flash-lite`)**: **`${total_cost_tier_lite_usd:.5f} USD`** (`{total_cost_tier_lite_usd * catalog.usd_to_eur:.5f} €`) "
            f"· media `{avg_lite_turn:.5f} USD/turno` (`${avg_lite_sess * 1000:.2f} / 1.000 conv.` similares)",
            f"- **Simulación Stack Tier Flash (`3.1-flash-lite` + `3.8-flash`)**: **`${total_cost_tier_flash_usd:.5f} USD`** (`{total_cost_tier_flash_usd * catalog.usd_to_eur:.5f} €`) "
            f"· media `{avg_flash_turn:.5f} USD/turno` (`${avg_flash_sess * 1000:.2f} / 1.000 conv.` similares)",
            "",
            "| Sesión | Turnos | Tokens | Cohere Units | Real (USD) | Tier Lite (USD / EUR) | Tier Flash (USD / EUR) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for s_id, sb in sorted(session_batch_costs.items(), key=lambda x: -x[1]["lite_usd"]):
            md.append(
                f"| `{s_id}` | {sb['turnos']} | {sb['tokens']:,} | {sb['cohere_units']} | "
                f"${sb['real_usd']:.5f} | ${sb['lite_usd']:.5f} / €{sb['lite_usd'] * catalog.usd_to_eur:.5f} | "
                f"${sb['flash_usd']:.5f} / €{sb['flash_usd'] * catalog.usd_to_eur:.5f} |"
            )
        md.append("")
        radar = catalog.radar
        if radar.needs_attention:
            md.append("**Alertas del radar oficial de modelos y tarifas:**")
            if radar.price_changes:
                md.append(f"- Cambios de tarifa detectados: `{', '.join(radar.price_changes)}`")
            if radar.deprecated_configured_models:
                md.append(f"- Modelos en `config.py` deprecados o ausentes: `{', '.join(radar.deprecated_configured_models)}`")
            if radar.upcoming_price_changes:
                md.append(f"- Subidas programadas próximas: `{'; '.join(radar.upcoming_price_changes)}`")
            if radar.new_models:
                md.append(f"- Modelos nuevos en doc oficial: `{', '.join(radar.new_models)}`")
            if radar.removed_models:
                md.append(f"- Modelos retirados del catálogo oficial: `{', '.join(radar.removed_models)}`")
            md.append("")

        if turn_tokens_with_usage:
            top_turns = sorted(
                ((t, m) for t, m in per_turn_usage_rows if m["has_usage_telemetry"]),
                key=lambda pair: -pair[1]["usage"].total_tokens,
            )[:5]
            md.extend([
                "### Top 5 consultas por consumo total de tokens",
                "",
                "| Turn ID | Sesión | Turno | Ruta | Entrada (tok) | Salida (tok) | Total (tok) | LLM Calls | Consulta |",
                "|---:|---|---:|---|---:|---:|---:|---:|---|",
            ])
            for top_t, top_m in top_turns:
                tu = top_m["usage"]
                q_prev = top_t["user_query"].replace("|", "/").replace("\n", " ")[:75]
                md.append(
                    f"| {top_t['id']} | `{top_t['session_id']}` | {top_t['turn_index']} | `{top_t['route_decision']}` | "
                    f"{tu.input_tokens:,} | {tu.output_tokens:,} | {tu.total_tokens:,} | {tu.llm_calls} | {q_prev} |"
                )
            md.append("")

        if unsupported_prov_counts:
            md.extend([
                "### Demanda no cubierta (`UNSUPPORTED_PROVINCE`)",
                "",
                "| Provincia / territorio solicitado | Consultas |",
                "|---|---:|",
            ])
            for prov_name, cnt in sorted(unsupported_prov_counts.items(), key=lambda x: (-x[1], x[0])):
                md.append(f"| {prov_name} | {cnt} |")
            md.append("")

        md.extend(["### Desglose detallado de tokens paso a paso por consulta", ""])
        for row_t, row_m in per_turn_usage_rows:
            u_t: TurnUsageSummary = row_m["usage"]
            q_prev = row_t["user_query"].replace("\n", " ").strip()
            if len(q_prev) > 140:
                q_prev = q_prev[:137] + "…"
            md.append(
                f"#### Turno {row_t['turn_index']} · `turn_id={row_t['id']}` · sesión `{row_t['session_id']}` "
                f"(`{row_t['intent']}` → `{row_t['route_decision']}`)"
            )
            md.append(f"- **Pregunta**: \"{q_prev}\"")
            if row_m["has_usage_telemetry"]:
                md.append(
                    f"- **Totales del turno**: Entrada `{u_t.input_tokens:,}` | Salida `{u_t.output_tokens:,}` | "
                    f"Thoughts `{u_t.thoughts_tokens:,}` | Cache `{u_t.cached_tokens:,}` | "
                    f"**Total `{u_t.total_tokens:,}`** | LLM `{u_t.llm_calls}` calls (failovers `{u_t.llm_failovers}`) | "
                    f"Embeddings `{u_t.embedding_calls}` (`{u_t.embedding_cache_hits}` cache_hit, `{u_t.embedding_chars:,}` chars) | "
                    f"Cohere `{u_t.cohere_calls}` (`{u_t.cohere_search_units}` search_units, `{u_t.cohere_docs_reranked}` docs) | "
                    f"B2 hops `{row_m['retrieval_hop']}` | A1 retries `{row_m['audit_retry_count']}` | Latencia `{row_m['latency_ms']} ms`"
                )
                if u_t.steps:
                    md.extend([
                        "",
                        "| # | Paso | Proveedor | Modelo | Estado | Entrada (tok) | Salida (tok) | Thoughts (tok) | Cache (tok) | Total (tok) | Calls / Hit / Extra | Latencia (ms) |",
                        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---|---:|",
                    ])
                    for st_idx, st_ev in enumerate(u_t.steps, start=1):
                        extra_items = [f"calls={st_ev.api_calls}"]
                        if st_ev.cache_hit:
                            extra_items.append("cache_hit=True")
                        if st_ev.chars:
                            extra_items.append(f"{st_ev.chars:,} chars")
                        if st_ev.search_units:
                            extra_items.append(f"{st_ev.search_units} units/{st_ev.docs_reranked} docs")
                        if st_ev.attempt > 1:
                            extra_items.append(f"intento={st_ev.attempt}")
                        if st_ev.error_detail:
                            err_clean = st_ev.error_detail.replace("|", "/").replace("\n", " ")[:45]
                            extra_items.append(f"err={err_clean}")
                        md.append(
                            f"| {st_idx} | `{st_ev.step}` | `{st_ev.provider}` | `{st_ev.model or '-'}` | `{st_ev.status}` | "
                            f"{st_ev.input_tokens:,} | {st_ev.output_tokens:,} | {st_ev.thoughts_tokens:,} | "
                            f"{st_ev.cached_tokens:,} | {st_ev.total_tokens:,} | {'; '.join(extra_items)} | {st_ev.latency_ms} |"
                        )
            else:
                md.append("- **Totales del turno**: sin telemetría de tokens registrada (turno previo a Bloque D).")
            md.append("")

    if late_entries:
        md.extend(["### Votos tardíos", "", "| Sesión | Turno | Voto | Fecha voto | Consulta |", "|---|---|---|---|---|"])
        for e in late_entries:
            q = e["query"].replace("|", "/").replace("\n", " ")[:90]
            md.append(
                f"| `{e['session_id']}` | {e['turn_index']} | {_feedback_icon(e['feedback'])} | {e['feedback_at']} | {q} |"
            )
        md.append("")

    md.extend(["### Turnos que requieren revisión", ""])
    if not flagged:
        md.append("✅ Ningún turno con voto negativo ni incidencias numéricas.")
    else:
        for e in flagged:
            resp = e["response"].replace("\n", " ")
            md.extend([
                f"#### Sesión `{e['session_id']}` · turno {e['turn_index']} · turn_id {e['turn_id']}",
                f"- **Motivos**: {', '.join(e['reasons'])}",
                f"- **Consulta**: \"{e['query']}\"",
                f"- **Territorio / oficio**: {e['territorio'] or '—'} / {e['oficio'] or '—'} | "
                f"**Ruta**: `{e['route']}` | **Latencia**: {e['latency_ms']} ms | **Tokens**: {e['total_tokens']:,}",
                f"- **Feedback**: {_feedback_icon(e['feedback'])}",
                f"- **Cifras no verificadas**: {e['unverified'] or 'Ninguna'}",
                f"- **Extracto respuesta**: {resp[:300]}{'…' if len(resp) > 300 else ''}",
                f"- **Transcripción completa**: `data/logs/sesiones/*_{e['session_id']}.txt`",
                "",
            ])

    report_path = reports_dir / f"{now_local.strftime('%Y-%m-%d')}_informe_auditoria.md"
    header = [
        f"# Informe diario de auditoría de telemetría · AiHoreca · {now_local.strftime('%d/%m/%Y')}",
        "",
        f"> Conservación: este informe contiene extractos de consultas y se elimina a los {SESSION_RETENTION_DAYS} días. "
        "Las métricas agregadas se conservan en `historico_metricas.csv`.",
        "",
    ]
    if force_all or not report_path.exists():
        report_path.write_text("\n".join(header + md), encoding="utf-8")
    else:
        with report_path.open("a", encoding="utf-8") as f:
            f.write("\n\n" + "\n".join(md))

    return report_path
