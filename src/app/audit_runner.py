"""Auditoría ligera de telemetría, retención RGPD y analítica básica de consumo sin PII."""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Optional

from src.app.telemetry_sync import HuggingFaceTelemetrySync, get_hf_telemetry_config
from src.config import (
    AUDIT_CURSOR_PATH,
    AUDIT_REPORTS_DIR,
    COHERE_RERANK_USD_PER_1K_UNITS,
    HF_SQUASH_INTERVAL_DAYS,
    LOGS_DIR,
    SESSION_ARCHIVE_DIR,
    SESSION_COSTS_HISTORY_PATH,
    SESSION_RETENTION_DAYS,
    SESSIONS_DB_PATH,
    TURN_COSTS_HISTORY_PATH,
    USD_TO_EUR_RATE,
)
from src.graph.memory import SessionMemoryStore

try:
    from zoneinfo import ZoneInfo

    LOCAL_TZ = ZoneInfo("Europe/Madrid")
except Exception:  # pragma: no cover
    LOCAL_TZ = timezone.utc

# Tarifas de referencia por 1M tokens en USD: (input, output, cached_input)
MODEL_RATES_PER_1M_USD: dict[str, tuple[float, float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.40, 0.01),
    "gemini-3.1-flash-lite": (0.25, 1.50, 0.025),
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.03),
    "gemini-2.5-flash": (0.30, 2.50, 0.03),
    "gemini-3-flash-preview": (0.50, 3.00, 0.05),
    "gemini-3.6-flash": (0.75, 3.75, 0.075),
    "gemini-3.8-flash": (0.75, 3.75, 0.075),
    "gemini-2.5-pro": (1.25, 10.00, 0.125),
    "gemini-3.1-pro-preview": (2.00, 12.00, 0.20),
    "gemini-embedding-001": (0.15, 0.0, 0.0),
    "gemini-embedding-2": (0.20, 0.0, 0.0),
}
_DEFAULT_RATE_USD = (0.30, 2.50, 0.03)
_REPORT_NAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_informe_auditoria\.md$")
GOLDEN_CANDIDATES_PATH = LOGS_DIR / "candidatos_golden.jsonl"


def _parse_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _resolve_model_rate(model_name: str) -> tuple[float, float, float]:
    clean = (model_name or "").strip().lower().removeprefix("models/").removesuffix("-latest")
    if clean in MODEL_RATES_PER_1M_USD:
        return MODEL_RATES_PER_1M_USD[clean]
    for key, rates in MODEL_RATES_PER_1M_USD.items():
        if key in clean:
            return rates
    return _DEFAULT_RATE_USD


def estimate_turn_cost_usd(usage_dict: dict[str, Any]) -> float:
    """Estima el coste en USD de un turno a partir de `usage_json` (Gemini + Cohere)."""
    total_usd = 0.0
    for step in usage_dict.get("steps") or []:
        if not isinstance(step, dict):
            continue
        provider = str(step.get("provider") or "gemini").lower()
        if provider == "cohere" or "rerank" in str(step.get("step") or "").lower():
            units = int(step.get("search_units") or 0)
            total_usd += (units / 1000.0) * COHERE_RERANK_USD_PER_1K_UNITS
            continue
        in_rate, out_rate, cache_rate = _resolve_model_rate(str(step.get("model") or ""))
        in_tok = int(step.get("input_tokens") or 0)
        cached_tok = min(in_tok, int(step.get("cached_tokens") or 0))
        out_tok = int(step.get("output_tokens") or 0) + int(step.get("thoughts_tokens") or 0)
        total_usd += ((in_tok - cached_tok) * in_rate + cached_tok * cache_rate + out_tok * out_rate) / 1_000_000.0
    if not (usage_dict.get("steps") or []) and any(
        int(usage_dict.get(k) or 0) > 0
        for k in ("input_tokens", "output_tokens", "total_input_tokens", "total_output_tokens")
    ):
        in_rate, out_rate, _ = _DEFAULT_RATE_USD
        in_tok = int(usage_dict.get("input_tokens") or usage_dict.get("total_input_tokens") or 0)
        out_tok = (
            int(usage_dict.get("output_tokens") or usage_dict.get("total_output_tokens") or 0)
            + int(usage_dict.get("thoughts_tokens") or usage_dict.get("total_thoughts_tokens") or 0)
        )
        total_usd += (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0
    return total_usd


def _normalize_feedback(raw: str | None) -> str:
    """Normaliza valores de valoración a 'OK', 'KO' o 'SIN_VOTO'."""
    val = (raw or "").strip().upper()
    if val in ("OK", "POSITIVO", "POSITIVA") or "POSITIV" in val:
        return "OK"
    if val in ("KO", "NEGATIVO", "NEGATIVA") or "NEGATIV" in val:
        return "KO"
    return "SIN_VOTO"


def _load_cursor(cursor_path: Path) -> dict[str, Any]:
    default = {
        "last_audited_turn_id": 0,
        "last_feedback_at": "",
        "last_hf_squash_date": "",
        "updated_at": "",
    }
    if not cursor_path.exists():
        return default
    try:
        data = json.loads(cursor_path.read_text(encoding="utf-8"))
        return {**default, **data} if isinstance(data, dict) else default
    except Exception:
        return default


def _save_cursor(cursor_path: Path, cursor: dict[str, Any]) -> None:
    cursor_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cursor_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cursor, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(cursor_path)


def _fetch_audit_deltas(
    db_path: Path,
    min_turn_id: int = 0,
    last_feedback_at: str = "",
    force_all: bool = False,
) -> tuple[list[sqlite3.Row], list[sqlite3.Row], str]:
    """Recupera turnos nuevos y votos tardíos sobre turnos ya auditados con respaldo seguro de columnas."""
    if not db_path.exists():
        return [], [], last_feedback_at
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(session_turns)").fetchall()}
        if not cols:
            return [], [], last_feedback_at

        def _col(name: str, default_sql: str = "''") -> str:
            return name if name in cols else f"{default_sql} AS {name}"

        select_cols = ", ".join(
            [
                "id",
                "session_id",
                _col("turn_index", "0"),
                _col("timestamp", "''"),
                _col("user_query", "''"),
                _col("effective_query", "''"),
                _col("intent", "''"),
                _col("route_decision", "''"),
                _col("territorio", "NULL"),
                _col("oficio_detectado", "NULL"),
                _col("final_response", "''"),
                _col("audit_json", "'{}'"),
                _col("timings_json", "'{}'"),
                _col("usage_json", "'{}'"),
                _col("user_feedback", "'SIN_VOTO'"),
                _col("feedback_at", "NULL"),
            ]
        )
        new_turns = conn.execute(
            f"SELECT {select_cols} FROM session_turns WHERE id > ? ORDER BY id ASC",
            (min_turn_id,),
        ).fetchall()

        late_votes: list[sqlite3.Row] = []
        max_fb_at = last_feedback_at
        if "feedback_at" in cols:
            if not force_all and min_turn_id > 0:
                late_votes = conn.execute(
                    f"""
                    SELECT {select_cols}
                    FROM session_turns
                    WHERE id <= ? AND feedback_at IS NOT NULL AND feedback_at > ?
                    ORDER BY feedback_at ASC
                    """,
                    (min_turn_id, last_feedback_at),
                ).fetchall()
            row_max = conn.execute(
                "SELECT MAX(feedback_at) AS m FROM session_turns WHERE feedback_at IS NOT NULL"
            ).fetchone()
            if row_max and row_max["m"]:
                max_fb_at = str(row_max["m"])
        return new_turns, late_votes, max_fb_at
    finally:
        conn.close()


def _fetch_turn_rows(db_path: Path, min_turn_id: int = 0) -> list[sqlite3.Row]:
    rows, _, _ = _fetch_audit_deltas(db_path=db_path, min_turn_id=min_turn_id, force_all=True)
    return rows


def _latency_ms_from_timings(raw_timings: str | None) -> float:
    timings = _parse_json_dict(raw_timings)
    total = 0.0
    for val in timings.values():
        if isinstance(val, (int, float)):
            total += float(val)
    return round(total, 1)


def _export_golden_candidates(
    candidates: list[dict[str, Any]],
    candidates_path: Path = GOLDEN_CANDIDATES_PATH,
) -> int:
    """Añade turnos marcados a `candidatos_golden.jsonl` sin duplicar por `turn_id`."""
    if not candidates:
        return 0
    candidates_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids: set[int] = set()
    if candidates_path.exists():
        for line in candidates_path.read_text(encoding="utf-8").splitlines():
            try:
                existing_ids.add(int(json.loads(line)["turn_id"]))
            except Exception:
                continue
    added = 0
    with candidates_path.open("a", encoding="utf-8") as f:
        for cand in candidates:
            tid = int(cand["turn_id"])
            if tid in existing_ids:
                continue
            f.write(json.dumps(cand, ensure_ascii=False) + "\n")
            existing_ids.add(tid)
            added += 1
    return added


def export_usage_csvs(
    db_path: Path = SESSIONS_DB_PATH,
    sessions_csv_path: Path = SESSION_COSTS_HISTORY_PATH,
    turns_csv_path: Path = TURN_COSTS_HISTORY_PATH,
) -> dict[str, int]:
    """Exporta CSVs sin PII con el consumo de tokens y coste estimado por turno y sesión."""
    rows = _fetch_turn_rows(db_path, min_turn_id=0)
    turns_csv_path.parent.mkdir(parents=True, exist_ok=True)
    sessions_agg: dict[str, dict[str, Any]] = {}
    turn_records: list[list[Any]] = []

    for r in rows:
        usage = _parse_json_dict(r["usage_json"])
        audit = _parse_json_dict(r["audit_json"])
        in_tok = int(usage.get("input_tokens") or usage.get("total_input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or usage.get("total_output_tokens") or 0)
        thoughts_tok = int(usage.get("thoughts_tokens") or usage.get("total_thoughts_tokens") or 0)
        total_tok = int(usage.get("total_tokens") or (in_tok + out_tok + thoughts_tok))
        lat_ms = int(round(_latency_ms_from_timings(r["timings_json"])))
        cost_usd = estimate_turn_cost_usd(usage)
        cost_eur = cost_usd * USD_TO_EUR_RATE
        sid = str(r["session_id"])
        ts = str(r["timestamp"] or "")
        turn_records.append(
            [
                int(r["id"]),
                sid,
                int(r["turn_index"] or 0),
                ts,
                str(r["route_decision"] or ""),
                str(r["territorio"] or ""),
                in_tok,
                out_tok,
                thoughts_tok,
                total_tok,
                lat_ms,
                int(bool(audit.get("passed", True))),
                _normalize_feedback(r["user_feedback"]),
                f"{cost_usd:.6f}",
                f"{cost_eur:.6f}",
            ]
        )
        agg = sessions_agg.setdefault(
            sid,
            {
                "first_ts": ts,
                "last_ts": ts,
                "turns": 0,
                "tokens": 0,
                "latency_ms": 0,
                "cost_usd": 0.0,
            },
        )
        agg["turns"] += 1
        agg["tokens"] += total_tok
        agg["latency_ms"] += lat_ms
        agg["cost_usd"] += cost_usd
        agg["last_ts"] = max(agg["last_ts"], ts)

    with turns_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "turn_id", "session_id", "turn_index", "timestamp", "route",
                "territorio", "input_tokens", "output_tokens", "thoughts_tokens",
                "total_tokens", "latency_ms", "guardrail_passed", "user_feedback",
                "est_cost_usd", "est_cost_eur",
            ]
        )
        writer.writerows(turn_records)

    with sessions_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["session_id", "first_timestamp", "last_timestamp", "turns", "total_tokens", "total_latency_ms", "est_cost_usd", "est_cost_eur"]
        )
        for sid, agg in sessions_agg.items():
            usd = agg["cost_usd"]
            writer.writerow(
                [
                    sid, agg["first_ts"], agg["last_ts"], agg["turns"],
                    agg["tokens"], agg["latency_ms"], f"{usd:.6f}", f"{usd * USD_TO_EUR_RATE:.6f}",
                ]
            )
    return {"sessions": len(sessions_agg), "turns": len(turn_records)}


def _turn_metrics_and_flag(
    r: sqlite3.Row,
) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    usage = _parse_json_dict(r["usage_json"])
    audit = _parse_json_dict(r["audit_json"])
    in_tok = int(usage.get("input_tokens") or usage.get("total_input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or usage.get("total_output_tokens") or 0)
    thoughts_tok = int(usage.get("thoughts_tokens") or usage.get("total_thoughts_tokens") or 0)
    total_tok = int(usage.get("total_tokens") or (in_tok + out_tok + thoughts_tok))
    usd = estimate_turn_cost_usd(usage)
    passed = bool(audit.get("passed", True))
    unverified = list(audit.get("unverified_numbers") or [])
    lat_ms = _latency_ms_from_timings(r["timings_json"])
    fb = _normalize_feedback(r["user_feedback"])

    reasons: list[str] = []
    if fb == "KO":
        reasons.append("voto_negativo")
    if unverified:
        reasons.append("cifras_no_verificadas")
    if not passed:
        reasons.append("auditoria_numerica_fallida")

    metrics = {
        "in_tok": in_tok,
        "out_tok": out_tok,
        "thoughts_tok": thoughts_tok,
        "total_tok": total_tok,
        "usd": usd,
        "passed": passed,
        "unverified": unverified,
        "lat_ms": lat_ms,
        "feedback": fb,
        "reasons": reasons,
    }
    if not reasons:
        return metrics, None

    flag_entry = {
        "turn_id": int(r["id"]),
        "session_id": str(r["session_id"]),
        "turn_index": int(r["turn_index"] or 0),
        "timestamp": str(r["timestamp"] or ""),
        "query": str(r["user_query"] or ""),
        "effective_query": str(r["effective_query"] or ""),
        "territorio": r["territorio"],
        "oficio": r["oficio_detectado"],
        "intent": str(r["intent"] or ""),
        "route": str(r["route_decision"] or ""),
        "response": str(r["final_response"] or ""),
        "feedback": fb,
        "feedback_at": r["feedback_at"],
        "unverified": unverified,
        "latency_ms": lat_ms,
        "total_tokens": total_tok,
        "reasons": reasons,
    }
    return metrics, flag_entry


def extract_and_audit_deltas(
    db_path: Path = SESSIONS_DB_PATH,
    cursor_path: Path = AUDIT_CURSOR_PATH,
    reports_dir: Path = AUDIT_REPORTS_DIR,
    force_all: bool = False,
    export_candidates: bool = False,
    candidates_path: Path = GOLDEN_CANDIDATES_PATH,
) -> dict[str, Any]:
    """Audita turnos nuevos y votos tardíos respecto al cursor, genera informe Markdown y candidatos golden."""
    if not db_path.exists():
        return {
            "status": "db_not_found",
            "new_turns": 0,
            "late_votes": 0,
            "report_path": "",
            "golden_candidates_added": 0,
        }

    cursor = _load_cursor(cursor_path)
    min_id = 0 if force_all else int(cursor.get("last_audited_turn_id") or 0)
    last_fb_at = "" if force_all else str(cursor.get("last_feedback_at") or "")
    new_turns, late_votes, max_fb_at = _fetch_audit_deltas(
        db_path=db_path,
        min_turn_id=min_id,
        last_feedback_at=last_fb_at,
        force_all=force_all,
    )
    now_local = datetime.now(LOCAL_TZ)
    report_path = reports_dir / f"{now_local.strftime('%Y-%m-%d')}_informe_auditoria.md"
    if not new_turns and not late_votes:
        return {
            "status": "up_to_date",
            "new_turns": 0,
            "late_votes": 0,
            "last_audited_turn_id": min_id,
            "report_path": "",
            "golden_candidates_added": 0,
        }

    total_in = 0
    total_out = 0
    total_thoughts = 0
    total_tokens = 0
    total_cost_usd = 0.0
    guardrail_fails = 0
    unverified_total = 0
    pos_feedback = 0
    neg_feedback = 0
    none_feedback = 0
    latencies_ms: list[float] = []
    top_rows: list[tuple[int, float, int, str, str, float, bool]] = []
    flagged: list[dict[str, Any]] = []

    for r in new_turns:
        m, flag_entry = _turn_metrics_and_flag(r)
        total_in += m["in_tok"]
        total_out += m["out_tok"]
        total_thoughts += m["thoughts_tok"]
        total_tokens += m["total_tok"]
        total_cost_usd += m["usd"]
        unverified_total += len(m["unverified"])
        latencies_ms.append(m["lat_ms"])
        if not m["passed"]:
            guardrail_fails += 1
        if m["feedback"] == "OK":
            pos_feedback += 1
        elif m["feedback"] == "KO":
            neg_feedback += 1
        else:
            none_feedback += 1
        top_rows.append(
            (
                m["total_tok"],
                m["usd"],
                int(r["id"]),
                str(r["session_id"]),
                str(r["route_decision"] or ""),
                m["lat_ms"],
                m["passed"],
            )
        )
        if flag_entry is not None:
            flagged.append(flag_entry)

    for r in late_votes:
        m, flag_entry = _turn_metrics_and_flag(r)
        if flag_entry is not None and m["feedback"] == "KO":
            flagged.append(flag_entry)

    sessions_involved = {str(r["session_id"]) for r in new_turns} | {
        str(r["session_id"]) for r in late_votes
    }
    avg_lat = round(sum(latencies_ms) / len(latencies_ms), 1) if latencies_ms else 0.0
    lat_sorted = sorted(latencies_ms)
    p95_lat = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))] if lat_sorted else 0.0
    voted = pos_feedback + neg_feedback
    satisfaction = f"{round(100 * pos_feedback / voted)}%" if voted else "n/d"
    max_id = max((int(r["id"]) for r in new_turns), default=min_id)
    id_range = (
        f" (IDs `{int(new_turns[0]['id'])}`–`{max_id}`)"
        if new_turns
        else ""
    )

    top_rows.sort(key=lambda item: (item[0], item[5]), reverse=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    create_header = force_all or not report_path.exists()
    lines: list[str] = []
    if create_header:
        lines.extend(
            [
                f"# Informe diario de auditoría de telemetría · AiHoreca · {now_local.strftime('%d/%m/%Y')}",
                "",
                f"> Conservación: borrado automático tras {SESSION_RETENTION_DAYS} días.",
                "",
            ]
        )
    lines.extend(
        [
            f"## Ejecución {now_local.strftime('%H:%M')} (Europe/Madrid)",
            "",
            f"- **Turnos nuevos auditados**: {len(new_turns)}{id_range}",
            f"- **Votos tardíos sobre turnos ya auditados**: {len(late_votes)}",
            f"- **Sesiones involucradas**: {len(sessions_involved)}",
            f"- **Feedback (turnos nuevos)**: OK `{pos_feedback}` | KO `{neg_feedback}` | Sin voto `{none_feedback}` | Satisfacción sobre votados: `{satisfaction}`",
            f"- **Latencia**: media `{avg_lat} ms` | P95 `{p95_lat} ms`",
            f"- **Cifras no verificadas por el auditor numérico**: {unverified_total} (fallos auditor Nodo 5: {guardrail_fails})",
            f"- **Consumo de tokens**: Entrada `{total_in:,}` | Salida `{total_out:,}` | Thoughts `{total_thoughts:,}` | **Total `{total_tokens:,}`** | **Coste est.:** `${total_cost_usd:.5f}` (`{total_cost_usd * USD_TO_EUR_RATE:.5f} €`)",
            "",
        ]
    )
    if top_rows:
        lines.extend(
            [
                "### Top 5 turnos por consumo",
                "| Turn ID | Sesión | Ruta | Tokens | Coste USD | Latencia ms | Guardrail |",
                "|---:|---|---|---:|---:|---:|:---:|",
            ]
        )
        for tok, usd, tid, sid, route, lat_ms, passed in top_rows[:5]:
            lines.append(
                f"| {tid} | `{sid}` | `{route}` | {tok:,} | ${usd:.5f} | {lat_ms} | {'OK' if passed else 'FAIL'} |"
            )
        lines.append("")

    if flagged:
        lines.append(f"### Turnos marcados para revisión ({len(flagged)})")
        for item in flagged[:15]:
            lines.append(
                f"- Turno `{item['turn_id']}` (`{item['session_id']}` · `{item['territorio'] or 'N/A'}`): "
                f"motivos=`{', '.join(item['reasons'])}` | feedback=`{item['feedback']}`"
            )
        lines.append("")

    mode = "w" if create_header else "a"
    with report_path.open(mode, encoding="utf-8") as f:
        if mode == "a":
            f.write("\n---\n\n")
        f.write("\n".join(lines))

    candidates_added = 0
    if export_candidates and flagged:
        exported_at = now_local.isoformat(timespec="seconds")
        candidates_added = _export_golden_candidates(
            [{**e, "exported_at": exported_at, "estado": "pendiente_revision"} for e in flagged],
            candidates_path=candidates_path,
        )

    cursor["last_audited_turn_id"] = max_id
    cursor["last_feedback_at"] = max_fb_at
    cursor["updated_at"] = now_local.isoformat(timespec="seconds")
    _save_cursor(cursor_path, cursor)
    return {
        "status": "audited",
        "new_turns": len(new_turns),
        "late_votes": len(late_votes),
        "sessions_involved": len(sessions_involved),
        "feedback_ok": pos_feedback,
        "feedback_ko": neg_feedback,
        "avg_latency_ms": avg_lat,
        "p95_latency_ms": p95_lat,
        "unverified_numbers": unverified_total,
        "guardrail_failures": guardrail_fails,
        "flagged_turns": len(flagged),
        "golden_candidates_added": candidates_added,
        "total_tokens": total_tokens,
        "est_cost_usd": round(total_cost_usd, 6),
        "report_path": str(report_path),
    }


def apply_local_retention(db_path: Path = SESSIONS_DB_PATH, retention_days: int = SESSION_RETENTION_DAYS) -> dict[str, int]:
    """Aplica la ventana de retención RGPD sobre SQLite e informes/transcripciones antiguas."""
    purged_db = SessionMemoryStore(db_path=db_path).purge_inactive_sessions(retention_days) if db_path.exists() else 0
    cutoff = datetime.now(LOCAL_TZ).date() - timedelta(days=retention_days)
    deleted_reports = 0
    if AUDIT_REPORTS_DIR.exists():
        for f in AUDIT_REPORTS_DIR.glob("*_informe_auditoria.md"):
            m = _REPORT_NAME_RE.match(f.name)
            if m:
                try:
                    if date.fromisoformat(m.group(1)) < cutoff:
                        f.unlink()
                        deleted_reports += 1
                except ValueError:
                    pass
    deleted_archives = 0
    if SESSION_ARCHIVE_DIR.exists():
        for f in SESSION_ARCHIVE_DIR.glob("*.txt"):
            try:
                if date.fromtimestamp(f.stat().st_mtime) < cutoff:
                    f.unlink()
                    deleted_archives += 1
            except OSError:
                pass
    return {"db_purged": purged_db, "reports_deleted": deleted_reports, "archives_deleted": deleted_archives}


def check_and_squash_hf_history(cursor_path: Path = AUDIT_CURSOR_PATH) -> dict[str, Any]:
    """Ejecuta compactación periódica del historial Git en Hugging Face Dataset si corresponde."""
    token, repo_id = get_hf_telemetry_config()
    if not token or not repo_id:
        return {"squashed": False, "reason": "HF no configurado"}
    cursor = _load_cursor(cursor_path)
    today = datetime.now(LOCAL_TZ).date()
    last_raw = cursor.get("last_hf_squash_date") or ""
    if last_raw:
        try:
            if (today - date.fromisoformat(last_raw)).days < HF_SQUASH_INTERVAL_DAYS:
                return {"squashed": False, "reason": "No vencido"}
        except ValueError:
            pass
    try:
        from huggingface_hub import HfApi

        HfApi(token=token).super_squash_history(
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Monthly telemetry compaction ({today.isoformat()})",
        )
        cursor["last_hf_squash_date"] = today.isoformat()
        _save_cursor(cursor_path, cursor)
        return {"squashed": True, "repo_id": repo_id}
    except Exception as exc:
        return {"squashed": False, "error": str(exc)}


def run_daily_audit_pipeline(
    force_pull: bool = False,
    force_all_audit: bool = False,
) -> dict[str, Any]:
    """Ejecuta sincronización HF, retención RGPD, CSVs sin PII, candidatos golden e informe Markdown."""
    pull_res = HuggingFaceTelemetrySync().pull_latest_from_hf(force=force_pull)
    retention_res = apply_local_retention(db_path=SESSIONS_DB_PATH)
    csv_res = export_usage_csvs(db_path=SESSIONS_DB_PATH)
    audit_res = extract_and_audit_deltas(
        db_path=SESSIONS_DB_PATH,
        force_all=force_all_audit,
        export_candidates=True,
    )
    squash_res = check_and_squash_hf_history(cursor_path=AUDIT_CURSOR_PATH)
    return {
        "hf_sync": pull_res,
        "retention": retention_res,
        "csvs": csv_res,
        "audit": audit_res,
        "hf_squash": squash_res,
    }


def _cli() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="Auditoría ligera de telemetría de AiHoreca.")
    parser.add_argument("--force-pull", action="store_true")
    parser.add_argument("--force-audit-all", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = run_daily_audit_pipeline(force_pull=args.force_pull, force_all_audit=args.force_audit_all)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    audit = result["audit"]
    csvs = result["csvs"]
    print(
        f"[AiHoreca Audit] status={audit.get('status')} | Turnos nuevos={audit.get('new_turns', 0)} | "
        f"Votos tardíos={audit.get('late_votes', 0)} | Golden añadidos={audit.get('golden_candidates_added', 0)} | "
        f"Tokens={audit.get('total_tokens', 0):,} | Coste est=${audit.get('est_cost_usd', 0):.5f} | "
        f"CSVs={csvs.get('sessions', 0)} ses/{csvs.get('turns', 0)} turnos"
    )


if __name__ == "__main__":
    _cli()
