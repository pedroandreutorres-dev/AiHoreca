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
        int(usage_dict.get(k) or 0) > 0 for k in ("total_input_tokens", "total_output_tokens")
    ):
        in_rate, out_rate, _ = _DEFAULT_RATE_USD
        in_tok = int(usage_dict.get("total_input_tokens") or 0)
        out_tok = int(usage_dict.get("total_output_tokens") or 0) + int(usage_dict.get("total_thoughts_tokens") or 0)
        total_usd += (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0
    return total_usd


def _load_cursor(cursor_path: Path) -> dict[str, Any]:
    default = {"last_audited_turn_id": 0, "last_hf_squash_date": "", "updated_at": ""}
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


def _fetch_turn_rows(db_path: Path, min_turn_id: int = 0) -> list[sqlite3.Row]:
    if not db_path.exists():
        return []
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(session_turns)").fetchall()}
        if not cols:
            return []
        usage_expr = "usage_json" if "usage_json" in cols else "'{}' AS usage_json"
        feedback_expr = "user_feedback" if "user_feedback" in cols else "'SIN_VOTO' AS user_feedback"
        return conn.execute(
            f"""
            SELECT id, session_id, turn_index, timestamp, route_decision,
                   territorio, audit_json, timings_json, {usage_expr}, {feedback_expr}
            FROM session_turns
            WHERE id > ?
            ORDER BY id ASC
            """,
            (min_turn_id,),
        ).fetchall()
    finally:
        conn.close()


def _latency_ms_from_timings(raw_timings: str | None) -> int:
    timings = _parse_json_dict(raw_timings)
    total = 0.0
    for val in timings.values():
        if isinstance(val, (int, float)):
            total += float(val)
    return int(round(total))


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
        in_tok = int(usage.get("total_input_tokens") or 0)
        out_tok = int(usage.get("total_output_tokens") or 0)
        thoughts_tok = int(usage.get("total_thoughts_tokens") or 0)
        total_tok = int(usage.get("total_tokens") or (in_tok + out_tok + thoughts_tok))
        lat_ms = _latency_ms_from_timings(r["timings_json"])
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
                str(r["user_feedback"] or "SIN_VOTO"),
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


def extract_and_audit_deltas(
    db_path: Path = SESSIONS_DB_PATH,
    cursor_path: Path = AUDIT_CURSOR_PATH,
    reports_dir: Path = AUDIT_REPORTS_DIR,
    force_all: bool = False,
) -> dict[str, Any]:
    """Audita turnos nuevos respecto al cursor y genera un informe Markdown compacto."""
    cursor = _load_cursor(cursor_path)
    min_id = 0 if force_all else int(cursor.get("last_audited_turn_id") or 0)
    rows = _fetch_turn_rows(db_path, min_turn_id=min_id)
    now_local = datetime.now(LOCAL_TZ)
    report_path = reports_dir / f"{now_local.strftime('%Y-%m-%d')}_informe_auditoria.md"
    if not rows:
        return {"new_turns": 0, "report_path": ""}

    total_tokens = 0
    total_cost_usd = 0.0
    guardrail_fails = 0
    neg_feedback = 0
    pos_feedback = 0
    top_rows: list[tuple[int, float, int, str, str, int, bool]] = []

    for r in rows:
        usage = _parse_json_dict(r["usage_json"])
        audit = _parse_json_dict(r["audit_json"])
        tok = int(usage.get("total_tokens") or (int(usage.get("total_input_tokens") or 0) + int(usage.get("total_output_tokens") or 0)))
        usd = estimate_turn_cost_usd(usage)
        passed = bool(audit.get("passed", True))
        lat_ms = _latency_ms_from_timings(r["timings_json"])
        fb = str(r["user_feedback"] or "").upper()
        total_tokens += tok
        total_cost_usd += usd
        if not passed:
            guardrail_fails += 1
        if "POSITIV" in fb:
            pos_feedback += 1
        elif "NEGATIV" in fb:
            neg_feedback += 1
        top_rows.append(
            (
                tok,
                usd,
                int(r["id"]),
                str(r["session_id"]),
                str(r["route_decision"] or ""),
                lat_ms,
                passed,
            )
        )

    top_rows.sort(key=lambda item: (item[0], item[5]), reverse=True)
    lines = [
        f"# Auditoría AiHoreca ({now_local.strftime('%Y-%m-%d %H:%M')})",
        "",
        f"- **Turnos auditados:** {len(rows)}",
        f"- **Tokens totales:** {total_tokens:,} | **Coste est.:** ${total_cost_usd:.5f} ({total_cost_usd * USD_TO_EUR_RATE:.5f} €)",
        f"- **Guardrail Nodo 5 fallidos:** {guardrail_fails} | **Feedback:** +{pos_feedback} / -{neg_feedback}",
        "",
        "### Top 5 turnos por consumo",
        "| Turn ID | Sesión | Ruta | Tokens | Coste USD | Latencia ms | Guardrail |",
        "|---:|---|---|---:|---:|---:|:---:|",
    ]
    for tok, usd, tid, sid, route, lat_ms, passed in top_rows[:5]:
        lines.append(f"| {tid} | `{sid}` | `{route}` | {tok:,} | ${usd:.5f} | {lat_ms} | {'OK' if passed else 'FAIL'} |")
    lines.append("")

    reports_dir.mkdir(parents=True, exist_ok=True)
    mode = "w" if force_all or not report_path.exists() else "a"
    with report_path.open(mode, encoding="utf-8") as f:
        if mode == "a":
            f.write("\n---\n\n")
        f.write("\n".join(lines))

    cursor["last_audited_turn_id"] = max(int(r["id"]) for r in rows)
    cursor["updated_at"] = now_local.isoformat(timespec="seconds")
    _save_cursor(cursor_path, cursor)
    return {
        "new_turns": len(rows),
        "total_tokens": total_tokens,
        "est_cost_usd": round(total_cost_usd, 6),
        "guardrail_failures": guardrail_fails,
        "report_path": str(report_path),
    }


def apply_local_retention(db_path: Path = SESSIONS_DB_PATH, retention_days: int = SESSION_RETENTION_DAYS) -> dict[str, int]:
    """Aplica la ventana de retención RGPD sobre SQLite e informes/transcripciones antiguas."""
    purged_db = SessionMemoryStore(db_path=db_path).prune_expired_sessions(retention_days) if db_path.exists() else 0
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
    """Ejecuta sincronización HF, retención RGPD, CSVs sin PII e informe Markdown ligero."""
    pull_res = HuggingFaceTelemetrySync().pull_latest_from_hf(force=force_pull)
    retention_res = apply_local_retention(db_path=SESSIONS_DB_PATH)
    csv_res = export_usage_csvs(db_path=SESSIONS_DB_PATH)
    audit_res = extract_and_audit_deltas(db_path=SESSIONS_DB_PATH, force_all=force_all_audit)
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
        f"[AiHoreca Audit] Turnos nuevos={audit.get('new_turns', 0)} | "
        f"Tokens={audit.get('total_tokens', 0):,} | Coste est=${audit.get('est_cost_usd', 0):.5f} | "
        f"CSVs={csvs.get('sessions', 0)} ses/{csvs.get('turns', 0)} turnos"
    )


if __name__ == "__main__":
    _cli()
