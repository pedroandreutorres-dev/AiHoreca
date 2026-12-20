"""Exportación de logs planos (`conversaciones.txt`, `turnos_metricas.csv`) y fusión SQLite entre réplicas."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Callable, Optional

_CSV_HEADERS = [
    "session_id",
    "turn_index",
    "created_at",
    "intent",
    "route_decision",
    "territorio",
    "oficio_detectado",
    "categoria_aleh",
    "audit_passed",
    "verified_numbers_count",
    "unverified_numbers_count",
    "total_latency_ms",
    "model_router",
    "model_synthesis",
    "input_tokens",
    "output_tokens",
    "thoughts_tokens",
    "cached_tokens",
    "total_tokens",
    "llm_calls",
    "llm_failovers",
    "embedding_calls",
    "embedding_cache_hits",
    "cohere_calls",
    "cohere_search_units",
    "retrieval_hop",
    "audit_retry_count",
    "user_feedback",
    "feedback_at",
    "user_query",
    "effective_query",
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect_rw(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def _write_conversations_txt(rows: list[sqlite3.Row], target_txt: Path) -> None:
    txt_blocks: list[str] = []
    current_sid: Optional[str] = None
    for r in rows:
        sid = r["session_id"]
        if sid != current_sid:
            if current_sid is not None:
                txt_blocks.append("=" * 80 + "\n\n")
            current_sid = sid
            terr_hdr = r["session_active_territorio"] or r["territorio"] or "N/A"
            txt_blocks.append(
                "=" * 80 + "\n"
                f"SESSION_ID: {sid} | Inicio: {r['session_created_at']} | Territorio Activo: {terr_hdr}\n"
                + "=" * 80 + "\n\n"
            )
        else:
            txt_blocks.append("-" * 80 + "\n\n")

        txt_blocks.append(
            f"[Turno {r['turn_index']} | {r['timestamp']}] USUARIO:\n"
            f"{r['user_query'].strip()}\n\n"
            f"[Turno {r['turn_index']} | {r['timestamp']}] AIHORECA:\n"
            f"{r['final_response'].strip()}\n\n"
        )
    if current_sid is not None:
        txt_blocks.append("=" * 80 + "\n")

    tmp_txt = target_txt.with_suffix(".txt.tmp")
    tmp_txt.write_text("".join(txt_blocks), encoding="utf-8")
    os.replace(tmp_txt, target_txt)


def _write_metrics_csv(rows: list[sqlite3.Row], target_csv: Path) -> None:
    tmp_csv = target_csv.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8-sig", newline="") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(_CSV_HEADERS)
        for r in rows:
            audit_dict = json.loads(r["audit_json"] or "{}")
            timings_dict = json.loads(r["timings_json"] or "{}")
            models_dict = json.loads(r["models_json"] or "{}")
            try:
                usage_dict = json.loads(r["usage_json"] or "{}")
            except Exception:
                usage_dict = {}
            if not isinstance(usage_dict, dict):
                usage_dict = {}

            passed_int = 1 if audit_dict.get("passed", True) else 0
            verified_cnt = len(audit_dict.get("verified_numbers") or []) + len(
                audit_dict.get("derived_numbers") or []
            )
            unverified_cnt = len(audit_dict.get("unverified_numbers") or [])
            total_ms = round(sum(float(v) for v in timings_dict.values()), 1)

            writer.writerow(
                [
                    r["session_id"],
                    r["turn_index"],
                    r["timestamp"],
                    r["intent"],
                    r["route_decision"],
                    r["territorio"] or "",
                    r["oficio_detectado"] or "",
                    r["categoria_aleh"] or "",
                    passed_int,
                    verified_cnt,
                    unverified_cnt,
                    total_ms,
                    models_dict.get("route_turn") or models_dict.get("analyze_and_route", ""),
                    models_dict.get("synthesize_response") or models_dict.get("legal_synthesis_and_audit", ""),
                    int(usage_dict.get("input_tokens") or 0),
                    int(usage_dict.get("output_tokens") or 0),
                    int(usage_dict.get("thoughts_tokens") or 0),
                    int(usage_dict.get("cached_tokens") or 0),
                    int(usage_dict.get("total_tokens") or 0),
                    int(usage_dict.get("llm_calls") or 0),
                    int(usage_dict.get("llm_failovers") or 0),
                    int(usage_dict.get("embedding_calls") or 0),
                    int(usage_dict.get("embedding_cache_hits") or 0),
                    int(usage_dict.get("cohere_calls") or 0),
                    int(usage_dict.get("cohere_search_units") or 0),
                    int(usage_dict.get("retrieval_hop") or 0),
                    int(usage_dict.get("audit_retry_count") or 0),
                    r["user_feedback"] or "SIN_VOTO",
                    r["feedback_at"] or "",
                    r["user_query"],
                    r["effective_query"],
                ]
            )
    os.replace(tmp_csv, target_csv)


def export_flat_logs(
    db_path: Path,
    txt_path: Path,
    csv_path: Path,
    *,
    connect_fn: Optional[Callable[[], Any]] = None,
) -> tuple[Path, Path]:
    """Genera de forma atómica `conversaciones.txt` (por `session_id`) y `turnos_metricas.csv`."""
    target_txt = Path(txt_path)
    target_csv = Path(csv_path)
    target_txt.parent.mkdir(parents=True, exist_ok=True)
    target_csv.parent.mkdir(parents=True, exist_ok=True)

    query = """
        SELECT s.session_id, s.created_at AS session_created_at,
               s.active_territorio AS session_active_territorio,
               t.turn_index, t.timestamp, t.user_query, t.effective_query,
               t.intent, t.route_decision, t.territorio, t.oficio_detectado,
               t.categoria_aleh, t.final_response, t.audit_json, t.timings_json,
               t.models_json, t.usage_json, t.user_feedback, t.feedback_at
        FROM session_turns t
        JOIN sessions s ON s.session_id = t.session_id
        ORDER BY s.created_at ASC, s.session_id ASC, t.turn_index ASC
    """
    ctx = connect_fn() if connect_fn is not None else _connect_rw(Path(db_path))
    with ctx as conn:
        rows = conn.execute(query).fetchall()

    _write_conversations_txt(rows, target_txt)
    _write_metrics_csv(rows, target_csv)
    return target_txt, target_csv


def _merge_session_rows(
    conn: sqlite3.Connection,
    remote_sessions: list[sqlite3.Row],
) -> tuple[dict[str, str], int]:
    local_sessions = {
        row["session_id"]: str(row["updated_at"] or "")
        for row in conn.execute("SELECT session_id, updated_at FROM sessions").fetchall()
    }
    changes = 0
    for rs in remote_sessions:
        rs_dict = dict(rs)
        sid = str(rs_dict.get("session_id") or "").strip()
        if not sid:
            continue
        rem_updated = str(rs_dict.get("updated_at") or "")
        if sid not in local_sessions:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, title, active_territorio, active_oficio_coloquial,
                    active_categoria_aleh, active_area_funcional_aleh,
                    pending_clarification_query, active_condiciones_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    rs_dict.get("title") or sid,
                    rs_dict.get("active_territorio"),
                    rs_dict.get("active_oficio_coloquial"),
                    rs_dict.get("active_categoria_aleh"),
                    rs_dict.get("active_area_funcional_aleh"),
                    rs_dict.get("pending_clarification_query"),
                    rs_dict.get("active_condiciones_json") or "{}",
                    rs_dict.get("created_at") or rem_updated or _now_iso(),
                    rem_updated or _now_iso(),
                ),
            )
            local_sessions[sid] = rem_updated
            changes += 1
        elif rem_updated > local_sessions[sid]:
            conn.execute(
                """
                UPDATE sessions
                SET title = ?, active_territorio = ?, active_oficio_coloquial = ?,
                    active_categoria_aleh = ?, active_area_funcional_aleh = ?,
                    pending_clarification_query = ?, active_condiciones_json = ?,
                    updated_at = ?
                WHERE session_id = ?
                """,
                (
                    rs_dict.get("title") or sid,
                    rs_dict.get("active_territorio"),
                    rs_dict.get("active_oficio_coloquial"),
                    rs_dict.get("active_categoria_aleh"),
                    rs_dict.get("active_area_funcional_aleh"),
                    rs_dict.get("pending_clarification_query"),
                    rs_dict.get("active_condiciones_json") or "{}",
                    rem_updated,
                    sid,
                ),
            )
            local_sessions[sid] = rem_updated
            changes += 1
    return local_sessions, changes


def _merge_turn_rows(
    conn: sqlite3.Connection,
    remote_turns: list[sqlite3.Row],
    local_sessions: dict[str, str],
) -> int:
    local_turns = {
        (row["session_id"], int(row["turn_index"])): (
            int(row["id"]),
            str(row["user_feedback"] or "SIN_VOTO"),
        )
        for row in conn.execute(
            "SELECT id, session_id, turn_index, user_feedback FROM session_turns"
        ).fetchall()
    }
    changes = 0
    for rt in remote_turns:
        rt_dict = dict(rt)
        sid = str(rt_dict.get("session_id") or "").strip()
        if not sid or sid not in local_sessions:
            continue
        tidx = int(rt_dict.get("turn_index") or 0)
        rem_fb = str(rt_dict.get("user_feedback") or "SIN_VOTO")
        key = (sid, tidx)
        if key not in local_turns:
            conn.execute(
                """
                INSERT INTO session_turns (
                    session_id, turn_index, timestamp, user_query, effective_query,
                    intent, route_decision, territorio, oficio_detectado,
                    categoria_aleh, area_funcional_aleh, assistant_summary,
                    final_response, audit_json, timings_json, models_json,
                    usage_json, user_feedback, feedback_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    tidx,
                    rt_dict.get("timestamp") or _now_iso(),
                    rt_dict.get("user_query") or "",
                    rt_dict.get("effective_query") or "",
                    rt_dict.get("intent") or "OUT_OF_SCOPE",
                    rt_dict.get("route_decision") or "block_out_of_scope",
                    rt_dict.get("territorio"),
                    rt_dict.get("oficio_detectado"),
                    rt_dict.get("categoria_aleh"),
                    rt_dict.get("area_funcional_aleh"),
                    rt_dict.get("assistant_summary") or "",
                    rt_dict.get("final_response") or "",
                    rt_dict.get("audit_json") or "{}",
                    rt_dict.get("timings_json") or "{}",
                    rt_dict.get("models_json") or "{}",
                    rt_dict.get("usage_json") or "{}",
                    rem_fb,
                    rt_dict.get("feedback_at"),
                ),
            )
            local_turns[key] = (-1, rem_fb)
            changes += 1
        else:
            local_id, local_fb = local_turns[key]
            if local_fb in ("", "SIN_VOTO") and rem_fb not in ("", "SIN_VOTO"):
                conn.execute(
                    "UPDATE session_turns SET user_feedback = ?, feedback_at = ? WHERE id = ?",
                    (rem_fb, rt_dict.get("feedback_at"), local_id),
                )
                local_turns[key] = (local_id, rem_fb)
                changes += 1
    return changes


def merge_from_sqlite(
    target_db_path: Path,
    other_db_path: Path,
    *,
    connect_fn: Optional[Callable[[], Any]] = None,
) -> int:
    """Fusiona sesiones y turnos desde otra base SQLite sin duplicar ni perder votos."""
    other_path = Path(other_db_path)
    if not other_path.exists():
        return 0

    try:
        other_conn = sqlite3.connect(f"file:{other_path}?mode=ro", uri=True, timeout=10.0)
    except Exception:
        other_conn = sqlite3.connect(str(other_path), timeout=10.0)
    other_conn.row_factory = sqlite3.Row
    try:
        remote_sessions = other_conn.execute("SELECT * FROM sessions").fetchall()
        remote_turns = other_conn.execute("SELECT * FROM session_turns").fetchall()
    except sqlite3.Error:
        return 0
    finally:
        other_conn.close()

    ctx = connect_fn() if connect_fn is not None else _connect_rw(Path(target_db_path))
    with ctx as conn:
        local_sessions, s_changes = _merge_session_rows(conn, remote_sessions)
        t_changes = _merge_turn_rows(conn, remote_turns, local_sessions)
    return s_changes + t_changes
