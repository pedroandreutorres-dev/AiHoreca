"""Generador de dashboard HTML autocontenido (`data/logs/dashboard_costes.html`) a partir de los CSVs permanentes y tarifas vivas."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Optional

from src.app.pricing import PricingCatalog, load_pricing_catalog, resolve_model_rate
from src.config import (
    COST_DASHBOARD_PATH,
    EMBEDDING_MODEL,
    GEMINI_FALLBACK_MODELS,
    GEMINI_LITE_MODEL,
    GEMINI_REASONING_MODEL,
    PAID_TIER_FLASH_SYNTHESIS_MODEL,
    PAID_TIER_LITE_ROUTER_MODEL,
    PAID_TIER_LITE_SYNTHESIS_MODEL,
    SESSION_COSTS_HISTORY_PATH,
    TURN_COSTS_HISTORY_PATH,
)

_DASHBOARD_TEMPLATE_PATH = Path(__file__).resolve().parent / "assets" / "cost_dashboard.html"


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val not in (None, "") else default
    except (ValueError, TypeError):
        return default


def _to_int(val: Any, default: int = 0) -> int:
    try:
        return int(float(val)) if val not in (None, "") else default
    except (ValueError, TypeError):
        return default


def _build_dashboard_payload(
    sessions_csv_path: Path,
    turns_csv_path: Path,
    catalog: PricingCatalog,
) -> dict[str, Any]:
    raw_sessions = _read_csv_dicts(sessions_csv_path)
    raw_turns = _read_csv_dicts(turns_csv_path)

    sessions_telem = []
    for r in raw_sessions:
        if _to_int(r.get("turnos_con_telemetria")) <= 0:
            continue
        sessions_telem.append({
            "sid": r.get("session_id", ""),
            "fecha": r.get("fecha_inicio", ""),
            "territorio": r.get("territorio") or "n/d",
            "oficio": r.get("oficio") or "n/d",
            "turnos": _to_int(r.get("total_turnos")),
            "rag": _to_int(r.get("turnos_rag")),
            "sc": _to_int(r.get("turnos_cortocircuito")),
            "ok": _to_int(r.get("votos_ok")),
            "ko": _to_int(r.get("votos_ko")),
            "tok_in": _to_int(r.get("tokens_entrada_total")),
            "tok_out": _to_int(r.get("tokens_salida_total")),
            "tok_th": _to_int(r.get("tokens_thoughts_total")),
            "tok_cache": _to_int(r.get("tokens_cached_total")),
            "tok": _to_int(r.get("tokens_total")),
            "coh": _to_int(r.get("cohere_search_units")),
            "c_gem_real": round(_to_float(r.get("coste_gemini_real_usd")), 6),
            "c_emb": round(_to_float(r.get("coste_embeddings_usd")), 6),
            "c_coh": round(_to_float(r.get("coste_cohere_usd")), 6),
            "c_real": round(_to_float(r.get("coste_total_real_usd")), 6),
            "c_lite": round(_to_float(r.get("coste_total_tier_lite_usd")), 6),
            "c_flash": round(_to_float(r.get("coste_total_tier_flash_usd")), 6),
        })

    turns_telem = []
    for t in raw_turns:
        if _to_int(t.get("has_telemetry")) <= 0:
            continue
        turns_telem.append({
            "id": _to_int(t.get("turn_id")),
            "sid": t.get("session_id", ""),
            "idx": _to_int(t.get("turn_index")),
            "fecha": t.get("fecha", ""),
            "route": t.get("route_decision", ""),
            "terr": t.get("territorio") or "n/d",
            "mr": t.get("modelo_router", ""),
            "ms": t.get("modelo_sintesis", ""),
            "lat": round(_to_float(t.get("latencia_ms")), 1),
            "tin": _to_int(t.get("tokens_entrada")),
            "tout": _to_int(t.get("tokens_salida")),
            "th": _to_int(t.get("tokens_thoughts")),
            "tc": _to_int(t.get("tokens_cached")),
            "tot": _to_int(t.get("tokens_total")),
            "coh": _to_int(t.get("cohere_search_units")),
            "emb": round(_to_float(t.get("coste_embeddings_usd")), 6),
            "c_real": round(_to_float(t.get("coste_total_real_usd")), 6),
            "c_real_llm": round(_to_float(t.get("coste_gemini_real_usd")), 6),
            "c_lite": round(_to_float(t.get("coste_total_tier_lite_usd")), 6),
            "c_flash": round(_to_float(t.get("coste_total_tier_flash_usd")), 6),
        })

    # Tabla de modelos configurados + referencia de pago
    tracked_specs = [
        (GEMINI_LITE_MODEL, "Free Tier · Router (actual)"),
        (GEMINI_REASONING_MODEL, "Free Tier · Síntesis (actual)"),
        *[(m, "Free Tier · Fallback") for m in GEMINI_FALLBACK_MODELS if m not in (GEMINI_LITE_MODEL, GEMINI_REASONING_MODEL)],
        (PAID_TIER_FLASH_SYNTHESIS_MODEL, "Paid Tier · Síntesis Flash"),
        ("gemini-4-hydrogen", "Paid Tier · Flash 2027+"),
        ("gemini-3.1-pro-preview", "Paid Tier · Pro (rescate A1)"),
        (EMBEDDING_MODEL, "Embeddings RAG"),
    ]
    seen_m: set[str] = set()
    tracked_models = []
    for mid, role in tracked_specs:
        key = (mid or "").strip().lower()
        if not key or key in seen_m:
            continue
        seen_m.add(key)
        rate = resolve_model_rate(catalog, key)
        tracked_models.append({
            "model": mid,
            "role": role,
            "in_1m": rate.input_per_1m if rate else 0.0,
            "cache_1m": rate.cached_input_per_1m if rate else 0.0,
            "out_1m": rate.output_per_1m if rate else 0.0,
            "deprecated": bool(rate.deprecated) if rate else False,
            "upcoming": rate.upcoming_change if rate else "",
        })

    r_lr = resolve_model_rate(catalog, PAID_TIER_LITE_ROUTER_MODEL)
    r_ls = resolve_model_rate(catalog, PAID_TIER_LITE_SYNTHESIS_MODEL)
    r_fs = resolve_model_rate(catalog, PAID_TIER_FLASH_SYNTHESIS_MODEL)

    return {
        "generated_at": catalog.checked_at,
        "as_of_date": catalog.as_of_date,
        "pricing_source": catalog.source,
        "usd_to_eur": catalog.usd_to_eur,
        "cohere_per_1k": catalog.cohere_usd_per_1k_units,
        "total_sessions_all": len(raw_sessions),
        "total_turns_all": len(raw_turns),
        "sessions": sessions_telem,
        "turns": turns_telem,
        "radar": catalog.radar.model_dump(),
        "tracked_models": tracked_models,
        "rates": {
            "lite_router_in": r_lr.input_per_1m if r_lr else 0.25,
            "lite_router_out": r_lr.output_per_1m if r_lr else 1.50,
            "lite_synth_in": r_ls.input_per_1m if r_ls else 0.30,
            "lite_synth_out": r_ls.output_per_1m if r_ls else 2.50,
            "flash_synth_in": r_fs.input_per_1m if r_fs else 0.75,
            "flash_synth_out": r_fs.output_per_1m if r_fs else 3.75,
        },
    }


def generate_cost_dashboard_html(
    sessions_csv_path: Path = SESSION_COSTS_HISTORY_PATH,
    turns_csv_path: Path = TURN_COSTS_HISTORY_PATH,
    pricing_catalog: Optional[PricingCatalog] = None,
    output_path: Path = COST_DASHBOARD_PATH,
) -> dict[str, Any]:
    """Genera el dashboard HTML autocontenido (0 CDNs, abrible offline) con métricas y radar de tarifas."""
    catalog = pricing_catalog or load_pricing_catalog(fetch_live=False)
    payload = _build_dashboard_payload(sessions_csv_path, turns_csv_path, catalog)
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    template_html = _DASHBOARD_TEMPLATE_PATH.read_text(encoding="utf-8")
    html = template_html.replace("__DASHBOARD_DATA_JSON__", payload_json)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".html.tmp")
    tmp_path.write_text(html, encoding="utf-8")
    tmp_path.replace(output_path)

    return {
        "dashboard_path": str(output_path),
        "bytes": output_path.stat().st_size,
        "sessions_in_dashboard": len(payload["sessions"]),
        "turns_in_dashboard": len(payload["turns"]),
        "radar_needs_attention": catalog.radar.needs_attention,
    }
