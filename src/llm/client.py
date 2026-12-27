"""Cliente Google GenAI unificado con failover adaptativo, cooldowns y contabilidad real de tokens."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional, Sequence, Type, TypeVar

from google.genai import types
from pydantic import BaseModel

from src.config import GEMINI_FALLBACK_MODELS, get_genai_client

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Cooldown en memoria por modelo ante cuotas (429), saturación transitoria (503/504) o modelo retirado (404)
MODEL_COOLDOWN_UNTIL: dict[str, float] = {}
MODEL_QUOTA_COOLDOWN_UNTIL: dict[str, float] = {}
_INGEST_COOLDOWN_UNTIL: dict[str, float] = {}

_COOLDOWN_SECONDS = 180.0
_QUOTA_COOLDOWN_SECONDS = 120.0
NOT_FOUND_COOLDOWN_SECONDS = 86400.0
_TRANSIENT_RETRY_BACKOFFS: tuple[float, ...] = (3.0, 6.0)


def extract_genai_usage(response: Any) -> dict[str, int]:
    """Extrae contadores exactos de usage_metadata de una respuesta google-genai sin estimar ni calcular costes."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "thoughts_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 0,
        }
    input_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
    output_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
    thoughts_tok = int(getattr(meta, "thoughts_token_count", 0) or 0)
    cached_tok = int(getattr(meta, "cached_content_token_count", 0) or 0)
    total_tok = int(getattr(meta, "total_token_count", 0) or 0)
    if total_tok <= 0 and (input_tok or output_tok or thoughts_tok):
        total_tok = input_tok + output_tok + thoughts_tok
    return {
        "input_tokens": input_tok,
        "output_tokens": output_tok,
        "thoughts_tokens": thoughts_tok,
        "cached_tokens": cached_tok,
        "total_tokens": total_tok,
    }


def call_structured_llm(
    prompt: str,
    schema: Type[T],
    preferred_model: str,
    system_instruction: str,
    temperature: float = 0.0,
    usage_out: Optional[list[dict[str, Any]]] = None,
    step_name: str = "llm_call",
    timeout_ms: Optional[int] = None,
    thinking_level: Optional[str] = None,
    fallback_models: Optional[Sequence[str]] = None,
    client_factory: Optional[Any] = None,
    default_fallback_models: Optional[Sequence[str]] = None,
    max_total_seconds: Optional[float] = 40.0,
    validator: Optional[Callable[[T, str], None]] = None,
) -> tuple[T, str]:
    """Ejecuta una llamada estructurada (JSON Schema Pydantic) con failover multi-modelo y reintento ante 503/504."""
    call_t0 = time.perf_counter()
    client = (client_factory or get_genai_client)()
    base_fallbacks = fallback_models if fallback_models is not None else (
        default_fallback_models if default_fallback_models is not None else GEMINI_FALLBACK_MODELS
    )
    candidate_models: list[str] = [preferred_model]
    for m in base_fallbacks:
        if m not in candidate_models:
            candidate_models.append(m)

    now = time.time()
    fresh_models = [
        m
        for m in candidate_models
        if MODEL_QUOTA_COOLDOWN_UNTIL.get(m, 0.0) <= now
        and MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now
    ]
    transient_cooled_models = sorted(
        (
            m
            for m in candidate_models
            if m not in fresh_models
            and MODEL_QUOTA_COOLDOWN_UNTIL.get(m, 0.0) <= now
            and MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now + 3600.0
        ),
        key=lambda m: MODEL_COOLDOWN_UNTIL.get(m, 0.0),
    )
    round_models: list[str] = fresh_models if fresh_models else transient_cooled_models
    if not round_models:
        round_models = [
            m for m in candidate_models if MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now + 3600.0
        ] or candidate_models

    last_error: Optional[Exception] = None
    max_rounds = 1 + len(_TRANSIENT_RETRY_BACKOFFS)
    attempt_idx = 0

    budget_exhausted = False
    for round_idx in range(max_rounds):
        quota_failed_in_call: set[str] = set()
        transient_failed_in_call: set[str] = set()

        for model_name in round_models:
            attempt_idx += 1
            if attempt_idx > 1 and max_total_seconds is not None:
                elapsed_so_far = time.perf_counter() - call_t0
                if elapsed_so_far >= max_total_seconds:
                    logger.warning(
                        "Presupuesto temporal agotado en %s (%.1fs >= %.1fs). Cortando cascada de failover.",
                        step_name,
                        elapsed_so_far,
                        max_total_seconds,
                    )
                    budget_exhausted = True
                    break
            t_attempt = time.perf_counter()
            attempt_usage = {
                "input_tokens": 0,
                "output_tokens": 0,
                "thoughts_tokens": 0,
                "cached_tokens": 0,
                "total_tokens": 0,
            }
            try:
                gen_config_kwargs: dict[str, Any] = {
                    "system_instruction": system_instruction,
                    "temperature": temperature,
                    "response_mime_type": "application/json",
                    "response_schema": schema,
                }
                if timeout_ms is not None:
                    effective_timeout_ms = timeout_ms
                    if max_total_seconds is not None:
                        remaining_ms = int((max_total_seconds - (time.perf_counter() - call_t0)) * 1000)
                        effective_timeout_ms = min(timeout_ms, max(5000, remaining_ms))
                    gen_config_kwargs["http_options"] = types.HttpOptions(timeout=effective_timeout_ms)
                if thinking_level is not None:
                    gen_config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)

                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(**gen_config_kwargs),
                    )
                except Exception as cfg_exc:
                    if "thinking" in str(cfg_exc).lower() and "thinking_config" in gen_config_kwargs:
                        fallback_kwargs = dict(gen_config_kwargs)
                        fallback_kwargs.pop("thinking_config", None)
                        response = client.models.generate_content(
                            model=model_name,
                            contents=prompt,
                            config=types.GenerateContentConfig(**fallback_kwargs),
                        )
                    else:
                        raise

                attempt_usage = extract_genai_usage(response)
                if response.parsed is not None and isinstance(response.parsed, schema):
                    parsed_obj = response.parsed
                else:
                    raw_text = (response.text or "").strip()
                    parsed_obj = schema.model_validate_json(raw_text)

                if validator is not None:
                    validator(parsed_obj, model_name)
                elapsed_ms = round((time.perf_counter() - t_attempt) * 1000, 1)
                if usage_out is not None:
                    usage_out.append(
                        {
                            "step": step_name,
                            "provider": "gemini_llm",
                            "model": model_name,
                            "status": "ok",
                            "api_calls": 1,
                            "latency_ms": elapsed_ms,
                            "attempt": attempt_idx,
                            **attempt_usage,
                        }
                    )
                MODEL_COOLDOWN_UNTIL.pop(model_name, None)
                return parsed_obj, model_name
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                elapsed_ms = round((time.perf_counter() - t_attempt) * 1000, 1)
                is_quota_err = any(code in err_str for code in ("429", "RESOURCE_EXHAUSTED"))
                is_transient_err = any(
                    code in err_str for code in ("503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED")
                )
                is_not_found_err = any(
                    code in err_str for code in ("404", "NOT_FOUND", "is not found", "not supported for generateContent")
                )
                is_truncated_err = "truncada prematuramente" in err_str.lower()
                fail_status = (
                    "failed_429"
                    if is_quota_err
                    else (
                        "failed_503_504"
                        if is_transient_err
                        else (
                            "failed_404"
                            if is_not_found_err
                            else ("failed_truncated" if is_truncated_err else "failed_other")
                        )
                    )
                )
                if usage_out is not None:
                    usage_out.append(
                        {
                            "step": step_name,
                            "provider": "gemini_llm",
                            "model": model_name,
                            "status": fail_status,
                            "api_calls": 1,
                            "latency_ms": elapsed_ms,
                            "attempt": attempt_idx,
                            "error_detail": err_str[:160],
                            **attempt_usage,
                        }
                    )
                if is_quota_err:
                    MODEL_QUOTA_COOLDOWN_UNTIL[model_name] = time.time() + _QUOTA_COOLDOWN_SECONDS
                    quota_failed_in_call.add(model_name)
                    logger.warning(
                        "Modelo %s sin cuota (%s). Cooldown de %.0fs y rotando al siguiente modelo...",
                        model_name,
                        err_str[:120],
                        _QUOTA_COOLDOWN_SECONDS,
                    )
                    continue
                if is_not_found_err:
                    MODEL_COOLDOWN_UNTIL[model_name] = time.time() + NOT_FOUND_COOLDOWN_SECONDS
                    logger.warning(
                        "Modelo %s no encontrado/no soportado en la API (404: %s). Quarantined 24h y probando fallback...",
                        model_name,
                        err_str[:120],
                    )
                    continue
                if is_transient_err:
                    MODEL_COOLDOWN_UNTIL[model_name] = time.time() + _COOLDOWN_SECONDS
                    transient_failed_in_call.add(model_name)
                    logger.warning(
                        "Modelo %s saturado/timeout (%s). Cooldown de %.0fs y rotando al siguiente modelo...",
                        model_name,
                        err_str[:120],
                        _COOLDOWN_SECONDS,
                    )
                    continue
                logger.warning("Error en modelo %s (%s). Probando fallback...", model_name, err_str[:120])
                continue

        if budget_exhausted:
            break
        if round_idx < len(_TRANSIENT_RETRY_BACKOFFS) and transient_failed_in_call:
            now_after = time.time()
            next_models = [
                m
                for m in candidate_models
                if m not in quota_failed_in_call
                and MODEL_QUOTA_COOLDOWN_UNTIL.get(m, 0.0) <= now_after
                and MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now_after + 3600.0
            ]
            if not next_models:
                break
            backoff_sec = _TRANSIENT_RETRY_BACKOFFS[round_idx]
            elapsed_total = time.perf_counter() - call_t0
            if max_total_seconds is not None and (elapsed_total + backoff_sec) >= max_total_seconds:
                logger.warning(
                    "Presupuesto temporal agotado en %s (%.1fs + %.1fs >= %.1fs). Abortando reintentos.",
                    step_name,
                    elapsed_total,
                    backoff_sec,
                    max_total_seconds,
                )
                break
            logger.warning(
                "Todos los modelos sufrieron fallos transitorios/cuota (ronda %d/%d). Esperando %.0fs para reintentar %s...",
                round_idx + 1,
                max_rounds,
                backoff_sec,
                next_models,
            )
            time.sleep(backoff_sec)
            round_models = next_models
        else:
            break

    raise RuntimeError(f"Todos los modelos de la cadena de failover fallaron. Último error: {last_error}")


def generate_content_with_fallback(
    client: Any,
    contents: object,
    config: types.GenerateContentConfig,
    models: Sequence[str] = GEMINI_FALLBACK_MODELS,
    cooldown_sec: float = 90.0,
) -> types.GenerateContentResponse:
    """Ejecuta generate_content con rotación adaptativa y cooldown para tareas de ingesta multimodal."""
    now = time.monotonic()
    ordered_models = sorted(
        models,
        key=lambda m: 1 if _INGEST_COOLDOWN_UNTIL.get(m, 0.0) > now else 0,
    )
    last_err: Optional[Exception] = None
    for model_name in ordered_models:
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last_err = exc
            _INGEST_COOLDOWN_UNTIL[model_name] = time.monotonic() + cooldown_sec
            logger.warning(
                "Aviso: modelo %s devolvió error (%s). Activando cooldown de %.0fs y probando siguiente modelo...",
                model_name,
                exc,
                cooldown_sec,
            )
    raise RuntimeError(f"Todos los modelos de fallback fallaron: {last_err}") from last_err
