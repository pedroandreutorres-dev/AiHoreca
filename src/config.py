"""Configuración centralizada y fábrica de clientes para AiHoreca."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(Path.home() / ".env")

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
QDRANT_STORAGE_DIR = PROJECT_ROOT / "data" / "qdrant_storage"
SESSIONS_DIR = PROJECT_ROOT / "data" / "sessions"
SESSIONS_DB_PATH = SESSIONS_DIR / "aihoreca_sessions.db"
LOGS_DIR = PROJECT_ROOT / "data" / "logs"
CONVERSATIONS_TXT_PATH = LOGS_DIR / "conversaciones.txt"
TURNS_CSV_PATH = LOGS_DIR / "turnos_metricas.csv"
BOUNDARIES_CACHE_PATH = PROCESSED_DATA_DIR / "boundaries_cache.json"
EVALUATION_RESULTS_PATH = PROCESSED_DATA_DIR / "evaluation_results.json"
GOLDEN_PRODUCCION_PATH = PROCESSED_DATA_DIR / "golden_set_produccion.jsonl"
EVALUATION_BASELINE_PATH = PROCESSED_DATA_DIR / "evaluation_baseline.json"

# Parámetros de Sincronización Remota de Telemetría (Opcional via variables de entorno)
HF_SYNC_DEBOUNCE_SECONDS = float(os.getenv("HF_SYNC_DEBOUNCE_SECONDS", "15.0"))

# Política de retención en producción (RGPD art. 5.1.e): sesiones sin actividad durante más de N días se eliminan en origen
SESSION_RETENTION_DAYS = int(os.getenv("SESSION_RETENTION_DAYS", "90"))
DEMO_MAX_TURNS_PER_SESSION = int(os.getenv("DEMO_MAX_TURNS_PER_SESSION", "15"))
DEMO_MIN_SECONDS_BETWEEN_TURNS = float(os.getenv("DEMO_MIN_SECONDS_BETWEEN_TURNS", "4.0"))

# Auditoría local de logs (carpetas ignoradas por Git dentro de data/logs/)
SESSION_ARCHIVE_DIR = LOGS_DIR / "sesiones"
AUDIT_REPORTS_DIR = LOGS_DIR / "auditorias"
AUDIT_CURSOR_PATH = LOGS_DIR / ".sync_cursor.json"
HF_SQUASH_INTERVAL_DAYS = int(os.getenv("HF_SQUASH_INTERVAL_DAYS", "30"))
SESSION_COSTS_HISTORY_PATH = LOGS_DIR / "historico_sesiones_costes.csv"
TURN_COSTS_HISTORY_PATH = LOGS_DIR / "historico_turnos_costes.csv"
COHERE_RERANK_USD_PER_1K_UNITS = float(os.getenv("COHERE_RERANK_USD_PER_1K_UNITS", "2.0"))
USD_TO_EUR_RATE = float(os.getenv("USD_TO_EUR_RATE", "0.92"))

def _parse_models_tuple(raw: str, default: tuple[str, ...]) -> tuple[str, ...]:
    items = tuple(m.strip() for m in (raw or "").split(",") if m.strip())
    return items or default


GEMINI_LITE_MODEL = (os.getenv("GEMINI_LITE_MODEL") or "gemini-3.1-flash-lite").strip()
GEMINI_REASONING_MODEL = (os.getenv("GEMINI_REASONING_MODEL") or "gemini-4-hydrogen").strip()
GEMINI_AUDIT_RETRY_MODEL = (os.getenv("GEMINI_AUDIT_RETRY_MODEL") or "gemini-3-flash-preview").strip()
GEMINI_FALLBACK_MODELS = _parse_models_tuple(
    os.getenv("GEMINI_FALLBACK_MODELS", ""),
    (
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-3.5-flash",
        "gemini-3.6-flash",
        "gemini-3.8-flash",
        "gemini-helium",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite",
    ),
)
EMBEDDING_MODEL = "gemini-embedding-001"
COHERE_RERANK_MODEL = "rerank-multilingual-v3.0"

# Tarifas de referencia por 1M tokens en USD (Paid Tier Standard, verificado 2026-12-23 en ai.google.dev):
# (input, output, cached_input). Nota: en Free Tier los modelos compatibles cuestan $0.
MODEL_RATES_PER_1M_USD: dict[str, tuple[float, float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.40, 0.01),
    "gemini-3.1-flash-lite": (0.25, 1.50, 0.025),
    "gemini-3.1-flash-lite-preview": (0.25, 1.50, 0.025),
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.03),
    "gemini-2.5-flash": (0.30, 2.50, 0.03),
    "gemini-3-flash-preview": (0.50, 3.00, 0.05),
    "gemini-3.5-flash": (0.75, 3.75, 0.075),
    "gemini-3.6-flash": (0.75, 3.75, 0.075),  # Desde 2027-01-01: (1.50, 7.50, 0.15)
    "gemini-3.8-flash": (0.75, 3.75, 0.075),  # Desde 2027-01-01: (1.50, 7.50, 0.15)
    "gemini-4-hydrogen": (1.50, 7.50, 0.075),
    "gemini-helium": (1.50, 7.50, 0.075),
    "gemini-2.5-pro": (1.25, 10.00, 0.125),
    "gemini-3.1-pro-preview": (2.00, 12.00, 0.20),
    "gemini-4-neon": (3.00, 15.00, 0.15),
    "gemini-4-carbon": (4.00, 20.00, 0.20),
    "gemini-embedding-001": (0.15, 0.0, 0.0),
    "gemini-embedding-2": (0.20, 0.0, 0.0),
}
DEFAULT_MODEL_RATE_USD = (0.30, 2.50, 0.03)

# Presupuesto de Recuperación Jerárquica y Cuotas por Capa (Parametrizable por entorno Free Tier vs Paid Tier via .env)
RETRIEVAL_TOP_K_PER_LAYER = int(os.getenv("RETRIEVAL_TOP_K_PER_LAYER", "6"))
RETRIEVAL_FINAL_TOP_K = int(os.getenv("RETRIEVAL_FINAL_TOP_K", "10"))
QUOTA_PROVINCIAL_ARTICLES = int(os.getenv("QUOTA_PROVINCIAL_ARTICLES", "4"))
QUOTA_PROVINCIAL_TABLES = int(os.getenv("QUOTA_PROVINCIAL_TABLES", "2"))
QUOTA_ALEH_CHUNKS = int(os.getenv("QUOTA_ALEH_CHUNKS", "2"))
QUOTA_ESTATUTO_CHUNKS = int(os.getenv("QUOTA_ESTATUTO_CHUNKS", "2"))
MASSIVE_COMPARISON_BATCH_THRESHOLD = int(os.getenv("MASSIVE_COMPARISON_BATCH_THRESHOLD", "6"))
MASSIVE_COMPARISON_BATCH_SIZE = int(os.getenv("MASSIVE_COMPARISON_BATCH_SIZE", "5"))


def load_environment() -> None:
    """Carga variables de entorno desde .env local o desde st.secrets en Streamlit Community Cloud."""
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(Path.home() / ".env")
    try:
        import streamlit as st

        if hasattr(st, "secrets"):
            for k in (
                "GOOGLE_API_KEY",
                "GEMINI_API_KEY",
                "COHERE_API_KEY",
                "HF_LOG_TOKEN",
                "HF_TOKEN",
                "HF_LOG_DATASET_REPO",
                "QDRANT_URL",
                "QDRANT_API_KEY",
                "QDRANT_COLLECTION_NAME",
                "GEMINI_LITE_MODEL",
                "GEMINI_REASONING_MODEL",
                "GEMINI_AUDIT_RETRY_MODEL",
                "GEMINI_FALLBACK_MODELS",
                "CONTACT_EMAIL",
            ):
                if k in st.secrets and not os.getenv(k):
                    os.environ[k] = str(st.secrets[k])
    except Exception:
        pass


DEFAULT_CONTACT_EMAIL = "pedroandreutorres@gmail.com"


def get_contact_email() -> str:
    """Devuelve el correo de contacto público configurado en entorno o `st.secrets` (con fallback al correo de la demo)."""
    load_environment()
    raw = os.getenv("CONTACT_EMAIL")
    if raw is None:
        return DEFAULT_CONTACT_EMAIL
    return raw.strip()


CONTACT_EMAIL = get_contact_email()


def get_qdrant_config() -> tuple[Optional[str], Optional[str], str]:
    """Devuelve (url, api_key, collection_name) para Qdrant Cloud si está configurado; si no, url=None (modo local)."""
    load_environment()
    url = (os.getenv("QDRANT_URL") or "").strip()
    api_key = (os.getenv("QDRANT_API_KEY") or "").strip()
    collection_name = (os.getenv("QDRANT_COLLECTION_NAME") or "aihoreca_legal_corpus").strip()
    if (
        not url
        or "tu-cluster" in url
        or url.endswith("...")
        or (api_key == "...")
    ):
        return None, None, collection_name
    return url, (api_key or None), collection_name


def get_hf_telemetry_config() -> tuple[Optional[str], Optional[str]]:
    """Devuelve (token, dataset_repo) para sincronización remota de logs si ambos están configurados en el entorno."""
    load_environment()
    token = (os.getenv("HF_LOG_TOKEN") or os.getenv("HF_TOKEN") or "").strip()
    repo = (os.getenv("HF_LOG_DATASET_REPO") or "").strip()
    if (
        not token
        or token == "hf_..."
        or not repo
        or "tu-usuario" in repo
    ):
        return None, None
    return token, repo


def get_google_api_key(api_key: Optional[str] = None) -> str:
    """Obtiene y valida la clave GOOGLE_API_KEY desde el entorno."""
    load_environment()
    resolved = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not resolved or "AIza..." in resolved:
        raise ValueError(
            "No se encontró una GOOGLE_API_KEY válida en el archivo .env."
        )
    return resolved


def get_genai_client(api_key: Optional[str] = None) -> genai.Client:
    """Instancia el cliente oficial de Google GenAI SDK con v1beta y timeout de 60s."""
    return genai.Client(
        api_key=get_google_api_key(api_key),
        http_options=types.HttpOptions(timeout=60000, api_version="v1beta"),
    )
