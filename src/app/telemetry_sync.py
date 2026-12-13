"""Sincronizador Asíncrono de Telemetría hacia Almacenamiento Remoto en Hugging Face Hub (`src/app/telemetry_sync.py`).

Resuelve dos problemas de ingeniería en despliegues sobre contenedores efímeros (ej. Streamlit Community Cloud):
1. Restauración al Arranque (`restore_from_hf_if_needed`):
   - Cuando el contenedor despierta o se redespliega con una base SQLite local vacía, descarga automáticamente
     `aihoreca_sessions.db` desde el repositorio Dataset privado configurado en `HF_LOG_DATASET_REPO`, preservando todo el histórico acumulado.
2. Subida Asíncrona con Ventana de Amortiguación (`trigger_async_sync` con Debounce):
   - Agrupa actualizaciones cercanas (ej. varios turnos seguidos o un voto 👍 segundos después de la respuesta)
     en un único commit Git hacia Hugging Face Hub, evitando bloqueos HTTP `429 Too Many Requests` y sin añadir
     latencia perceptible al usuario en el chat.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import threading
import time
from typing import Optional

from src.config import (
    CONVERSATIONS_TXT_PATH,
    HF_SYNC_DEBOUNCE_SECONDS,
    LOGS_DIR,
    SESSIONS_DB_PATH,
    TURNS_CSV_PATH,
    get_hf_telemetry_config,
)
from src.graph.memory import SessionMemoryStore


class HuggingFaceTelemetrySync:
    """Gestor thread-safe de persistencia remota hacia un repositorio Dataset privado en Hugging Face."""

    def __init__(
        self,
        debounce_seconds: Optional[float] = None,
        db_path: Optional[Path] = None,
        txt_path: Optional[Path] = None,
        csv_path: Optional[Path] = None,
    ) -> None:
        self.debounce_seconds = (
            float(debounce_seconds)
            if debounce_seconds is not None
            else HF_SYNC_DEBOUNCE_SECONDS
        )
        self.db_path = Path(db_path or SESSIONS_DB_PATH)
        self.txt_path = Path(txt_path or CONVERSATIONS_TXT_PATH)
        self.csv_path = Path(csv_path or TURNS_CSV_PATH)
        self._lock = threading.Lock()
        self._timer: Optional[threading.Timer] = None
        self._first_pending_ts: Optional[float] = None
        self._upload_in_progress = False
        self._pending_while_uploading = False
        self.last_sync_status: str = "IDLE"
        self.last_sync_at: Optional[str] = None
        self._last_known_remote_sha: str = ""

    def restore_from_hf_if_needed(self, memory_store: SessionMemoryStore) -> bool:
        """Si la base SQLite local no tiene turnos y existe backup en HF Dataset, lo restaura al arrancar."""
        token, repo_id = get_hf_telemetry_config()

        # Verificar cuántos turnos tiene la base SQLite local actual (cerrando explícitamente la conexión)
        local_turn_count = 0
        try:
            with closing(sqlite3.connect(str(memory_store.db_path), timeout=10.0)) as conn:
                row = conn.execute("SELECT COUNT(*) FROM session_turns").fetchone()
                local_turn_count = int(row[0]) if row else 0
        except Exception:
            local_turn_count = 0

        restored = False
        if token and repo_id and local_turn_count == 0:
            try:
                from huggingface_hub import hf_hub_download

                downloaded_db = hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename="aihoreca_sessions.db",
                    token=token,
                )
                if downloaded_db and Path(downloaded_db).exists():
                    memory_store.db_path.parent.mkdir(parents=True, exist_ok=True)
                    # Limpiar posibles archivos WAL/SHM previos antes de restaurar el archivo SQLite
                    for suffix in ("-wal", "-shm"):
                        wal_file = Path(f"{memory_store.db_path}{suffix}")
                        if wal_file.exists():
                            try:
                                wal_file.unlink()
                            except Exception:
                                pass
                    # CRÍTICO: Usar copyfile (no copy2) porque los blobs de la caché de Hugging Face Hub
                    # tienen permisos 0444 (solo lectura) en Linux, y copy2 copiaba ese bit readonly a SQLite.
                    shutil.copyfile(downloaded_db, memory_store.db_path)
                    os.chmod(memory_store.db_path, stat.S_IRUSR | stat.S_IWUSR)
                    memory_store._init_schema()
                    restored = True
                    self.last_sync_status = f"RESTORED_FROM_HF ({repo_id})"
                    try:
                        from huggingface_hub import HfApi

                        info = HfApi(token=token).dataset_info(repo_id=repo_id)
                        self._last_known_remote_sha = str(getattr(info, "sha", "") or "")
                    except Exception:
                        pass
            except Exception as exc:
                self.last_sync_status = f"HF_RESTORE_SKIPPED ({type(exc).__name__})"

        # Asegurar que `conversaciones.txt` y `turnos_metricas.csv` existen y reflejan la BD actual
        try:
            memory_store.export_flat_logs(txt_path=self.txt_path, csv_path=self.csv_path)
        except Exception:
            pass

        return restored

    def trigger_async_sync(self) -> None:
        """Encola una regeneración asíncrona con debounce de logs planos y subida remota (si HF está configurado)."""
        token, repo_id = get_hf_telemetry_config()
        has_hf = bool(token and repo_id)

        with self._lock:
            now = time.monotonic()
            if self._first_pending_ts is None:
                self._first_pending_ts = now

            if self._upload_in_progress:
                self._pending_while_uploading = True
                return

            if self._timer is not None:
                self._timer.cancel()

            # Si lleva más de 45s acumulando cambios, disparamos en 1s; si no, aplicamos debounce normal
            elapsed_waiting = now - self._first_pending_ts
            delay = 1.0 if elapsed_waiting >= 45.0 else self.debounce_seconds

            self._timer = threading.Timer(delay, self._run_background_upload)
            self._timer.daemon = True
            self._timer.start()
            self.last_sync_status = (
                f"QUEUED (en {delay:.0f}s -> {repo_id})"
                if has_hf
                else f"QUEUED_LOCAL (en {delay:.0f}s)"
            )

    def flush_sync_now(self) -> bool:
        """Fuerza una exportación/subida inmediata bloqueante (útil para tests o cierre controlado)."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        return self._run_background_upload()

    def _run_background_upload(self) -> bool:
        token, repo_id = get_hf_telemetry_config()

        with self._lock:
            if self._upload_in_progress:
                self._pending_while_uploading = True
                return False
            self._upload_in_progress = True
            self._first_pending_ts = None
            self._timer = None

        success = False
        try:
            # 1. Regeneración atómica asíncrona de ficheros planos (tanto en local como previo a HF)
            if self.db_path.exists():
                SessionMemoryStore(db_path=self.db_path).export_flat_logs(
                    txt_path=self.txt_path,
                    csv_path=self.csv_path,
                )

            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            if not token or not repo_id:
                self.last_sync_at = now_utc
                self.last_sync_status = f"LOCAL_EXPORTED ({now_utc})"
                success = True
            else:
                from huggingface_hub import HfApi, hf_hub_download

                api = HfApi(token=token)
                current_remote_sha = ""
                try:
                    info = api.dataset_info(repo_id=repo_id)
                    current_remote_sha = str(getattr(info, "sha", "") or "")
                except Exception:
                    current_remote_sha = ""

                # Protección frente a sobrescrituras entre réplicas concurrentes:
                # si el Dataset remoto avanzó desde el último SHA conocido, fusionamos los cambios remotos antes de exportar.
                if (
                    self.db_path.exists()
                    and current_remote_sha
                    and current_remote_sha != self._last_known_remote_sha
                ):
                    try:
                        remote_db = hf_hub_download(
                            repo_id=repo_id,
                            repo_type="dataset",
                            filename="aihoreca_sessions.db",
                            token=token,
                            force_download=True,
                        )
                        if remote_db and Path(remote_db).exists():
                            SessionMemoryStore(db_path=self.db_path).merge_from_sqlite(Path(remote_db))
                            SessionMemoryStore(db_path=self.db_path).export_flat_logs(
                                txt_path=self.txt_path,
                                csv_path=self.csv_path,
                            )
                    except Exception:
                        pass

                staging_dir = LOGS_DIR / ".hf_staging"
                staging_dir.mkdir(parents=True, exist_ok=True)

                # 2. Copia en caliente transaccionalmente segura de SQLite (`sqlite3.backup`)
                if self.db_path.exists():
                    staged_db = staging_dir / "aihoreca_sessions.db"
                    src_conn = sqlite3.connect(str(self.db_path), timeout=15.0)
                    dst_conn = sqlite3.connect(str(staged_db), timeout=15.0)
                    try:
                        with dst_conn:
                            src_conn.backup(dst_conn)
                    finally:
                        dst_conn.close()
                        src_conn.close()

                # 3. Copiar `conversaciones.txt` y `turnos_metricas.csv`
                if self.txt_path.exists():
                    shutil.copy2(self.txt_path, staging_dir / "conversaciones.txt")
                if self.csv_path.exists():
                    shutil.copy2(self.csv_path, staging_dir / "turnos_metricas.csv")

                commit_info = api.upload_folder(
                    repo_id=repo_id,
                    repo_type="dataset",
                    folder_path=str(staging_dir),
                    commit_message=f"Auto-sync telemetria AiHoreca ({now_utc})",
                )
                self._last_known_remote_sha = str(getattr(commit_info, "oid", "") or current_remote_sha)
                self.last_sync_at = now_utc
                self.last_sync_status = f"SYNCED ({now_utc} -> {repo_id})"
                success = True
        except Exception as exc:
            self.last_sync_status = f"SYNC_ERROR ({type(exc).__name__}: {exc})"
        finally:
            retrigger = False
            with self._lock:
                self._upload_in_progress = False
                if self._pending_while_uploading:
                    self._pending_while_uploading = False
                    retrigger = True
            if retrigger:
                self.trigger_async_sync()

        return success

    def pull_latest_from_hf(self, force: bool = False) -> dict[str, object]:
        """Descarga la versión más reciente de los logs y base de sesiones desde Hugging Face Dataset hacia `data/`.

        Si `force=False`, comprueba primero el SHA del último commit en Hugging Face Hub contra el archivo
        local `data/logs/.last_hf_sha` para evitar descargas redundantes si no ha habido actividad en la web.
        """
        token, repo_id = get_hf_telemetry_config()
        if not token or not repo_id:
            return {
                "updated": False,
                "reason": "HF_LOG_TOKEN o HF_LOG_DATASET_REPO no configurados en el entorno (.env).",
            }

        from huggingface_hub import HfApi, hf_hub_download

        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        SESSIONS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        sha_marker = LOGS_DIR / ".last_hf_sha"

        api = HfApi(token=token)
        info = api.dataset_info(repo_id=repo_id)
        remote_sha = str(getattr(info, "sha", "") or "")
        local_sha = sha_marker.read_text(encoding="utf-8").strip() if sha_marker.exists() else ""

        if not force and remote_sha and remote_sha == local_sha and CONVERSATIONS_TXT_PATH.exists():
            return {
                "updated": False,
                "repo_id": repo_id,
                "sha": remote_sha,
                "reason": "Sin cambios remotos desde la última sincronización.",
            }

        downloaded_files: list[str] = []
        targets = (
            ("conversaciones.txt", CONVERSATIONS_TXT_PATH),
            ("turnos_metricas.csv", TURNS_CSV_PATH),
            ("aihoreca_sessions.db", SESSIONS_DB_PATH),
        )
        for remote_name, dest_path in targets:
            try:
                cached_file = hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=remote_name,
                    token=token,
                    force_download=True,
                )
                if cached_file and Path(cached_file).exists():
                    if remote_name == "aihoreca_sessions.db":
                        for suffix in ("-wal", "-shm"):
                            wal_p = Path(f"{dest_path}{suffix}")
                            if wal_p.exists():
                                try:
                                    wal_p.unlink()
                                except Exception:
                                    pass
                    shutil.copyfile(cached_file, dest_path)
                    os.chmod(dest_path, stat.S_IRUSR | stat.S_IWUSR)
                    downloaded_files.append(str(dest_path))
            except Exception:
                continue

        if remote_sha and downloaded_files:
            sha_marker.write_text(remote_sha, encoding="utf-8")
            self._last_known_remote_sha = remote_sha

        return {
            "updated": bool(downloaded_files),
            "repo_id": repo_id,
            "sha": remote_sha,
            "files": downloaded_files,
            "synced_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }


def _cli() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Sincronizador local de logs de telemetría desde Hugging Face Dataset."
    )
    parser.add_argument(
        "--pull",
        action="store_true",
        help="Descarga los últimos logs de Hugging Face si hay un nuevo commit remoto.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fuerza la descarga aunque el SHA remoto coincida con el último descargado.",
    )
    parser.add_argument(
        "--watch",
        type=int,
        default=0,
        metavar="SEGUNDOS",
        help="Modo demonio: comprueba y descarga cambios cada N segundos (ej. --watch 60).",
    )
    args = parser.parse_args()
    syncer = HuggingFaceTelemetrySync()

    if args.watch > 0:
        interval = max(15, args.watch)
        print(f"[AiHoreca Telemetry Watcher] Escuchando cambios cada {interval}s... (Ctrl+C para detener)")
        try:
            while True:
                res = syncer.pull_latest_from_hf(force=args.force)
                if res.get("updated"):
                    print(json.dumps(res, ensure_ascii=False))
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\n[AiHoreca Telemetry Watcher] Detenido.")
    else:
        res = syncer.pull_latest_from_hf(force=args.force)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _cli()
