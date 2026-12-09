"""Motor de Base de Datos Vectorial Híbrida en Qdrant (Vectores Densos Gemini + BM25 FastEmbed + Cohere Rerank)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
import logging
import os
import re
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

import numpy as np
from fastembed import SparseTextEmbedding
from google import genai
from google.genai import types
from qdrant_client import QdrantClient, models

from src.config import (
    BOUNDARIES_CACHE_PATH,
    EMBEDDING_MODEL,
    QDRANT_STORAGE_DIR,
    QUOTA_ALEH_CHUNKS,
    QUOTA_ESTATUTO_CHUNKS,
    QUOTA_PROVINCIAL_ARTICLES,
    QUOTA_PROVINCIAL_TABLES,
    RETRIEVAL_FINAL_TOP_K,
    RETRIEVAL_TOP_K_PER_LAYER,
    get_genai_client,
    get_qdrant_config,
    load_environment,
)
from src.domain.territories import CATALUNYA_SIBLING_PROVINCES
from src.retrieval.chunker import _canonicalize_territory, chunk_all_processed_documents
from src.retrieval.reranker import rerank_and_select_by_territory as _rerank_and_select_impl
from src.retrieval.schemas import LegalChunk, RetrievedDocument
import src.retrieval.table_classifier as tc

logger = logging.getLogger(__name__)

COLLECTION_NAME = "aihoreca_legal_corpus"
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
DENSE_DIMENSION = 3072


class AiHorecaVectorStore:
    """Gestiona la indexación y búsqueda híbrida jerárquica en Qdrant (Local CPU o Qdrant Cloud)."""

    def __init__(
        self,
        storage_dir: Path = QDRANT_STORAGE_DIR,
        collection_name: Optional[str] = None,
        force_local: bool = False,
    ) -> None:
        load_environment()
        qdrant_url, qdrant_api_key, default_collection = get_qdrant_config()
        self.storage_dir = storage_dir
        self.collection_name = collection_name or default_collection
        self.is_cloud = bool(qdrant_url and not force_local)

        # Registro global a nivel de proceso (`sys`) para reutilizar la instancia de Qdrant
        # ante recargas en caliente de Streamlit (@st.cache_resource / importlib.reload) sin colisión de portalocker.
        qdrant_registry: dict[str, QdrantClient] = getattr(sys, "_aihoreca_qdrant_clients", {})
        setattr(sys, "_aihoreca_qdrant_clients", qdrant_registry)

        if self.is_cloud:
            storage_key = f"cloud::{qdrant_url}::{self.collection_name}"
        else:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
            storage_key = str(self.storage_dir.resolve())

        self._storage_key = storage_key
        if storage_key in qdrant_registry and qdrant_registry[storage_key] is not None:
            self.qdrant = qdrant_registry[storage_key]
        else:
            if self.is_cloud:
                logger.info("Conectando a Qdrant Cloud (%s)...", qdrant_url)
                self.qdrant = QdrantClient(
                    url=qdrant_url,
                    api_key=qdrant_api_key,
                    timeout=60,
                )
            else:
                self.qdrant = QdrantClient(path=str(self.storage_dir))
            qdrant_registry[storage_key] = self.qdrant

        self.genai_client: genai.Client = get_genai_client()
        self._sparse_model: Optional[SparseTextEmbedding] = getattr(
            sys, "_aihoreca_sparse_model", None
        )
        self._embed_lock = threading.Lock()
        self._sparse_init_lock = threading.Lock()
        self._dense_inflight: dict[str, threading.Event] = {}
        self._sparse_inflight: dict[str, threading.Event] = {}
        self._dense_query_cache: dict[str, list[float]] = {}
        self._sparse_query_cache: dict[str, models.SparseVector] = {}

    @property
    def sparse_model(self) -> SparseTextEmbedding:
        """Inicializa perezosamente en CPU el modelo léxico BM25 de FastEmbed de forma thread-safe."""
        if self._sparse_model is None:
            with self._sparse_init_lock:
                if self._sparse_model is None:
                    cached = getattr(sys, "_aihoreca_sparse_model", None)
                    if cached is not None:
                        self._sparse_model = cached
                    else:
                        logger.info("Cargando modelo disperso FastEmbed 'Qdrant/bm25' en CPU...")
                        self._sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
                        setattr(sys, "_aihoreca_sparse_model", self._sparse_model)
        return self._sparse_model

    def _ensure_payload_indexes(self) -> None:
        """Crea índices de payload (KEYWORD) necesarios en Qdrant Cloud para filtros eficientes."""
        for field_name in (
            "capa_normativa",
            "provincias_aplicables",
            "tipo_contenido",
            "source_file",
            "territorio",
            "subsector",
        ):
            try:
                self.qdrant.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception as exc:
                logger.debug("Índice de payload '%s' omitido/existente: %s", field_name, exc)

    def ensure_collection(self, recreate: bool = False) -> None:
        """Crea o verifica la colección híbrida (Dense 3072 + Sparse BM25 IDF) e índices de payload."""
        exists = self.qdrant.collection_exists(self.collection_name)
        if exists and recreate:
            logger.info("Eliminando colección previa '%s' para recrearla...", self.collection_name)
            self.qdrant.delete_collection(self.collection_name)
            exists = False

        if not exists:
            logger.info(
                "Creando colección híbrida '%s' (dense=%d Cosine + sparse=BM25 IDF)...",
                self.collection_name,
                DENSE_DIMENSION,
            )
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=DENSE_DIMENSION,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )
        self._ensure_payload_indexes()

    def _get_all_existing_ids(self) -> set[str]:
        """Recupera todos los IDs de la colección mediante scroll paginado (sin límite de 10k)."""
        existing_ids: set[str] = set()
        next_offset = None
        while True:
            points, next_offset = self.qdrant.scroll(
                collection_name=self.collection_name,
                limit=1000,
                offset=next_offset,
                with_payload=False,
                with_vectors=False,
            )
            for pt in points:
                existing_ids.add(str(pt.id))
            if next_offset is None or not points:
                break
        return existing_ids

    def _embed_dense_batch(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        """Genera embeddings densos en lote con gemini-embedding-001 respetando el límite de 30.000 TPM del Free Tier."""
        last_err: Optional[Exception] = None
        for attempt in range(8):
            try:
                resp = self.genai_client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=texts,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                vectors = [list(e.values) for e in resp.embeddings]
                if len(vectors) != len(texts):
                    raise RuntimeError(
                        f"Discrepancia de cardinalidad en embeddings: esperados={len(texts)}, recibidos={len(vectors)}"
                    )
                return vectors
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                if "PerDay" in err_str or "RequestsPerDay" in err_str:
                    raise RuntimeError(
                        f"Cuota diaria agotada en {EMBEDDING_MODEL}: {err_str}"
                    ) from exc
                wait_s = 25.0 if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) else 5.0
                logger.warning(
                    "Ventana TPM (30k tokens/min) de Free Tier alcanzada en %s (intento %d/8). Esperando %.0fs...",
                    EMBEDDING_MODEL,
                    attempt + 1,
                    wait_s,
                )
                time.sleep(wait_s)
        raise RuntimeError(f"Error al generar embeddings densos: {last_err}") from last_err

    def _embed_sparse_batch(self, texts: list[str]) -> list[models.SparseVector]:
        """Genera vectores dispersos BM25 en CPU mediante FastEmbed."""
        sparse_embeddings = list(self.sparse_model.embed(texts))
        return [
            models.SparseVector(
                indices=emb.indices.tolist(),
                values=emb.values.tolist(),
            )
            for emb in sparse_embeddings
        ]

    def _singleflight_query_vector(
        self,
        key: str,
        cache: dict[str, Any],
        inflight: dict[str, threading.Event],
        compute_fn: Callable[[], Any],
    ) -> tuple[Any, bool]:
        """Caché single-flight thread-safe para compartir embeddings entre ramas `Send()` concurrentes."""
        while True:
            with self._embed_lock:
                if key in cache:
                    return cache[key], True
                wait_evt = inflight.get(key)
                if wait_evt is None:
                    own_evt = threading.Event()
                    inflight[key] = own_evt
                    break
            wait_evt.wait()

        try:
            vec = compute_fn()
            with self._embed_lock:
                if len(cache) >= 64:
                    oldest_key = next(iter(cache))
                    cache.pop(oldest_key, None)
                cache[key] = vec
            return vec, False
        finally:
            with self._embed_lock:
                inflight.pop(key, None)
                own_evt.set()

    def _get_query_dense_vec(
        self,
        query: str,
        usage_out: Optional[list[dict[str, Any]]] = None,
        step_name: str = "embed_query",
    ) -> list[float]:
        """Obtiene o calcula el embedding denso de una consulta evitando llamadas duplicadas en paralelo."""
        t0 = time.perf_counter()
        vec, from_cache = self._singleflight_query_vector(
            key=query,
            cache=self._dense_query_cache,
            inflight=self._dense_inflight,
            compute_fn=lambda: self._embed_dense_batch([query], task_type="RETRIEVAL_QUERY")[0],
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        if usage_out is not None:
            usage_out.append(
                {
                    "step": step_name,
                    "provider": "gemini_embedding",
                    "model": EMBEDDING_MODEL,
                    "status": "cache_hit" if from_cache else "ok",
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "thoughts_tokens": 0,
                    "cached_tokens": 0,
                    "total_tokens": 0,
                    "api_calls": 0 if from_cache else 1,
                    "cache_hit": from_cache,
                    "chars": len(query or ""),
                    "latency_ms": elapsed_ms,
                }
            )
        return vec

    def _get_query_sparse_vec(self, query: str) -> models.SparseVector:
        """Obtiene o calcula el vector BM25 disperso de una consulta con caché single-flight en CPU."""
        vec, _ = self._singleflight_query_vector(
            key=query,
            cache=self._sparse_query_cache,
            inflight=self._sparse_inflight,
            compute_fn=lambda: self._embed_sparse_batch([query])[0],
        )
        return vec

    def index_chunks(
        self,
        chunks: list[LegalChunk],
        batch_size: int = 96,
        recreate: bool = False,
        replace_source_files: Optional[list[str]] = None,
    ) -> int:
        """Indexa de forma incremental los LegalChunk en Qdrant (permite actualizar solo documentos específicos)."""
        self.ensure_collection(recreate=recreate)

        replace_mode = bool(replace_source_files and not recreate)
        if replace_mode:
            target_set = set(replace_source_files or [])
            pending_chunks = [c for c in chunks if c.source_file in target_set]
            existing_count = 0
        else:
            existing_ids = self._get_all_existing_ids()
            pending_chunks = [c for c in chunks if c.chunk_id not in existing_ids]
            existing_count = len(existing_ids)

        if not pending_chunks:
            count_now = (
                self.qdrant.count(collection_name=self.collection_name).count
                if replace_mode
                else existing_count
            )
            logger.info(
                "La colección '%s' ya contiene los %d chunks indexados.",
                self.collection_name,
                count_now,
            )
            return count_now

        logger.info(
            "Chunks ya presentes en Qdrant: %s | Chunks pendientes de indexar: %d",
            "reemplazo atómico" if replace_mode else str(existing_count),
            len(pending_chunks),
        )

        # Agrupar en lotes acotados por número de ítems (<=25) y caracteres (<=24.000 chars ~ <=14k tokens incluso en tablas numéricas densas < 30k TPM)
        batches: list[list[LegalChunk]] = []
        current_batch: list[LegalChunk] = []
        current_chars = 0
        max_batch_chars = 24000
        max_items = min(batch_size, 25)

        for ch in pending_chunks:
            ch_len = len(ch.text)
            if current_batch and (
                len(current_batch) >= max_items or current_chars + ch_len > max_batch_chars
            ):
                batches.append(current_batch)
                current_batch = []
                current_chars = 0
            current_batch.append(ch)
            current_chars += ch_len
        if current_batch:
            batches.append(current_batch)

        processed_so_far = 0
        total_pending = len(pending_chunks)
        staged_points: list[models.PointStruct] = []
        for b_idx, batch in enumerate(batches, start=1):
            batch_texts = [c.text for c in batch]
            logger.info(
                "Indexando lote %d/%d (%d chunks, %d chars | %d/%d pendientes)...",
                b_idx,
                len(batches),
                len(batch),
                sum(len(t) for t in batch_texts),
                processed_so_far + len(batch),
                total_pending,
            )
            dense_vecs = self._embed_dense_batch(
                batch_texts, task_type="RETRIEVAL_DOCUMENT"
            )
            sparse_vecs = self._embed_sparse_batch(batch_texts)

            points: list[models.PointStruct] = []
            for chunk, d_vec, s_vec in zip(batch, dense_vecs, sparse_vecs, strict=True):
                points.append(
                    models.PointStruct(
                        id=chunk.chunk_id,
                        vector={
                            DENSE_VECTOR_NAME: d_vec,
                            SPARSE_VECTOR_NAME: s_vec,
                        },
                        payload=chunk.model_dump(),
                    )
                )

            if replace_mode:
                staged_points.extend(points)
            else:
                self.qdrant.upsert(
                    collection_name=self.collection_name,
                    points=points,
                )
            processed_so_far += len(batch)

        if replace_mode and staged_points:
            logger.info(
                "Actualización atómica: eliminando puntos previos de %s y subiendo %d puntos...",
                replace_source_files,
                len(staged_points),
            )
            self.qdrant.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="source_file",
                                match=models.MatchAny(any=replace_source_files),
                            )
                        ]
                    )
                ),
            )
            for idx in range(0, len(staged_points), 30):
                self.qdrant.upsert(
                    collection_name=self.collection_name,
                    points=staged_points[idx : idx + 30],
                )

        final_count = self.qdrant.count(collection_name=self.collection_name).count
        logger.info(
            "Indexación completada: %d puntos almacenados en '%s'.",
            final_count,
            self.collection_name,
        )
        return final_count

    def close(self) -> None:
        """Cierra limpiamente el cliente Qdrant (Local o Cloud) y limpia el registro de proceso."""
        qdrant_registry: dict[str, QdrantClient] = getattr(sys, "_aihoreca_qdrant_clients", {})
        storage_key = getattr(self, "_storage_key", str(self.storage_dir.resolve()))
        qdrant_registry.pop(storage_key, None)
        try:
            self.qdrant.close()
        except Exception:
            pass

    @staticmethod
    def _build_filter(
        capa_normativa: Optional[str] = None,
        provincia: Optional[str] = None,
        tipo_contenido: Optional[str] = None,
        subsector: Optional[str] = None,
    ) -> Optional[models.Filter]:
        """Construye el filtro determinista de metadatos (payload) para Qdrant."""
        must_conditions: list[models.Condition] = []
        if capa_normativa:
            must_conditions.append(
                models.FieldCondition(
                    key="capa_normativa",
                    match=models.MatchValue(value=capa_normativa),
                )
            )
        if provincia:
            prov_tokens = [
                p.strip(" _")
                for p in re.split(r"[,/|]|\s+y\s+", provincia)
                if p.strip(" _")
            ]
            norm_provincias = list(
                dict.fromkeys(
                    canon
                    for tok in prov_tokens
                    if (canon := _canonicalize_territory(tok))
                )
            )
            if len(norm_provincias) == 1:
                must_conditions.append(
                    models.FieldCondition(
                        key="provincias_aplicables",
                        match=models.MatchValue(value=norm_provincias[0]),
                    )
                )
            elif len(norm_provincias) > 1:
                must_conditions.append(
                    models.FieldCondition(
                        key="provincias_aplicables",
                        match=models.MatchAny(any=norm_provincias),
                    )
                )
        if tipo_contenido:
            must_conditions.append(
                models.FieldCondition(
                    key="tipo_contenido",
                    match=models.MatchValue(value=tipo_contenido),
                )
            )
        if subsector:
            must_conditions.append(
                models.FieldCondition(
                    key="subsector",
                    match=models.MatchValue(value=subsector),
                )
            )
        return models.Filter(must=must_conditions) if must_conditions else None

    def hybrid_search(
        self,
        query: str,
        capa_normativa: Optional[str] = None,
        provincia: Optional[str] = None,
        tipo_contenido: Optional[str] = None,
        subsector: Optional[str] = None,
        top_k: int = 6,
        dense_query_vec: Optional[list[float]] = None,
        sparse_query_vec: Optional[models.SparseVector] = None,
        include_vectors: bool = True,
        usage_out: Optional[list[dict[str, Any]]] = None,
        step_name: str = "embed_hybrid_search",
    ) -> list[RetrievedDocument]:
        """Ejecuta búsqueda híbrida nativa en Qdrant (Prefetch Dense + Prefetch BM25 -> Fusión RRF)."""
        d_vec = (
            dense_query_vec
            if dense_query_vec is not None
            else self._get_query_dense_vec(query, usage_out=usage_out, step_name=step_name)
        )
        s_vec = (
            sparse_query_vec
            if sparse_query_vec is not None
            else self._embed_sparse_batch([query])[0]
        )
        q_filter = self._build_filter(
            capa_normativa=capa_normativa,
            provincia=provincia,
            tipo_contenido=tipo_contenido,
            subsector=subsector,
        )

        q_dense = np.asarray(d_vec, dtype=np.float32) if include_vectors else None
        q_norm = (float(np.linalg.norm(q_dense)) or 1.0) if q_dense is not None else 1.0

        prefetch_limit = max(top_k * 3, 15)
        result = self.qdrant.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=d_vec,
                    using=DENSE_VECTOR_NAME,
                    filter=q_filter,
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=s_vec,
                    using=SPARSE_VECTOR_NAME,
                    filter=q_filter,
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
            with_vectors=[DENSE_VECTOR_NAME] if include_vectors else False,
        )

        docs: list[RetrievedDocument] = []
        for pt in result.points:
            rrf_score = float(pt.score or 0.0)
            cos_score = rrf_score
            if q_dense is not None and isinstance(pt.vector, dict) and DENSE_VECTOR_NAME in pt.vector:
                d_arr = np.asarray(pt.vector[DENSE_VECTOR_NAME], dtype=np.float32)
                d_norm = float(np.linalg.norm(d_arr)) or 1.0
                cos_score = float(np.dot(q_dense, d_arr) / (q_norm * d_norm))
            calibrated = round(0.75 * cos_score + 0.25 * rrf_score, 4) if include_vectors else round(rrf_score, 4)
            docs.append(
                self._point_to_retrieved_doc(
                    pt,
                    score=rrf_score,
                    calibrated_score=calibrated,
                )
            )
        return docs

    @staticmethod
    def _point_to_retrieved_doc(
        pt: Any,
        *,
        score: float,
        calibrated_score: float,
    ) -> RetrievedDocument:
        """Convierte un punto devuelto por Qdrant en un `RetrievedDocument` normalizado."""
        payload = pt.payload or {}
        return RetrievedDocument(
            chunk_id=str(pt.id),
            score=score,
            rerank_score=calibrated_score,
            capa_normativa=payload.get("capa_normativa", "convenio_provincial"),
            territorio=payload.get("territorio", ""),
            subsector=payload.get("subsector") or "general",
            norma_titulo=payload.get("norma_titulo", ""),
            titulo_o_capitulo=payload.get("titulo_o_capitulo", ""),
            articulo=payload.get("articulo", ""),
            tipo_contenido=payload.get("tipo_contenido", "articulo"),
            source_file=payload.get("source_file", ""),
            text=payload.get("text", ""),
        )

    def sparse_topic_search(
        self,
        topic_query: str,
        *,
        capa_normativa: str,
        provincia: str,
        tipo_contenido: str = "articulo",
        subsector: Optional[str] = None,
        top_k: int = 2,
    ) -> list[RetrievedDocument]:
        """Ejecuta búsqueda dispersa BM25 pura por tema en Qdrant sin llamadas a embeddings densos."""
        if getattr(self, "qdrant", None) is None:
            return []
        sparse_vec = self._get_query_sparse_vec(topic_query)
        q_filter = self._build_filter(
            capa_normativa=capa_normativa,
            provincia=provincia,
            tipo_contenido=tipo_contenido,
            subsector=subsector,
        )
        result = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=sparse_vec,
            using=SPARSE_VECTOR_NAME,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        return [
            self._point_to_retrieved_doc(
                pt,
                score=float(pt.score or 0.0),
                calibrated_score=round(float(pt.score or 0.0), 4),
            )
            for pt in result.points
        ]

    _DOC_SUBSECTOR_INCLUDE = tc.DOC_SUBSECTOR_INCLUDE
    _SPLIT_TERRITORIES_CACHE: Optional[tuple[tuple[int, int], set[str]]] = None

    @staticmethod
    def _extract_chunk_year(doc: RetrievedDocument) -> int:
        """Delegado hacia `src.retrieval.table_classifier.extract_chunk_year`."""
        return tc.extract_chunk_year(doc)

    @classmethod
    def _extract_chunk_date_span(cls, doc: RetrievedDocument) -> Optional[tuple[date, date]]:
        """Delegado hacia `src.retrieval.table_classifier.extract_chunk_date_span`."""
        return tc.extract_chunk_date_span(doc)

    @classmethod
    def _select_preferred_monetary_tables(
        cls,
        docs: list[RetrievedDocument],
        explicit_years: list[int],
        reference_date: Optional[date] = None,
    ) -> set[str]:
        """Delegado hacia `src.retrieval.table_classifier.select_preferred_monetary_tables`."""
        return tc.select_preferred_monetary_tables(
            docs=docs,
            explicit_years=explicit_years,
            reference_date=reference_date,
        )

    @staticmethod
    def _extract_aleh_area_pattern(role_context: Optional[str]) -> Optional[re.Pattern]:
        """Delegado hacia `src.retrieval.table_classifier.extract_aleh_area_pattern`."""
        return tc.extract_aleh_area_pattern(role_context)

    @staticmethod
    def _doc_matches_area(doc: RetrievedDocument, area_pattern: Optional[re.Pattern]) -> bool:
        """Delegado hacia `src.retrieval.table_classifier.doc_matches_area`."""
        return tc.doc_matches_area(doc, area_pattern)

    @staticmethod
    def _will_use_cohere(use_cohere_rerank: bool) -> bool:
        """Determina si Cohere Rerank está habilitado y dispone de clave configurada."""
        cohere_key = os.getenv("COHERE_API_KEY", "").strip()
        return bool(use_cohere_rerank and cohere_key and not cohere_key.startswith("..."))

    @staticmethod
    def _build_search_query(query: str, role_context: Optional[str]) -> str:
        """Delegado hacia `src.retrieval.table_classifier.build_search_query`."""
        return tc.build_search_query(query, role_context)

    @staticmethod
    def _is_remuneration_query(query: str) -> bool:
        """Delegado hacia `src.retrieval.table_classifier.is_remuneration_query`."""
        return tc.is_remuneration_query(query)

    @classmethod
    def _clean_intent_query(
        cls,
        query: str,
        rerank_query: Optional[str] = None,
        role_context: Optional[str] = None,
    ) -> str:
        """Delegado hacia `src.retrieval.table_classifier.clean_intent_query`."""
        return tc.clean_intent_query(query, rerank_query=rerank_query, role_context=role_context)

    @classmethod
    def _needs_table_retrieval(
        cls,
        query: str,
        rerank_query: Optional[str] = None,
        role_context: Optional[str] = None,
    ) -> bool:
        """Delegado hacia `src.retrieval.table_classifier.needs_table_retrieval`."""
        return tc.needs_table_retrieval(query, rerank_query=rerank_query, role_context=role_context)

    @classmethod
    def _stem_variants(cls, stem: str) -> tuple[str, ...]:
        """Delegado hacia `src.retrieval.table_classifier.stem_variants`."""
        return tc.stem_variants(stem)

    @staticmethod
    def _build_role_stems(role_context: Optional[str]) -> list[str]:
        """Delegado hacia `src.retrieval.table_classifier.build_role_stems`."""
        return tc.build_role_stems(role_context)

    @classmethod
    def _resolve_role_stems_for_docs(
        cls,
        role_context: Optional[str],
        docs: list[RetrievedDocument],
    ) -> list[str]:
        """Delegado hacia `src.retrieval.table_classifier.resolve_role_stems_for_docs`."""
        return tc.resolve_role_stems_for_docs(role_context, docs)

    @classmethod
    def _line_matches_all_stems(cls, surface: str, role_stems: list[str]) -> bool:
        """Delegado hacia `src.retrieval.table_classifier.line_matches_all_stems`."""
        return tc.line_matches_all_stems(surface, role_stems)

    @classmethod
    def _matches_role_stem(cls, doc: RetrievedDocument, role_stems: list[str]) -> bool:
        """Delegado hacia `src.retrieval.table_classifier.matches_role_stem`."""
        return tc.matches_role_stem(doc, role_stems)

    @classmethod
    def _matches_primary_role_stem(cls, doc: RetrievedDocument, role_stems: list[str]) -> bool:
        """Delegado hacia `src.retrieval.table_classifier.matches_primary_role_stem`."""
        return tc.matches_primary_role_stem(doc, role_stems)

    @classmethod
    def get_split_subsector_territories(cls) -> set[str]:
        """Descubre dinámicamente territorios con convenios separados (alojamiento vs restauración)."""
        cache_path = BOUNDARIES_CACHE_PATH
        if not cache_path.exists():
            return set()
        try:
            st = cache_path.stat()
            sig = (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return set()
        cached = cls._SPLIT_TERRITORIES_CACHE
        if cached is not None and cached[0] == sig:
            return set(cached[1])
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return set()
        subsectors_by_terr: dict[str, set[str]] = {}
        for info in data.values():
            if not isinstance(info, dict):
                continue
            raw_t = str(info.get("territorio", "")).strip()
            sub = str(info.get("subsector") or "general").lower().strip()
            if raw_t and raw_t != "estatal" and sub in ("alojamiento", "restauracion"):
                canon = _canonicalize_territory(raw_t)
                subsectors_by_terr.setdefault(canon, set()).add(sub)
        split_terrs = {t for t, subs in subsectors_by_terr.items() if len(subs) >= 2}
        cls._SPLIT_TERRITORIES_CACHE = (sig, split_terrs)
        return set(split_terrs)

    @classmethod
    def _extract_query_agreement_subsector(
        cls,
        clean_query: str,
        role_context: Optional[str] = None,
    ) -> Optional[str]:
        """Delegado hacia `src.retrieval.table_classifier.extract_query_agreement_subsector`."""
        return tc.extract_query_agreement_subsector(clean_query, role_context=role_context)

    @classmethod
    def _extract_query_establishment_subsector(cls, clean_query: str) -> Optional[str]:
        """Delegado hacia `src.retrieval.table_classifier.extract_query_establishment_subsector`."""
        return tc.extract_query_establishment_subsector(clean_query)

    @classmethod
    def _doc_matches_establishment_subsector(
        cls,
        doc: RetrievedDocument,
        subsector: Optional[str],
    ) -> bool:
        """Delegado hacia `src.retrieval.table_classifier.doc_matches_establishment_subsector`."""
        return tc.doc_matches_establishment_subsector(doc, subsector)

    @staticmethod
    def _extract_query_establishment_tier(clean_query: str) -> Optional[tuple[str, int]]:
        """Delegado hacia `src.retrieval.table_classifier.extract_query_establishment_tier`."""
        return tc.extract_query_establishment_tier(clean_query)

    @staticmethod
    def _doc_establishment_tier_clauses(
        doc: RetrievedDocument,
        tier_kind: Optional[str],
    ) -> list[set[int]]:
        """Delegado hacia `src.retrieval.table_classifier.doc_establishment_tier_clauses`."""
        return tc.doc_establishment_tier_clauses(doc, tier_kind)

    @classmethod
    def _doc_matches_establishment_tier(
        cls,
        doc: RetrievedDocument,
        tier_kind: Optional[str],
        tier_num: Optional[int],
    ) -> bool:
        """Delegado hacia `src.retrieval.table_classifier.doc_matches_establishment_tier`."""
        return tc.doc_matches_establishment_tier(doc, tier_kind, tier_num)

    @classmethod
    def _doc_declares_conflicting_establishment_tier(
        cls,
        doc: RetrievedDocument,
        tier_kind: Optional[str],
        tier_num: Optional[int],
    ) -> bool:
        """Delegado hacia `src.retrieval.table_classifier.doc_declares_conflicting_establishment_tier`."""
        return tc.doc_declares_conflicting_establishment_tier(doc, tier_kind, tier_num)

    @staticmethod
    def _is_monetary_table(doc: RetrievedDocument) -> bool:
        """Delegado hacia `src.retrieval.table_classifier.is_monetary_table`."""
        return tc.is_monetary_table(doc)

    @staticmethod
    def _is_auxiliary_concepts_table(doc: RetrievedDocument) -> bool:
        """Delegado hacia `src.retrieval.table_classifier.is_auxiliary_concepts_table`."""
        return tc.is_auxiliary_concepts_table(doc)

    @classmethod
    def _is_classification_level_table(
        cls,
        doc: RetrievedDocument,
        include_seniority_tables: bool = False,
    ) -> bool:
        """Delegado hacia `src.retrieval.table_classifier.is_classification_level_table`."""
        return tc.is_classification_level_table(doc, include_seniority_tables=include_seniority_tables)

    @staticmethod
    def _deduplicate_docs(items: list[RetrievedDocument]) -> list[RetrievedDocument]:
        """Deduplica fragmentos preservando orden de llegada y primera aparición."""
        out: list[RetrievedDocument] = []
        seen_ids: set[str] = set()
        for item in items:
            if item.chunk_id not in seen_ids:
                out.append(item)
                seen_ids.add(item.chunk_id)
        return out

    def _run_query_specs(
        self,
        query_specs: list[tuple[str, dict]],
    ) -> dict[str, list[RetrievedDocument]]:
        """Ejecuta múltiples búsquedas híbridas en paralelo cuando se usa Qdrant Cloud."""
        if self.is_cloud and len(query_specs) > 1:
            with ThreadPoolExecutor(max_workers=len(query_specs)) as pool:
                futures = {key: pool.submit(self.hybrid_search, **kw) for key, kw in query_specs}
                return {key: fut.result() for key, fut in futures.items()}
        return {key: self.hybrid_search(**kw) for key, kw in query_specs}

    _ASPECT_STOPWORDS: frozenset[str] = frozenset({
        "para", "sobre", "como", "segun", "desde", "hasta", "entre", "este", "esta", "estos",
        "estas", "caso", "turno", "actual", "trabajador", "trabajadora", "convenio", "hosteleria",
        "provincia", "provincial", "estatal", "articulo", "calculo", "importe", "bruto", "neto",
        "mensual", "anual", "salario", "sueldo", "base", "tabla", "tablas", "derecho", "aplicable",
        "condiciones", "laboral", "empresa", "centro", "trabajo", "escenario", "comparativa",
        "regulacion", "puesto", "cargo", "categoria", "plaza", "modalidad", "funcion", "funciones",
        "normativa", "regimen", "sistema", "especial", "general",
    })

    @classmethod
    def _extract_dynamic_aspect_bm25_queries(
        cls,
        aspectos: Optional[list[str]],
        matched_specs: list[str],
    ) -> list[str]:
        """#1c Construye consultas BM25 dinámicas para aspectos del router no cubiertos ya por _TOPIC_BM25_SPECS."""
        if not aspectos:
            return []
        already_matched_surface = " ".join(matched_specs).lower()
        out: list[str] = []
        for asp in aspectos:
            clean = str(asp or "").strip()
            if not clean:
                continue
            nfkd = unicodedata.normalize("NFKD", clean.lower())
            plain = "".join(c for c in nfkd if not unicodedata.combining(c))
            if any(re.search(pat, clean) for _, pat, _ in cls._TOPIC_BM25_SPECS):
                continue
            tokens = [
                tok
                for tok in re.findall(r"[a-z0-9]{4,}", plain)
                if tok not in cls._ASPECT_STOPWORDS
            ]
            # Evitar lanzar consultas BM25 redundantes si todos los tokens ya están en las specs previas
            novel_tokens = [t for t in tokens if t[:5] not in already_matched_surface]
            if novel_tokens:
                q_str = " ".join(dict.fromkeys(tokens))
                if q_str not in out:
                    out.append(q_str)
                    already_matched_surface += f" {q_str}"
        return out

    def retrieve_state_layer_candidates(
        self,
        query: str,
        top_k_per_layer: int = RETRIEVAL_TOP_K_PER_LAYER,
        use_cohere_rerank: bool = True,
        role_context: Optional[str] = None,
        usage_out: Optional[list[dict[str, Any]]] = None,
        aspectos_a_resolver: Optional[list[str]] = None,
    ) -> list[RetrievedDocument]:
        """Rama paralela B1: recupera candidatos de Estatuto de los Trabajadores y VI ALEH."""
        search_query = self._build_search_query(query, role_context)
        d_vec = self._get_query_dense_vec(
            search_query,
            usage_out=usage_out,
            step_name="embed_state_layers",
        )
        sparse_input = (
            f"{search_query} {' '.join(aspectos_a_resolver)}"
            if aspectos_a_resolver
            else search_query
        )
        s_vec = self._get_query_sparse_vec(sparse_input)
        include_vectors = not self._will_use_cohere(use_cohere_rerank)

        query_specs: list[tuple[str, dict]] = [
            (
                "et",
                {
                    "query": search_query,
                    "capa_normativa": "estatuto_trabajadores",
                    "top_k": top_k_per_layer,
                    "dense_query_vec": d_vec,
                    "sparse_query_vec": s_vec,
                    "include_vectors": include_vectors,
                },
            ),
            (
                "aleh",
                {
                    "query": search_query,
                    "capa_normativa": "aleh_estatal",
                    "top_k": max(top_k_per_layer + 4, 10),
                    "dense_query_vec": d_vec,
                    "sparse_query_vec": s_vec,
                    "include_vectors": include_vectors,
                },
            ),
        ]
        layer_results = self._run_query_specs(query_specs)
        return self._deduplicate_docs(layer_results["et"] + layer_results["aleh"])

    _TOPIC_BM25_SPECS: tuple[tuple[str, str, str], ...] = (
        (
            "pagas_extra",
            r"(?i)pagas?\s+extra|gratificaci[óo][ns]",
            "pagas extraordinarias gratificaciones extraordinarias gratificacións extraordinarias",
        ),
        (
            "horas_extra",
            r"(?i)horas?\s+extra|divisor\s+anual",
            "horas extraordinarias hora extraordinaria horas extras valor hora ordinaria recargo divisor anual",
        ),
        (
            "nocturnidad",
            r"(?i)nocturn",
            "nocturnidad nocturnidade jornada nocturna xornada nocturna horas nocturnas trabajo nocturno traballo nocturno complemento nocturno recargo",
        ),
        (
            "jornada",
            r"(?i)(?:jornada|xornada)\s+(?:ordinaria|de\s+traba(?:jo|llo)|laboral|anual|semanal|m[áa]xima)|horas?\s+(?:anua(?:les|is)|semanales)",
            "jornada de trabajo jornada laboral xornada laboral xornada de traballo jornada máxima anual horas anuales 40 horas semanales",
        ),
        (
            "descanso_semanal",
            r"(?i)descansos?\s+semanal(?:es)?",
            "descanso semanal descansos semanales días consecutivos fin de semana libranza",
        ),
        (
            "vacaciones",
            r"(?i)vacaci[óo]n(?:es|s)",
            "vacaciones vacacións anuales días naturales periodo disfrute desfrute",
        ),
        (
            "ipc",
            r"(?i)\bipc\b|revisi[óo]n\s+salarial|paritaria|paga\s+[úu]nica|plus\s+(?:de\s+)?transporte",
            "revisión salarial ipc comisión paritaria cláusula garantía paga única plus transporte",
        ),
        (
            "economato",
            r"(?i)economato",
            "economato cooperativas de consumo ayuda economato extrasalarial",
        ),
        (
            "manutencion",
            r"(?i)\bmanutenci[óo]n\b",
            "complemento por manutención manutencion comidas cenas especie alojamiento",
        ),
        (
            "formacion",
            r"(?i)(?:plus|complemento)(?:\s+\w+){0,2}\s+formaci[óo]n",
            "plus compensatorio de formación complemento por formación planes de formación",
        ),
        (
            "domingos_festivos",
            r"(?i)domingos?\s+y\s+festivos?|plus(?:es)?\s+(?:de\s+|salarial\s+de\s+)?(?:domingos?|festivos?|puntualidad|productividad|asistencia)",
            "plus salarial de domingos plus salarial de festivos plus salarial de productividad asistencia puntualidad domingos y festivos",
        ),
        (
            "ropa_trabajo",
            r"(?i)ropa\s+de\s+trabajo|uniform(?:e|idad)",
            "ropa de trabajo uniforme compensación vestuario",
        ),
        (
            "asuntos_propios",
            r"(?i)asuntos?\s+propios?",
            "días por asuntos propios asuntos propios permiso licencia retribuida",
        ),
        (
            "festivos",
            r"(?i)\b(?:d[íi]as?\s+)?festiv[oa]s?\b|fiestas?\s+abonables",
            "fiestas abonables y no recuperables día festivo trabajado compensación en metálico",
        ),
        (
            "lgtbi",
            r"(?i)\blgtbi\+?\b|diversidad\s+sexogen[ée]rica|igualdad\s+y\s+no\s+discriminaci[óo]n",
            "medidas para la igualdad y no discriminación personas LGTBI protocolo acoso RD 1026/2024",
        ),
        (
            "bocadillo",
            r"(?i)\bbocadillo\b|pausa\s+(?:en\s+|de\s+)?(?:la\s+)?jornada",
            "descanso de bocadillo veinte minutos trabajo efectivo distribución diaria jornada",
        ),
        (
            "desplazamiento",
            r"(?i)plus\s+(?:de\s+)?(?:desplazamiento|distancia)",
            "plus de desplazamiento plus de distancia límites urbanos medio de transporte locomoción",
        ),
        (
            "herramientas",
            r"(?i)(?:desgaste\s+de\s+)?herramientas|[úu]tiles\s+y\s+herramientas",
            "desgaste de herramientas utiles y herramientas utensilios particulares cuchillos personal de cocina",
        ),
        (
            "residencia",
            r"(?i)(?:plus|complemento|indemnizaci[óo]n)\s+(?:de\s+|por\s+)?residencia|\bresidencia\b",
            "plus de residencia complemento residencia indemnizacion por residencia cuantia mensual porcentaje salario base",
        ),
        (
            "vinculacion",
            r"(?i)(?:plus|complemento|premio|compensaci[óo]n)\s+(?:de\s+|por\s+)?vinculaci[óo]n|(?<!\bno\s)\bvinculaci[óo]n\b",
            "plus de vinculacion premio vinculacion compensacion por vinculacion antiguedad consolidada trienios cuatrienios",
        ),
        (
            "garantizado",
            r"(?i)(?:complemento|salario)\s+garantizado|garant[íi]a\s+m[íi]nima|\bplus\s+smi\b",
            "salario garantizado complemento garantizado garantia minima salario minimo interprofesional smi",
        ),
        (
            "bolsa_vacaciones",
            r"(?i)bolsa\s+de\s+vacaciones",
            "bolsa de vacaciones cuantia anual vacaciones retribuidas",
        ),
        (
            "servicios_extras",
            r"(?i)servicios?\s+extras?(?:ordinarios)?",
            "servicios extras servicios extraordinarios banquetes comuniones bautizos bodas",
        ),
        (
            "conceptos_no_salariales",
            r"(?i)conceptos?\s+no\s+salariales?|concepto\s+econ[óo]mico",
            "conceptos no salariales concepto economico vestuario calzado mantenimiento ropa",
        ),
    )

    def retrieve_territory_candidates(
        self,
        query: str,
        provincia: str,
        top_k_per_layer: int = RETRIEVAL_TOP_K_PER_LAYER,
        use_cohere_rerank: bool = True,
        role_context: Optional[str] = None,
        usage_out: Optional[list[dict[str, Any]]] = None,
        topic_source_query: Optional[str] = None,
        aspectos_a_resolver: Optional[list[str]] = None,
        requiere_tablas_salariales: Optional[bool] = None,
    ) -> list[RetrievedDocument]:
        """Rama paralela B1 por territorio: recupera articulado, tablas estratificadas y anexos de un único convenio."""
        norm_p = provincia.lower().strip()
        search_query = self._build_search_query(query, role_context)
        d_vec = self._get_query_dense_vec(
            search_query,
            usage_out=usage_out,
            step_name=f"embed_territory_{norm_p}",
        )
        s_vec = self._get_query_sparse_vec(search_query)
        include_vectors = not self._will_use_cohere(use_cohere_rerank)

        explicit_years = [2000 + int(m.group(1)) for m in re.finditer(r"\b2\.?0(2[3-9])\b", query)]
        is_remuneration_query = (
            self._is_remuneration_query(query)
            if requiere_tablas_salariales is None
            else bool(requiere_tablas_salariales)
        )
        fetch_tables = requiere_tablas_salariales is not False
        include_seniority_tables = bool(
            re.search(r"(?i)antig[üu]edad|trienios?|cuatrienios?|quinquenios?|bienios?", query)
        )
        role_stems = self._build_role_stems(role_context)

        clean_q = self._clean_intent_query(
            topic_source_query or query,
            role_context=role_context,
        )
        agreement_subsector: Optional[str] = (
            self._extract_query_agreement_subsector(clean_q, role_context=role_context)
            if norm_p in self.get_split_subsector_territories()
            else None
        )

        aspect_surface = " ".join(str(a or "") for a in (aspectos_a_resolver or []))
        boost_surface = f"{query} {aspect_surface}".strip()
        topic_boosts: list[str] = []
        if re.search(r"(?i)pagas?\s+extra|gratificaci[óo][ns]", boost_surface):
            topic_boosts.append("gratificaciones extraordinarias gratificacións extraordinarias pagas extraordinarias pagas extras")
        if re.search(r"(?i)horas?\s+extra|divisor\s+anual", boost_surface):
            topic_boosts.append("horas extraordinarias horas extras valor hora normal divisor anual")
        if re.search(r"(?i)nocturn", boost_surface):
            topic_boosts.append("jornada nocturna xornada nocturna horas nocturnas trabajo nocturno traballo nocturno complemento nocturno nocturnidad nocturnidade")
        if re.search(r"(?i)\bipc\b|revisi[óo]n\s+salarial|paritaria|paga\s+[úu]nica|plus\s+(?:de\s+)?transporte", boost_surface):
            topic_boosts.append("revisión salarial ipc comisión paritaria cláusula garantía paga única plus transporte")
        if re.search(r"(?i)jornada|xornada|vacaci[óo]n|descanso", boost_surface):
            topic_boosts.append("jornada anual xornada laboral vacaciones vacacións descanso semanal")
        if re.search(r"(?i)antig[üu]edad|trienios?|cuatrienios?|quinquenios?|bienios?", boost_surface):
            topic_boosts.append("antigüedad trienio cuatrienio quinquenio bienio años de servicio")
        if re.search(r"(?i)economato", boost_surface):
            topic_boosts.append("cooperativas de consumo ayuda de economato extrasalarial")
        if re.search(r"(?i)\bmanutenci[óo]n\b", boost_surface):
            topic_boosts.append("complemento por manutención comidas cenas especie alojamiento")
        if re.search(r"(?i)(?:plus|complemento)(?:\s+\w+){0,2}\s+formaci[óo]n", boost_surface):
            topic_boosts.append("plus compensatorio de formación complemento por formación 14 pagas")
        if re.search(r"(?i)domingos?|festivos?|transporte|ropa", boost_surface):
            topic_boosts.append("plus de transporte mantenimiento de ropa plus salarial de domingos plus salarial de festivos")
        if is_remuneration_query and not topic_boosts:
            topic_boosts.append("gratificaciones extraordinarias gratificacións extraordinarias pagas extras salario base")

        pay_sparse_vec = (
            self._get_query_sparse_vec(f"{search_query} {' '.join(topic_boosts)}")
            if topic_boosts
            else None
        )

        query_specs: list[tuple[str, dict]] = [
            (
                "prov_art",
                {
                    "query": search_query,
                    "capa_normativa": "convenio_provincial",
                    "provincia": norm_p,
                    "tipo_contenido": "articulo",
                    "subsector": agreement_subsector,
                    "top_k": max(top_k_per_layer + 4, 10),
                    "dense_query_vec": d_vec,
                    "sparse_query_vec": s_vec,
                    "include_vectors": include_vectors,
                },
            ),
        ]
        if pay_sparse_vec is not None:
            query_specs.append(
                (
                    "prov_pay_art",
                    {
                        "query": search_query,
                        "capa_normativa": "convenio_provincial",
                        "provincia": norm_p,
                        "tipo_contenido": "articulo",
                        "subsector": agreement_subsector,
                        "top_k": 6,
                        "dense_query_vec": d_vec,
                        "sparse_query_vec": pay_sparse_vec,
                        "include_vectors": include_vectors,
                    },
                )
            )
        if fetch_tables:
            query_specs.append(
                (
                    "prov_tables",
                    {
                        "query": search_query,
                        "capa_normativa": "convenio_provincial",
                        "provincia": norm_p,
                        "tipo_contenido": "tabla_salarial",
                        "subsector": agreement_subsector,
                        "top_k": max(top_k_per_layer * 6, 36),
                        "dense_query_vec": d_vec,
                        "sparse_query_vec": s_vec,
                        "include_vectors": include_vectors,
                    },
                )
            )
            if is_remuneration_query:
                cls_sparse_vec = self._get_query_sparse_vec(
                    f"anexo clasificación empresas establecimientos grupos categorías niveles retributivos {query}"
                )
                query_specs.append(
                    (
                        "prov_cls_tables",
                        {
                            "query": search_query,
                            "capa_normativa": "convenio_provincial",
                            "provincia": norm_p,
                            "tipo_contenido": "tabla_salarial",
                            "subsector": agreement_subsector,
                            "top_k": 3,
                            "dense_query_vec": d_vec,
                            "sparse_query_vec": cls_sparse_vec,
                            "include_vectors": include_vectors,
                        },
                    )
                )
        query_specs.append(
            (
                "prov_anexo",
                {
                    "query": query,
                    "capa_normativa": "convenio_provincial",
                    "provincia": norm_p,
                    "tipo_contenido": "anexo_o_disposicion",
                    "subsector": agreement_subsector,
                    "top_k": 4 if is_remuneration_query else 2,
                    "dense_query_vec": d_vec,
                    "sparse_query_vec": s_vec,
                    "include_vectors": include_vectors,
                },
            )
        )

        layer_results = self._run_query_specs(query_specs)

        topic_surface = f"{query} {topic_source_query or ''} {aspect_surface}".strip()
        matched_bm25_topics = [
            bm25_terms
            for _, pat, bm25_terms in self._TOPIC_BM25_SPECS
            if re.search(pat, topic_surface)
        ]
        dynamic_aspect_queries = self._extract_dynamic_aspect_bm25_queries(
            aspectos_a_resolver,
            matched_bm25_topics,
        )
        matched_bm25_topics = (matched_bm25_topics + dynamic_aspect_queries)[:8]
        cls_bm25_terms = (
            "categorías clasificación establecimientos hoteles restaurantes estrellas tenedores"
            if (is_remuneration_query and fetch_tables)
            else None
        )
        topic_art_docs: list[RetrievedDocument] = []
        if (matched_bm25_topics or cls_bm25_terms) and getattr(self, "qdrant", None) is not None:
            raw_cls_docs: list[RetrievedDocument] = []
            worker_count = len(matched_bm25_topics) + (1 if cls_bm25_terms else 0)
            if self.is_cloud and worker_count > 1:
                with ThreadPoolExecutor(max_workers=worker_count) as pool:
                    topic_futures = [
                        pool.submit(
                            self.sparse_topic_search,
                            t_terms,
                            capa_normativa="convenio_provincial",
                            provincia=norm_p,
                            tipo_contenido=None,
                            subsector=agreement_subsector,
                            top_k=3,
                        )
                        for t_terms in matched_bm25_topics
                    ]
                    cls_fut = (
                        pool.submit(
                            self.sparse_topic_search,
                            cls_bm25_terms,
                            capa_normativa="convenio_provincial",
                            provincia=norm_p,
                            tipo_contenido="articulo",
                            subsector=agreement_subsector,
                            top_k=2,
                        )
                        if cls_bm25_terms
                        else None
                    )
                    for fut in topic_futures:
                        topic_art_docs.extend(
                            d
                            for d in fut.result()
                            if d.tipo_contenido in ("articulo", "anexo_o_disposicion")
                        )
                    if cls_fut is not None:
                        raw_cls_docs.extend(cls_fut.result())
            else:
                for t_terms in matched_bm25_topics:
                    topic_art_docs.extend(
                        d
                        for d in self.sparse_topic_search(
                            t_terms,
                            capa_normativa="convenio_provincial",
                            provincia=norm_p,
                            tipo_contenido=None,
                            subsector=agreement_subsector,
                            top_k=3,
                        )
                        if d.tipo_contenido in ("articulo", "anexo_o_disposicion")
                    )
                if cls_bm25_terms:
                    raw_cls_docs.extend(
                        self.sparse_topic_search(
                            cls_bm25_terms,
                            capa_normativa="convenio_provincial",
                            provincia=norm_p,
                            tipo_contenido="articulo",
                            subsector=agreement_subsector,
                            top_k=2,
                        )
                    )
            for cls_doc in raw_cls_docs:
                if self._is_classification_level_table(cls_doc, include_seniority_tables):
                    topic_art_docs.append(cls_doc)

        raw_tables = self._deduplicate_docs(
            layer_results.get("prov_tables", []) + layer_results.get("prov_cls_tables", [])
        )
        sibling_provs = CATALUNYA_SIBLING_PROVINCES
        other_siblings = sibling_provs - {norm_p} if norm_p in sibling_provs else set()
        filtered_tables = [
            t
            for t in raw_tables
            if not any(
                sib in f"{t.titulo_o_capitulo} {t.articulo}".lower()
                for sib in other_siblings
            )
            and (
                norm_p != "girona"
                or "a) barcelona" not in f"{t.titulo_o_capitulo} {t.articulo}".lower()
            )
        ]

        euro_tables = [t for t in filtered_tables if self._is_monetary_table(t)]
        level_tables = [t for t in filtered_tables if t not in euro_tables]
        role_stems = self._resolve_role_stems_for_docs(role_context, euro_tables + level_tables)
        preferred_euro_ids = self._select_preferred_monetary_tables(euro_tables, explicit_years)
        query_subsector = self._extract_query_establishment_subsector(clean_q)
        asks_hours_extra_q = bool(re.search(r"(?i)horas?\s+extra(?:ordinaria)?s?", clean_q))
        asks_aux_q = bool(
            re.search(
                r"(?i)\b(?:plus|nocturnidad|manutenci[óo]n|herramientas|[úu]tiles|ropa|vestuario|calzado|seguro|quebranto|alojamiento|residencia|vinculaci[óo]n|garantizado|garant[íi]a|smi|bolsa\s+de\s+vacaciones|servicios?\s+extras?)\b",
                clean_q,
            )
        )
        if euro_tables:
            euro_tables.sort(
                key=lambda t: (
                    bool(preferred_euro_ids) and t.chunk_id not in preferred_euro_ids,
                    bool(query_subsector) and not self._doc_matches_establishment_subsector(t, query_subsector),
                    self._is_auxiliary_concepts_table(t) and not (asks_hours_extra_q or asks_aux_q),
                    bool(role_stems) and not self._matches_primary_role_stem(t, role_stems),
                    bool(role_stems) and not self._matches_role_stem(t, role_stems),
                )
            )

        top_level_candidates: list[RetrievedDocument] = []
        seen_level_sections: set[tuple[str, str]] = set()
        classification_annexes = [
            a
            for a in layer_results["prov_anexo"]
            if self._is_classification_level_table(a, include_seniority_tables)
        ]
        cls_levels = sorted(
            [t for t in level_tables if self._is_classification_level_table(t, include_seniority_tables)]
            + classification_annexes,
            key=lambda t: (
                bool(query_subsector) and not self._doc_matches_establishment_subsector(t, query_subsector),
                not self._matches_primary_role_stem(t, role_stems),
                not self._matches_role_stem(t, role_stems),
            ),
        )
        for item in cls_levels:
            base_art = re.sub(r"\s*\(Parte\s+\d+/\d+\)$", "", item.articulo).strip()
            sec_key = (item.titulo_o_capitulo.strip(), base_art)
            if sec_key not in seen_level_sections:
                top_level_candidates.append(item)
                seen_level_sections.add(sec_key)
                if len(top_level_candidates) >= 4:
                    break
        for item in cls_levels + level_tables:
            if len(top_level_candidates) >= 4:
                break
            if item not in top_level_candidates:
                top_level_candidates.append(item)

        balanced_tables: list[RetrievedDocument] = []
        for seq in (euro_tables[:8], top_level_candidates, euro_tables[8:]):
            for item in seq:
                if item not in balanced_tables:
                    balanced_tables.append(item)

        combined: list[RetrievedDocument] = []
        combined.extend(layer_results["prov_art"])
        if "prov_pay_art" in layer_results:
            combined.extend(layer_results["prov_pay_art"])
        combined.extend(topic_art_docs)
        combined.extend((balanced_tables or raw_tables)[: max(top_k_per_layer + 6, 12)])
        combined.extend(layer_results["prov_anexo"])

        deduped = self._deduplicate_docs(combined)
        for doc in deduped:
            doc.matched_territorio = norm_p
        return deduped

    def rerank_and_select_by_territory(
        self,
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
        """Delega en `src.retrieval.reranker.rerank_and_select_by_territory` manteniendo hooks sobre `self`."""
        return _rerank_and_select_impl(
            store=self,
            candidates=candidates,
            query=query,
            territorios=territorios,
            final_top_k=final_top_k,
            use_cohere_rerank=use_cohere_rerank,
            rerank_query=rerank_query,
            role_context=role_context,
            usage_out=usage_out,
            aspectos_a_resolver=aspectos_a_resolver,
            requiere_tablas_salariales=requiere_tablas_salariales,
        )

    def parallel_hierarchical_retrieve(
        self,
        query: str,
        provincia: Optional[str] = None,
        top_k_per_layer: int = RETRIEVAL_TOP_K_PER_LAYER,
        final_top_k: int = RETRIEVAL_FINAL_TOP_K,
        use_cohere_rerank: bool = True,
        rerank_query: Optional[str] = None,
        role_context: Optional[str] = None,
        aspectos_a_resolver: Optional[list[str]] = None,
        requiere_tablas_salariales: Optional[bool] = None,
    ) -> list[RetrievedDocument]:
        """Recupera en paralelo de las 3 capas normativas (ET + ALEH + Convenios por territorio) y reordena con Cohere."""
        territorios = (
            [t.strip(" _").lower() for t in re.split(r"[,/|]|\s+y\s+", provincia) if t.strip(" _")]
            if provincia
            else []
        )
        candidates = self.retrieve_state_layer_candidates(
            query=query,
            top_k_per_layer=top_k_per_layer,
            use_cohere_rerank=use_cohere_rerank,
            role_context=role_context,
            aspectos_a_resolver=aspectos_a_resolver,
        )
        for terr in territorios:
            candidates.extend(
                self.retrieve_territory_candidates(
                    query=query,
                    provincia=terr,
                    top_k_per_layer=top_k_per_layer,
                    use_cohere_rerank=use_cohere_rerank,
                    role_context=role_context,
                    topic_source_query=rerank_query,
                    aspectos_a_resolver=aspectos_a_resolver,
                    requiere_tablas_salariales=requiere_tablas_salariales,
                )
            )
        return self.rerank_and_select_by_territory(
            candidates=candidates,
            query=query,
            territorios=territorios,
            final_top_k=final_top_k,
            use_cohere_rerank=use_cohere_rerank,
            rerank_query=rerank_query,
            role_context=role_context,
            aspectos_a_resolver=aspectos_a_resolver,
            requiere_tablas_salariales=requiere_tablas_salariales,
        )


def build_and_index_corpus(
    recreate: bool = False,
    source_files: Optional[list[str]] = None,
) -> tuple[AiHorecaVectorStore, list[LegalChunk]]:
    """Fragmenta los documentos procesados y los indexa (completa o incrementalmente) en Qdrant."""
    chunks = chunk_all_processed_documents()
    store = AiHorecaVectorStore()
    store.index_chunks(chunks, recreate=recreate, replace_source_files=source_files)
    return store, chunks


def migrate_local_to_cloud(
    local_dir: Path = QDRANT_STORAGE_DIR,
    batch_size: int = 64,
    recreate: bool = False,
) -> int:
    """Copia vectores y payloads pre-calculados de Qdrant local hacia Qdrant Cloud sin gastar tokens de embedding."""
    qdrant_url, _, _ = get_qdrant_config()
    if not qdrant_url:
        raise ValueError(
            "QDRANT_URL no está configurado en el entorno. Configura QDRANT_URL y QDRANT_API_KEY antes de migrar."
        )

    local_store = AiHorecaVectorStore(storage_dir=local_dir, force_local=True)
    cloud_store = AiHorecaVectorStore(force_local=False)
    try:
        cloud_store.ensure_collection(recreate=recreate)

        total_migrated = 0
        next_offset = None
        while True:
            points, next_offset = local_store.qdrant.scroll(
                collection_name=local_store.collection_name,
                limit=batch_size,
                offset=next_offset,
                with_payload=True,
                with_vectors=True,
            )
            if not points:
                break

            batch_structs = [
                models.PointStruct(
                    id=pt.id,
                    vector=pt.vector,
                    payload=pt.payload or {},
                )
                for pt in points
            ]
            cloud_store.qdrant.upsert(
                collection_name=cloud_store.collection_name,
                points=batch_structs,
            )
            total_migrated += len(batch_structs)
            logger.info("Migrados %d puntos a Qdrant Cloud...", total_migrated)
            if next_offset is None:
                break

        final_count = cloud_store.qdrant.count(collection_name=cloud_store.collection_name).count
        logger.info("Migración a Qdrant Cloud completada: %d puntos en '%s'.", final_count, cloud_store.collection_name)
        return final_count
    finally:
        local_store.close()
        cloud_store.close()


def _cli() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Gestor de indexación vectorial híbrida de AiHoreca (Local / Cloud).")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Elimina y recrea la colección completa desde cero.",
    )
    parser.add_argument(
        "--source-file",
        action="append",
        dest="source_files",
        help="Reindexa incrementalmente solo el/los archivo(s) Markdown indicado(s) (ej. --source-file convenio_baleares.md).",
    )
    parser.add_argument(
        "--sync-to-cloud",
        action="store_true",
        help="Migra los puntos ya calculados en local hacia Qdrant Cloud sin llamadas a Gemini Embeddings.",
    )
    args = parser.parse_args()

    if args.sync_to_cloud:
        count = migrate_local_to_cloud(recreate=args.recreate)
        print(f"Qdrant Cloud sincronizado: {count} puntos disponibles.")
    else:
        store, _chunks = build_and_index_corpus(recreate=args.recreate, source_files=args.source_files)
        try:
            total = store.qdrant.count(collection_name=store.collection_name).count
            target_label = "Qdrant Cloud" if store.is_cloud else "Qdrant Local"
            print(f"{target_label} actualizado ({store.collection_name}): {total} puntos totales.")
        finally:
            store.close()


if __name__ == "__main__":
    _cli()
