# AiHoreca

Asistente de consultas laborales para el sector de hostelería y turismo en España. Responde dudas sobre salarios, tablas retributivas, clasificación profesional, jornada, permisos, fijos discontinuos y régimen disciplinario cruzando tres niveles normativos:

1. **Estatuto de los Trabajadores** (mínimo legal estatal).
2. **VI Acuerdo Laboral Estatal de Hostelería — ALEH VI** (áreas funcionales 1ª a 6ª, grupos profesionales y faltas/sanciones).
3. **Convenios colectivos provinciales y autonómicos** (tablas salariales y condiciones específicas de cada territorio).

**Territorios indexados actualmente (5.165 fragmentos en Qdrant Cloud — 82 archivos, 52/52 territorios de España, 100 % cobertura):**
- **Comunidad de Madrid**
- **Cataluña** (*Barcelona, Girona y Tarragona*)
- **Lleida** *(convenio provincial propio)*
- **Islas Baleares** (*Mallorca, Menorca, Ibiza y Formentera*)
- **León**
- **Málaga**
- **Sevilla**
- **Alicante**
- **Las Palmas** (*Gran Canaria, Lanzarote y Fuerteventura*)
- **Santa Cruz de Tenerife** (*Tenerife, La Palma, La Gomera y El Hierro*)
- **Cádiz**
- **Granada**
- **Guipúzcoa** *(Gipuzkoa — convenios separados de Alojamientos y Empresas de Restauración)*
- **Álava** *(Araba)*
- **A Coruña**
- **Pontevedra**
- **Asturias** *(Principado de Asturias)*
- **Cantabria**
- **Zaragoza**
- **Navarra** *(Comunidad Foral de Navarra / Nafarroa)*
- **Córdoba**
- **Almería**
- **Jaén**
- **Huelva**
- **Castellón**
- **Lugo**
- **Ourense**
- **Huesca**
- **Teruel**
- **Valladolid**
- **Salamanca**
- **Burgos**
- **Segovia**
- **Ávila**
- **Zamora**
- **Palencia**
- **Soria**
- **Toledo**
- **Ciudad Real**
- **Albacete**
- **Cuenca**
- **Guadalajara**
- **Badajoz**
- **Cáceres**
- **La Rioja** *(convenios separados de Alojamientos y Restauración)*
- **Ceuta** *(Ciudad Autónoma de Ceuta)*
- **Melilla** *(Ciudad Autónoma de Melilla)*
- **Valencia**
- **Vizcaya** *(Bizkaia)*
- **Murcia** *(Región de Murcia)*

---

## Cómo funciona

```text
Consulta ──► 1. Análisis y validación (LangGraph + Gemini)
                ├─ Fuera del sector o provincia no soportada           ──► Aviso determinista de alcance (0 llamadas BBDD)
                ├─ Sin pregunta normativa o falta provincia/puesto     ──► Bienvenida o solicitud de datos (0 llamadas BBDD)
                └─ Consulta normativa completa (1 o N territorios)
                        │
                        ▼ (fan-out paralelo con Send)
             2. Búsqueda híbrida paralela (Qdrant Cloud + Cohere Rerank)
                • Ramas independientes por territorio + capa estatal (ET y VI ALEH)
                • Vectores densos (gemini-embedding-001, caché single-flight) + BM25 en CPU + top_k/cuotas adaptativos
                        │
                        ▼
             3. Verificación y ampliación condicional (CPU, máx. 1 salto)
                • Comprueba cobertura y remisiones entre artículos/anexos; recupera el fragmento ausente si hace falta
                        │
                        ▼
             4. Síntesis y guardrail numérico (máx. 1 reintento)
                • Resuelve cálculos monetarios/proporcionales en un turno citando artículo y valida cada cifra en CPU
```

- **Ingesta y fragmentación (`src/ingestion/`, `src/retrieval/chunker.py`):** Recorta boletines oficiales (BOE, BOCM, DOGC, BOIB, BOP), aplica correcciones de erratas, extrae texto y tablas con rejilla en CPU (`PyMuPDF`/`pymupdf4llm`) —reservando Gemini Multimodal (`temperature=0.0`) para tablas sin bordes— y trocea por artículo, disposición o tabla conservando su cabecera jerárquica.
- **Recuperación multi-tabla adaptativa (`src/retrieval/vector_store.py`):** Soporta convenios con tabla salarial única o separados en varios anexos (importes, niveles y categorías); ajusta `top_k` según la intención limpia del turno y evita inyectar tablas salariales en consultas no retributivas.
- **Streaming, memoria y RGPD (`src/app/ui.py`, `src/graph/memory.py`, `src/app/telemetry_sync.py`):** Muestra progreso nodo a nodo en Streamlit (`graph.stream`), persiste sesiones en SQLite WAL en $O(1)$ desacoplando en segundo plano la exportación de logs planos y el respaldo opcional en Hugging Face, y purga sesiones inactivas a los 90 días (art. 5.1.e RGPD).
- **Telemetría de tokens y auditoría (`src/app/audit_runner.py`, `src/app/ui.py`):** Registra por paso los tokens reales reportados por la API (`usage_metadata`), failovers, aciertos de caché de embeddings y `search_units` de Cohere; los expone en vivo en el panel *Rayos-X* y los consolida por consulta, modelo y etapa en el informe diario, transcripciones e `historico_metricas.csv`.

---

## Estructura del repositorio

```text
AiHoreca/
├── data/
│   ├── raw/                  # PDFs originales de boletines oficiales (no versionados)
│   ├── processed/            # Convenios en Markdown (.md), caché de páginas y golden set
│   ├── sessions/             # Base de datos SQLite de sesiones (no versionada)
│   └── logs/                 # Telemetría e informes de auditoría (no versionados)
├── notebooks/
│   └── 01_evaluacion_ragas_y_auditoria.ipynb
├── src/
│   ├── config.py             # Modelos, cuotas de búsqueda y conexión a Qdrant
│   ├── ingestion/            # Extracción PDF a Markdown y aplicación de erratas
│   ├── retrieval/            # Chunker e indexación/búsqueda híbrida en Qdrant
│   ├── graph/                # Flujo en LangGraph, esquemas Pydantic y verificador numérico
│   ├── evaluation/           # Evaluador RAGAS y tests de regresión (103 casos JSONL hasta GD_115)
│   └── app/                  # Streamlit (streaming y Rayos-X), servicio, CLI y auditor diario
├── requirements.txt
└── README.md
```

---

## Instalación y uso

### 1. Entorno
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Variables necesarias en `.env` (ver [`.env.example`](.env.example)):
- `GOOGLE_API_KEY`: clave de Google AI Studio.
- `COHERE_API_KEY`: clave de Cohere.
- `QDRANT_URL` y `QDRANT_API_KEY`: conexión al clúster de Qdrant Cloud (si no se definen, usa almacenamiento local en `data/qdrant_storage/`).
- `HF_LOG_TOKEN` y `HF_LOG_DATASET_REPO`: *(opcional)* respaldo remoto de telemetría en Hugging Face Dataset para despliegues efímeros.

### 2. Añadir o actualizar convenios
```powershell
# 1. Convertir a Markdown un PDF nuevo o todo data/raw/ con Gate de Calidad en CPU
python -m src.ingestion.pdf_ingestor --only convenio_sevilla.pdf --validate
python -m src.ingestion.validator --file convenio_sevilla.md --strict

# 2. Subir o actualizar un convenio concreto en Qdrant Cloud sin reindexar los demás
python -m src.retrieval.vector_store --source-file convenio_sevilla.md

# (Opcional) Migrar colección local a Qdrant Cloud sin recalcular embeddings
python -m src.retrieval.vector_store --sync-to-cloud
```

### 3. Ejecución y tests de regresión
El proyecto cuenta con una suite unitaria/canario en CPU (**189 tests** `OK` en `tests/`) y **103 casos en el Golden Set de producción** (`data/processed/golden_set_produccion.jsonl`, hasta `GD_115`) con soporte de reanudación incremental (`--resume`). La regresión completa `--quick --force` alcanzó el `100%` (`32/32`) hasta Las Palmas; los casos de Santa Cruz de Tenerife (`GD_33`–`GD_34`), Cádiz (`GD_35`–`GD_36`), Granada (`GD_37`–`GD_38`), Guipúzcoa (`GD_39`–`GD_40`), Álava (`GD_41`–`GD_42`), A Coruña (`GD_43`–`GD_44`), Pontevedra (`GD_45`–`GD_46`), Asturias (`GD_47`–`GD_48`), Cantabria (`GD_49`–`GD_50`), Zaragoza (`GD_51`–`GD_52`), Navarra (`GD_53`–`GD_54`), Córdoba (`GD_55`–`GD_56`), Almería (`GD_57`–`GD_58`), Jaén (`GD_59`–`GD_60`), Huelva (`GD_61`–`GD_62`), Castellón (`GD_63`–`GD_64`), Lugo (`GD_65`–`GD_66`), Ourense (`GD_67`–`GD_68`), Huesca (`GD_69`–`GD_70`), Teruel (`GD_71`–`GD_72`), Valladolid (`GD_73`–`GD_74`), Salamanca (`GD_75`–`GD_76`), Burgos (`GD_77`–`GD_78`), Segovia (`GD_79`–`GD_80`), Ávila (`GD_81`–`GD_82`), Zamora (`GD_83`–`GD_84`), Palencia (`GD_85`–`GD_86`), Soria (`GD_87`–`GD_88`), Toledo (`GD_89`–`GD_90`), Ciudad Real (`GD_91`–`GD_92`), Albacete (`GD_93`–`GD_94`), comparativa global sin puesto (`GD_95`), Cuenca (`GD_96`–`GD_97`), Guadalajara (`GD_98`–`GD_99`), Badajoz (`GD_100`–`GD_101`), Cáceres (`GD_102`–`GD_103`), La Rioja (`GD_104`–`GD_105`), Ceuta (`GD_106`–`GD_107`), Melilla (`GD_108`–`GD_109`), Valencia (`GD_110`–`GD_111`), Vizcaya (`GD_112`–`GD_113`) y Murcia (`GD_114`–`GD_115`) quedaron verificados *end-to-end* verbatim en vivo (`0` alucinaciones numéricas; sobre los `12` casos finales `GD_104`–`GD_115`: `intent_match=1.0`, `route_match=1.0`, `territorio_match=1.0`, `layer_coverage_score=1.0`, `ground_truth_number_hit=1.0`, `zero_numerical_hallucination=1.0`, `answer_relevancy=1.0`, `hierarchy_application_score=1.0`, `faithfulness=1.0`, `citation_recall_at_k=0.9861`, `context_recall_semantic=0.9833`). La línea base semántica RAGAS está fijada en [`data/processed/evaluation_baseline.json`](data/processed/evaluation_baseline.json) sobre los 24 casos previos (`0.979` en *faithfulness* y `0.997` en *answer relevancy*):

```powershell
# Gate de Calidad del corpus Markdown Silver + suite de ingesta en CPU (0 tokens API)
python -m src.ingestion.validator
python -m unittest discover -s tests -v

# Comprobación rápida determinista RAG en CPU (~5s, sin coste de juez LLM)
python -m src.evaluation.regression --quick

# Evaluación completa con juez semántico RAGAS
python -m src.evaluation.regression --force

# Interfaz web (Streamlit), consulta CLI o auditoría diaria (usa --force-audit-all para regenerar el informe del día)
streamlit run src/app/ui.py
python -m src.app.cli --session demo --query "Soy cocinero en un hotel de 4 estrellas en Palma de Mallorca, ¿cuál es mi salario base?"
python -m src.app.audit_runner
```
