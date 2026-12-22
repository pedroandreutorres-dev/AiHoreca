# AiHoreca

Asistente jurídico-laboral para el sector de hostelería y turismo en España (**demo pública orientativa**). Responde consultas sobre salarios, tablas retributivas, clasificación profesional, jornada, festivos, nocturnidad, permisos, fijos discontinuos y régimen disciplinario cruzando tres niveles normativos:

1. **Estatuto de los Trabajadores** (mínimo legal estatal).
2. **VI Acuerdo Laboral Estatal de Hostelería (VI ALEH)** (áreas funcionales 1.ª–6.ª, grupos profesionales y régimen disciplinario estatal).
3. **Convenios colectivos provinciales y autonómicos** (tablas vigentes, complementos y particularidades locales).

> **Cobertura:** **100 % de España** (`50` provincias + `Ceuta` y `Melilla`, con `Cataluña` interprovincial agrupando Barcelona, Girona y Tarragona) — **`82` archivos Markdown** y **`5.165` fragmentos sincronizados en Qdrant Cloud**.
>
> **Aviso:** herramienta demostrativa de carácter orientativo; puede contener errores y no sustituye el asesoramiento de un profesional ni la consulta del boletín oficial vigente (BOE/BOP). Contacto: [`pedroandreutorres@gmail.com`](mailto:pedroandreutorres@gmail.com).

---

## Arquitectura (LangGraph · 5 nodos)

El estado raíz (`LegalGraphState`) mantiene **`8` claves** y enruta cada turno por **5 nodos**:

```text
Consulta
   │
   ▼
1. route_turn (Gemini estructurado + atajos CPU ES/CA/GL/EU)
   ├─ Fuera de ámbito / provincia no soportada / saludo / falta dato ──► respond_direct (0 llamadas BBDD)
   └─ Consulta normativa (1 o N territorios)
          │
          ▼
2. retrieve_context (paralelo multi-territorio + 2.º salto condicional)
   • Qdrant Cloud híbrido (gemini-embedding-001 con caché + BM25)
   • Cohere Rerank (rerank-multilingual-v3.0) + cuotas ET / VI ALEH / Convenio
   • Selección de tablas vigentes y cruce clasificación ↔ matriz salarial
   • Resolución de remisiones internas (máx. 1 salto)
          │
          ▼
3. synthesize_response (Gemini estructurado · Map-Reduce si > 6 territorios)
   • Citas obligatorias, base homogénea en comparativas, totales garantizados
   • Prorrateo explícito sin repetir importes entre columnas distintas
          │
          ▼
4. audit_output (guardrail determinista en CPU · máx. 1 reintento)
   • Verifica importes, porcentajes, plazos (cifra/letra), AST de fórmulas,
     columnas comparativas colapsadas y atribución de citas
```

---

## Piezas clave

- **Ingesta offline (`src/ingestion/`):** ETL desacoplado del runtime (`PyMuPDF` / `pymupdf4llm` + gate `validator.py`) para convertir boletines oficiales (BOE, BOP, diarios autonómicos) a Markdown estructurado con control de erratas y tablas.
- **Recuperación híbrida (`src/retrieval/`):** Fragmentación por artículo/anexo/tabla, búsqueda densa + BM25 en Qdrant Cloud, reranking multilingüe con Cohere y filtro de vigencia temporal de tablas salariales.
- **Orquestación y verificación (`src/graph/`):** Grafo de 5 nodos en LangGraph, memoria multi-turno en SQLite WAL (purga automática a los `90` días, art. 5.1.e RGPD), Map-Reduce sin tope para comparativas interprovinciales y auditor determinista en CPU.
- **Interfaz y observabilidad (`src/app/`):** Demo web en Streamlit con diseño editorial, streaming nodo a nodo, aislamiento por visitante, límites suaves por sesión, valoración (*Útil / Reportar error*), modo *Auditoría técnica* (panel de rutas, evidencias, guardrail y tokens), sincronización opcional con Hugging Face Datasets e informe diario de auditoría (`audit_runner.py`).
- **Cliente LLM (`src/llm/`):** Failover multi-modelo con cooldowns por cuota/saturación (`429`/`503`/`504`/`404`) y contabilidad real de tokens (`usage_metadata`).

---

## Estructura del repositorio

```text
AiHoreca/
├── data/
│   ├── raw/                  # PDFs de boletines oficiales (no versionados)
│   ├── processed/            # 82 convenios en Markdown, caché y Golden Set (103 casos)
│   ├── sessions/             # SQLite de sesiones (no versionado)
│   └── logs/                 # Telemetría, CSVs e informes de auditoría (no versionados)
├── src/
│   ├── config.py             # Modelos, cuotas, entorno (.env / st.secrets) y contacto
│   ├── domain/               # Territorios, fechas multilingües y limpieza de texto
│   ├── llm/                  # Cliente Google GenAI con failover y uso real de tokens
│   ├── ingestion/            # ETL offline PDF → Markdown y validador estricto
│   ├── retrieval/            # Chunker, clasificador de tablas, Qdrant y Cohere Rerank
│   ├── graph/                # LangGraph (5 nodos), prompts, auditor CPU y Map-Reduce
│   ├── evaluation/           # Golden Set (103 casos), evaluador RAGAS y regresión
│   └── app/                  # UI Streamlit, servicio singleton, CLI y auditor diario
├── tests/
│   ├── unit/                 # 92 tests unitarios en CPU
│   └── corpus/               # 65 tests canario sobre el corpus Markdown
├── .env.example
├── requirements.txt
└── README.md
```

---

## Instalación y configuración

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Variables de entorno en `.env` o `st.secrets` (plantilla en [`.env.example`](.env.example)):

| Variable | Uso |
| :--- | :--- |
| `GOOGLE_API_KEY` | Obligatoria. API de Google AI Studio (embeddings y síntesis). |
| `COHERE_API_KEY` | Obligatoria. Reranking multilingüe (`rerank-multilingual-v3.0`). |
| `QDRANT_URL` / `QDRANT_API_KEY` | Recomendada. Clúster Qdrant Cloud (sin ellas usa `data/qdrant_storage/` local). |
| `CONTACT_EMAIL` | Opcional. Correo mostrado en la barra lateral y aviso legal (por defecto `pedroandreutorres@gmail.com`). |
| `HF_LOG_TOKEN` / `HF_LOG_DATASET_REPO` | Opcional. Respaldo remoto de telemetría en Hugging Face Dataset. |
| `GEMINI_LITE_MODEL` / `GEMINI_REASONING_MODEL` / `GEMINI_AUDIT_RETRY_MODEL` / `GEMINI_FALLBACK_MODELS` | Opcional. Selección y cadena de failover de modelos Gemini. |

---

## Uso rápido

```powershell
# Arrancar la demo web en Streamlit
streamlit run src/app/ui.py

# Consulta puntual por CLI
python -m src.app.cli --session demo --query "Soy cocinero en Valencia, ¿cuál es mi salario base?"

# Auditoría diaria de telemetría y retención RGPD
python -m src.app.audit_runner
```

### Añadir o actualizar un convenio

```powershell
python -m src.ingestion.pdf_ingestor --only convenio_sevilla.pdf --validate
python -m src.ingestion.validator --file convenio_sevilla.md --strict
python -m src.retrieval.vector_store --source-file convenio_sevilla.md
```

---

## Calidad y pruebas

- **Tests en CPU (sin coste de API):** `92` unitarios (`tests/unit`) + `65` de corpus (`tests/corpus`) = **`157` tests**.
- **Validador de corpus:** `82` documentos, `5.165` fragmentos, `0` errores estructurales.
- **Golden Set:** **`103` casos** en [`data/processed/golden_set_produccion.jsonl`](data/processed/golden_set_produccion.jsonl) (hasta `GD_115`), verificando enrutamiento, cobertura de capas, citas, cifras exactas y ausencia de alucinaciones. Línea base RAGAS en [`data/processed/evaluation_baseline.json`](data/processed/evaluation_baseline.json) (`faithfulness=0.979`, `answer_relevancy=0.997` sobre los 24 casos base; `faithfulness=1.0` y `zero_numerical_hallucination=1.0` en `GD_104`–`GD_115`).

```powershell
# Validador del corpus + suite completa en CPU
python -m src.ingestion.validator
python -m unittest discover -s tests -v

# Regresión determinista rápida (~5s) / evaluación completa con juez RAGAS
python -m src.evaluation.regression --quick
python -m src.evaluation.regression --force
```

---

## Cobertura territorial (`52/52`)

`A Coruña` · `Álava` · `Albacete` · `Alicante` · `Almería` · `Asturias` · `Ávila` · `Badajoz` · `Burgos` · `Cáceres` · `Cádiz` · `Cantabria` · `Castellón` · `Cataluña (Barcelona, Girona, Tarragona)` · `Ceuta` · `Ciudad Real` · `Comunidad de Madrid` · `Córdoba` · `Cuenca` · `Granada` · `Guadalajara` · `Guipúzcoa` · `Huelva` · `Huesca` · `Islas Baleares` · `Jaén` · `La Rioja` · `Las Palmas` · `León` · `Lleida` · `Lugo` · `Málaga` · `Melilla` · `Murcia` · `Navarra` · `Ourense` · `Palencia` · `Pontevedra` · `Salamanca` · `Santa Cruz de Tenerife` · `Segovia` · `Sevilla` · `Soria` · `Teruel` · `Toledo` · `Valencia` · `Valladolid` · `Vizcaya` · `Zamora` · `Zaragoza`

El detalle documental por provincia está en [`docs/inventario_convenios_provincias.md`](docs/inventario_convenios_provincias.md).
