# Databricks Lakebase Weather RAG

A weather-only Databricks App and batch pipeline using the National Weather Service (NWS) API, Lakebase Postgres, `pgvector`, and `sentence-transformers`.

## Architecture

```text
NWS API
  ├── /points/{lat},{lon}
  ├── /alerts/active?point=...
  └── /products/types/AFD/locations/{office}
          │
          ▼
   weather_documents
          │
          ▼
 sentence-transformers/all-MiniLM-L6-v2
          │
          ▼
   weather_embeddings (vector(384))
          │
          ▼
 POST /weather/search
          │
          ▼
 pgvector cosine similarity (<=>)
```

The NWS API is the weather source because it is official U.S. National Weather Service open data, exposes point-to-grid forecast discovery, active point alerts, and narrative forecast products. The API documentation describes `/points/{lat},{lon}` for grid discovery and `/alerts/active` for current alerts. citeturn0search0turn0search1

City/state input is resolved to coordinates with Nominatim only as a geocoding utility; all weather documents and weather narratives come from NWS.

## Schema

### `weather_documents`

- `id TEXT PRIMARY KEY`: stable alert/product identifier hashed when needed.
- `location TEXT`: requested city/state or coordinate label.
- `source_type TEXT`: `alert` or `forecast`.
- `headline TEXT`: NWS alert headline or forecast product name.
- `narrative_text TEXT`: free text used for embedding.
- `issued_at TIMESTAMPTZ`
- `effective_at TIMESTAMPTZ`
- `payload JSONB`: complete upstream NWS payload for provenance.
- `synced_at TIMESTAMPTZ`

### `weather_embeddings`

- `id TEXT PRIMARY KEY`
- `document_id TEXT REFERENCES weather_documents(id) ON DELETE CASCADE`
- `chunk_index INTEGER`
- `chunk_text TEXT`
- `embedding VECTOR(384)`
- `model_name TEXT`
- `created_at TIMESTAMPTZ`

The embedding model is `sentence-transformers/all-MiniLM-L6-v2`, producing 384-dimensional vectors. Chunks use a 800-character window with 100-character overlap. An HNSW index uses `vector_cosine_ops` for retrieval.

## Run the pipeline

### 1. Configure Lakebase

Create the `database/lakebase-url` secret used by `lakebase.py`, or configure the equivalent environment for local development.

```bash
python setup_secrets.py
```

### 2. Start the app

```bash
pip install -r requirements.txt
python app.py
```

The app initializes the two weather tables idempotently. The SQL equivalents are in `sql/`.

### 3. Sync weather documents

```bash
curl -X POST http://localhost:8000/weather/sync \
  -H 'Content-Type: application/json' \
  -d '{"locations":["Chicago, IL","Austin, TX"],"limit":50}'
```

Coordinates can also be supplied:

```json
{"locations":["41.8781,-87.6298"],"limit":50}
```

The NWS API uses `/points/{lat},{lon}` to map a coordinate to the applicable forecast office/grid, then exposes forecast resources for that grid. citeturn0search0

### 4. Generate embeddings

`notebooks/ingest_weather_embeddings.py` is a Databricks notebook (it uses `%pip`,
`dbutils.widgets`, and `dbutils.library.restartPython()`), so it's run inside
Databricks rather than as a local CLI script:

- **Interactively:** open the file in the Databricks workspace (import it as a
  notebook, or open it directly if the repo is checked out as a Databricks Repo)
  and click "Run all". The widgets at the top (`document_limit`, `chunk_size`,
  `chunk_overlap`, etc.) are pre-filled with sensible defaults and can be edited
  before running.
- **As a job:** `databricks bundle run ingest_weather_embeddings_job -t dev`
  runs it via the `notebook_task` defined in
  `resources/ingest_weather_embeddings_job.yml`, which passes `document_limit`,
  `chunk_size`, and `chunk_overlap` as `base_parameters` (these map onto the
  notebook's `dbutils.widgets`).

The notebook reads unembedded `weather_documents` rows with `psycopg2`, embeds chunks in batches, and writes vectors using `psycopg2.extras.execute_values`. It does not use Spark JDBC for Lakebase writes.

### 5. Search

```bash
curl -X POST http://localhost:8000/weather/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"flash flood risk this weekend","top_k":5}'
```

The query is embedded with the same model and ranked with pgvector's cosine-distance operator:

```sql
ORDER BY e.embedding <=> %s::vector
```

The API returns `location`, `headline`, `source_type`, `chunk_text`, and `similarity`.

## Databricks deployment

```bash
databricks bundle deploy -t dev
databricks bundle run ingest_weather_embeddings_job -t dev
```

The workflow is intentionally paused by default. Enable it after validating the first manual run.

## Limitations

- Nominatim is used for city/state geocoding and should be treated as a low-rate geocoding dependency; coordinate inputs avoid that dependency.
- NWS API availability and upstream product freshness determine sync results. NWS recommends not requesting its alert service more often than every 30 seconds. citeturn0search1
- The AFD product is a single latest forecast-office discussion per sync. A production system could persist product revisions/history explicitly.
- The embedding model is CPU-friendly but still adds cold-start latency in the Flask process; production deployments should account for model memory and startup time.
- Retrieval is chunk-level, so multiple chunks from one document can occupy the top-k results.
