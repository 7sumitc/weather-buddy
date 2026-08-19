# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # Ingest Weather Documents -> Vector Embeddings (Lakebase)
# MAGIC
# MAGIC This notebook is the weather-only vector ingestion pipeline.
# MAGIC
# MAGIC It:
# MAGIC 1. Reads unembedded weather documents from `weather_documents` in Lakebase.
# MAGIC 2. Chunks `narrative_text` with an overlapping sliding window.
# MAGIC 3. Computes `sentence-transformers/all-MiniLM-L6-v2` embeddings (384 dimensions).
# MAGIC 4. Upserts the vectors into `weather_embeddings` using `psycopg2` and `pgvector`.
# MAGIC 5. Creates an HNSW cosine-similarity index for retrieval by the Flask `/weather/search` endpoint.
# MAGIC
# MAGIC The Lakebase connection uses the same `database/lakebase-url` secret as the weather app.
# MAGIC Lakebase writes intentionally use `psycopg2`; Spark JDBC is not used.

# COMMAND ----------

# DBTITLE 1,Install required packages
# Use system psycopg2 - don't reinstall to avoid kernel crashes
%pip install -q 'databricks-sdk>=0.118.0' sentence-transformers

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Config
# MAGIC
# MAGIC Widgets make the ingestion settings overridable when the notebook is run interactively or as a Databricks Job.

# COMMAND ----------

# DBTITLE 1,Notebook parameters
dbutils.widgets.text("documents_table_name", "weather_documents", "Source table (weather documents)")
dbutils.widgets.text("embeddings_table_name", "weather_embeddings", "Destination table (vectors)")
dbutils.widgets.text("embedding_model", "sentence-transformers/all-MiniLM-L6-v2", "Embedding model")
dbutils.widgets.text("document_limit", "500", "Max unembedded documents per run")
dbutils.widgets.text("chunk_size", "800", "Chunk size (characters)")
dbutils.widgets.text("chunk_overlap", "100", "Chunk overlap (characters)")
dbutils.widgets.text("embedding_batch_size", "32", "Embedding batch size")
dbutils.widgets.text("insert_page_size", "200", "Lakebase insert page size")

documents_table_name = dbutils.widgets.get("documents_table_name")
embeddings_table_name = dbutils.widgets.get("embeddings_table_name")
embedding_model_name = dbutils.widgets.get("embedding_model")
document_limit = int(dbutils.widgets.get("document_limit"))
chunk_size = int(dbutils.widgets.get("chunk_size"))
chunk_overlap = int(dbutils.widgets.get("chunk_overlap"))
embedding_batch_size = int(dbutils.widgets.get("embedding_batch_size"))
insert_page_size = int(dbutils.widgets.get("insert_page_size"))

if document_limit < 1:
    raise ValueError("document_limit must be >= 1")
if chunk_size < 1:
    raise ValueError("chunk_size must be >= 1")
if chunk_overlap < 0 or chunk_overlap >= chunk_size:
    raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

if embedding_model_name != "sentence-transformers/all-MiniLM-L6-v2":
    raise ValueError(
        "This notebook is configured for sentence-transformers/all-MiniLM-L6-v2 "
        "because the weather schema uses VECTOR(384). Update the schema and validation "
        "before selecting a different model."
    )

EMBEDDING_DIM = 384
print(f"Using model: {embedding_model_name} -> {EMBEDDING_DIM}-dim vectors")
print(f"Source: {documents_table_name}")
print(f"Destination: {embeddings_table_name}")
print(f"Chunking: size={chunk_size}, overlap={chunk_overlap}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Resolve the Lakebase connection
# MAGIC
# MAGIC The app stores a base64-encoded PostgreSQL URL in Databricks secret scope `database`, key `lakebase-url`.
# MAGIC This notebook decodes that URL and uses the resulting credentials with `psycopg2`.

# COMMAND ----------

# DBTITLE 1,Parse Lakebase connection info
import base64
from urllib.parse import urlparse
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()


def get_lakebase_url() -> str:
    secret = w.secrets.get_secret(scope="database", key="lakebase-url")
    return base64.b64decode(secret.value).decode("utf-8")


lakebase_url = get_lakebase_url()
parsed = urlparse(lakebase_url)

db_host = parsed.hostname
db_port = parsed.port or 5432
db_name = parsed.path.lstrip("/")
db_user = parsed.username
db_password = parsed.password

print(f"Lakebase host: {db_host}:{db_port}")
print(f"Database: {db_name}")
print(f"User: {db_user}")

# COMMAND ----------

# DBTITLE 1,Connection helpers
import psycopg2

print(f"Testing connection to {db_host}:{db_port}/{db_name}")
print(f"User: {db_user}\n")

# Test psycopg2 connection
try:
    conn = psycopg2.connect(
        host=db_host,
        port=db_port,
        dbname=db_name,
        user=db_user,
        password=db_password,
        sslmode='require',
        connect_timeout=10
    )
    cursor = conn.cursor()
    cursor.execute(f"SELECT COUNT(*) FROM {documents_table_name}")
    count = cursor.fetchone()[0]
    print(f"✅ Connection successful! Found {count} rows in {documents_table_name}")

    cursor.execute(f"SELECT * FROM {documents_table_name} LIMIT 3")
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    print(f"\nColumns: {colnames}")
    for row in rows[:3]:
        print(f"  Document ID: {row[0]}, Has text: {len(str(row[2])) if len(row) > 2 else 0} chars")

    cursor.close()
    conn.close()
    print("\n✅ psycopg2 connection working correctly!")
except Exception as e:
    import traceback
    print(f"❌ Connection failed: {e}")
    print(f"\nFull traceback:")
    traceback.print_exc()


# COMMAND ----------

# MAGIC %md
# MAGIC ## Test Lakebase connectivity

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ensure the pgvector destination exists
# MAGIC
# MAGIC The destination uses `VECTOR(384)` and an HNSW index with `vector_cosine_ops`, matching the cosine retrieval operator used by `/weather/search`.

# COMMAND ----------

# DBTITLE 1,Create extension, table, and HNSW index
import psycopg2

conn = psycopg2.connect(
    host=db_host,
    port=db_port,
    dbname=db_name,
    user=db_user,
    password=db_password,
    sslmode='require',
    connect_timeout=10
)
cursor = conn.cursor()

# Create vector extension
cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")

# Create embeddings table
cursor.execute(
    f"""
    CREATE TABLE IF NOT EXISTS {embeddings_table_name} (
        id TEXT PRIMARY KEY,
        document_id TEXT NOT NULL REFERENCES {documents_table_name}(id) ON DELETE CASCADE,
        chunk_index INTEGER NOT NULL,
        chunk_text TEXT NOT NULL,
        embedding VECTOR({EMBEDDING_DIM}) NOT NULL,
        model_name TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (document_id, chunk_index, model_name)
    )
    """
)

# Create HNSW index
cursor.execute(
    f"""
    CREATE INDEX IF NOT EXISTS idx_{embeddings_table_name}_embedding
    ON {embeddings_table_name} USING hnsw (embedding vector_cosine_ops)
    """
)

conn.commit()
cursor.close()
conn.close()

print(f"Ready: {embeddings_table_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load unembedded weather documents
# MAGIC
# MAGIC A document is considered embedded for this model when at least one matching embedding row exists. This makes reruns idempotent and avoids recomputing already-ingested documents.

# COMMAND ----------

# DBTITLE 1,Create weather_documents table
import psycopg2

conn = psycopg2.connect(
    host=db_host,
    port=db_port,
    dbname=db_name,
    user=db_user,
    password=db_password,
    sslmode='require',
    connect_timeout=10
)
cursor = conn.cursor()

# Create weather_documents table if it doesn't exist
cursor.execute(
    f"""
    CREATE TABLE IF NOT EXISTS {documents_table_name} (
        id TEXT PRIMARY KEY,
        location TEXT NOT NULL DEFAULT '',
        source_type TEXT NOT NULL DEFAULT 'forecast',
        headline TEXT,
        narrative_text TEXT NOT NULL,
        issued_at TIMESTAMPTZ,
        effective_at TIMESTAMPTZ,
        payload JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """
)

conn.commit()
cursor.close()
conn.close()

print(f"Created table: {documents_table_name}")

# COMMAND ----------

# DBTITLE 1,Read unembedded documents
import psycopg2
from psycopg2.extras import RealDictCursor

source_query = f"""
    SELECT d.id, d.narrative_text
    FROM {documents_table_name} d
    WHERE COALESCE(TRIM(d.narrative_text), '') <> ''
      AND NOT EXISTS (
          SELECT 1
          FROM {embeddings_table_name} e
          WHERE e.document_id = d.id
            AND e.model_name = %s
      )
    ORDER BY d.synced_at ASC
    LIMIT %s
"""

conn = psycopg2.connect(
    host=db_host,
    port=db_port,
    dbname=db_name,
    user=db_user,
    password=db_password,
    sslmode='require',
    cursor_factory=RealDictCursor,
    connect_timeout=10
)
cursor = conn.cursor()
cursor.execute(source_query, (embedding_model_name, document_limit))
documents = cursor.fetchall()
cursor.close()
conn.close()

print(f"Loaded {len(documents)} unembedded weather documents.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Chunk weather narratives
# MAGIC
# MAGIC Weather alerts are usually short, but forecast discussions can be substantially longer. We use an 800-character sliding window with 100-character overlap so long narratives remain retrievable at passage level.

# COMMAND ----------

# DBTITLE 1,Chunk text
import re


def chunk_text(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text or "").strip()
    if not normalized:
        return []

    chunks = []
    start = 0
    step = chunk_size - chunk_overlap

    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(normalized):
            break
        start += step

    return chunks


chunk_counts = []
for document in documents:
    chunk_counts.append(len(chunk_text(document["narrative_text"])))

print(f"Documents: {len(documents)}")
print(f"Total chunks: {sum(chunk_counts)}")
if chunk_counts:
    print(f"Average chunks/document: {sum(chunk_counts) / len(chunk_counts):.2f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load the embedding model
# MAGIC
# MAGIC The model is loaded once per notebook run and reused for all batches. `normalize_embeddings=True` makes cosine similarity directly compatible with pgvector's `<=>` distance operator.

# COMMAND ----------

# DBTITLE 1,Load sentence-transformers model
import os
from sentence_transformers import SentenceTransformer

os.environ.setdefault("HF_HOME", "/tmp/.cache/huggingface")
os.environ.setdefault("HF_HUB_CACHE", "/tmp/.cache/huggingface")

print(f"Loading {embedding_model_name}...")
model = SentenceTransformer(embedding_model_name, cache_folder="/tmp/.cache/huggingface")
print("Embedding model loaded.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Compute embeddings and prepare Lakebase rows

# COMMAND ----------

# DBTITLE 1,Build vector rows
import hashlib

embedding_rows = []

for document in documents:
    chunks = chunk_text(document["narrative_text"])
    if not chunks:
        continue

    vectors = model.encode(
        chunks,
        normalize_embeddings=True,
        batch_size=embedding_batch_size,
        show_progress_bar=False,
    )

    for chunk_index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        row_id = hashlib.sha256(
            f"{document['id']}|{embedding_model_name}|{chunk_index}|{chunk}".encode("utf-8")
        ).hexdigest()
        vector_literal = "[" + ",".join(f"{float(value):.9g}" for value in vector) + "]"

        embedding_rows.append(
            (
                row_id,
                document["id"],
                chunk_index,
                chunk,
                vector_literal,
                embedding_model_name,
            )
        )

print(f"Prepared {len(embedding_rows)} embedding rows.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Upsert embeddings into Lakebase
# MAGIC
# MAGIC Embeddings are inserted with `psycopg2.extras.execute_values`. The vector is explicitly cast with `%s::vector`, avoiding Spark JDBC-specific type handling.

# COMMAND ----------

# DBTITLE 1,Write vectors to Lakebase
import psycopg2
from psycopg2.extras import execute_values

if embedding_rows:
    insert_sql = f"""
        INSERT INTO {embeddings_table_name}
            (id, document_id, chunk_index, chunk_text, embedding, model_name)
        VALUES %s
        ON CONFLICT (document_id, chunk_index, model_name) DO UPDATE SET
            chunk_text = EXCLUDED.chunk_text,
            embedding = EXCLUDED.embedding,
            created_at = now()
    """

    conn = psycopg2.connect(
        host=db_host,
        port=db_port,
        dbname=db_name,
        user=db_user,
        password=db_password,
        sslmode='require',
        connect_timeout=10
    )
    cursor = conn.cursor()
    execute_values(
        cursor,
        insert_sql,
        embedding_rows,
        template="(%s, %s, %s, %s, %s::vector, %s)",
        page_size=insert_page_size,
    )
    conn.commit()
    cursor.close()
    conn.close()
    print(f"Committed {len(embedding_rows)} embedding rows to {embeddings_table_name}.")
else:
    print("No embedding rows to write.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validate the ingestion

# COMMAND ----------

# DBTITLE 1,Inspect embedding counts
import psycopg2
from psycopg2.extras import RealDictCursor

conn = psycopg2.connect(
    host=db_host,
    port=db_port,
    dbname=db_name,
    user=db_user,
    password=db_password,
    sslmode='require',
    cursor_factory=RealDictCursor,
    connect_timeout=10
)
cursor = conn.cursor()
cursor.execute(
    f"""
    SELECT
        COUNT(*) AS embedding_count,
        COUNT(DISTINCT document_id) AS document_count,
        COUNT(DISTINCT model_name) AS model_count
    FROM {embeddings_table_name}
    """
)
validation = cursor.fetchone()
cursor.close()
conn.close()

print(validation)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sample semantic retrieval
# MAGIC
# MAGIC This query mirrors the Flask `/weather/search` endpoint: `<=>` returns cosine distance, so `1 - distance` is the cosine similarity score returned to callers.

# COMMAND ----------

# DBTITLE 1,Verify vector retrieval
import psycopg2
from psycopg2.extras import RealDictCursor

sample_query = "flash flood risk near rivers"
sample_vector = model.encode([sample_query], normalize_embeddings=True, show_progress_bar=False)[0]
sample_vector_literal = "[" + ",".join(f"{float(value):.9g}" for value in sample_vector) + "]"

conn = psycopg2.connect(
    host=db_host,
    port=db_port,
    dbname=db_name,
    user=db_user,
    password=db_password,
    sslmode='require',
    cursor_factory=RealDictCursor,
    connect_timeout=10
)
cursor = conn.cursor()
cursor.execute(
    f"""
    SELECT
        d.location,
        d.headline,
        e.chunk_text,
        1 - (e.embedding <=> %s::vector) AS similarity
    FROM {embeddings_table_name} e
    JOIN {documents_table_name} d ON d.id = e.document_id
    WHERE e.model_name = %s
    ORDER BY e.embedding <=> %s::vector
    LIMIT 5
    """,
    (sample_vector_literal, embedding_model_name, sample_vector_literal)
)
results = cursor.fetchall()
cursor.close()
conn.close()

for result in results:
    print(f"[{float(result['similarity']):.4f}] {result['location']} | {result['headline']}")
    print(result["chunk_text"][:500])
    print("-" * 80)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline complete
# MAGIC
# MAGIC The weather retrieval path is now ready:
# MAGIC
# MAGIC `weather_documents` → chunking → `all-MiniLM-L6-v2` (384-dim) → `weather_embeddings` → HNSW cosine search → `POST /weather/search`
