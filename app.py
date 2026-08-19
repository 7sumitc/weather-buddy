"""Databricks App: NWS weather ingestion and semantic retrieval."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template, request
from sentence_transformers import SentenceTransformer

import lakebase
from weather_client import WeatherClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("weather-app")

app = Flask(__name__)

WEATHER_DOCUMENTS_TABLE = os.environ.get("WEATHER_DOCUMENTS_TABLE", "weather_documents")
WEATHER_EMBEDDINGS_TABLE = os.environ.get("WEATHER_EMBEDDINGS_TABLE", "weather_embeddings")
EMBEDDING_MODEL_NAME = os.environ.get(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_DIM = 384

_embedding_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        logger.info("Loading embedding model %s", EMBEDDING_MODEL_NAME)
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def ensure_weather_tables() -> None:
    """Create/migrate the weather schema and seed a small base dataset.

    The ALTER statements are intentionally idempotent so an older
    weather_documents table can be upgraded in place.
    """
    lakebase.run_write("CREATE EXTENSION IF NOT EXISTS vector")

    # Create the current schema when the table does not exist.
    lakebase.run_write(
        f"""
        CREATE TABLE IF NOT EXISTS {WEATHER_DOCUMENTS_TABLE} (
            id TEXT PRIMARY KEY,
            location TEXT NOT NULL DEFAULT '',
            source_type TEXT NOT NULL DEFAULT 'forecast'
                CHECK (source_type IN ('alert', 'forecast')),
            headline TEXT,
            narrative_text TEXT NOT NULL,
            issued_at TIMESTAMPTZ,
            effective_at TIMESTAMPTZ,
            payload JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )

    # Upgrade the earlier weather-buddy schema if it already exists.
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ADD COLUMN IF NOT EXISTS location TEXT"
    )
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ADD COLUMN IF NOT EXISTS source_type TEXT"
    )
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ADD COLUMN IF NOT EXISTS headline TEXT"
    )
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ADD COLUMN IF NOT EXISTS narrative_text TEXT"
    )
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ADD COLUMN IF NOT EXISTS issued_at TIMESTAMPTZ"
    )
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ADD COLUMN IF NOT EXISTS effective_at TIMESTAMPTZ"
    )
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ADD COLUMN IF NOT EXISTS payload JSONB"
    )
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ADD COLUMN IF NOT EXISTS synced_at TIMESTAMPTZ DEFAULT now()"
    )
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ADD COLUMN IF NOT EXISTS event_type TEXT"
    )
    # Some earlier weather-buddy deployments created event_type as NOT NULL
    # with no default. It's fully superseded by source_type/headline now, so
    # relax the constraint rather than trying to keep populating a dead column.
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ALTER COLUMN event_type DROP NOT NULL"
    )
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ADD COLUMN IF NOT EXISTS metadata JSONB"
    )

    # Migrate the previous event_type-based schema to source_type.
    lakebase.run_write(
        f"""
        UPDATE {WEATHER_DOCUMENTS_TABLE}
        SET source_type = CASE
            WHEN LOWER(COALESCE(event_type, '')) LIKE '%alert%' THEN 'alert'
            ELSE 'forecast'
        END
        WHERE source_type IS NULL
        """
    )
    lakebase.run_write(
        f"""
        UPDATE {WEATHER_DOCUMENTS_TABLE}
        SET headline = COALESCE(headline, NULLIF(event_type, ''))
        WHERE headline IS NULL
        """
    )
    lakebase.run_write(
        f"""
        UPDATE {WEATHER_DOCUMENTS_TABLE}
        SET payload = COALESCE(payload, metadata, '{{}}'::jsonb)
        WHERE payload IS NULL
        """
    )
    lakebase.run_write(
        f"""
        UPDATE {WEATHER_DOCUMENTS_TABLE}
        SET location = COALESCE(location, '')
        WHERE location IS NULL
        """
    )
    lakebase.run_write(
        f"""
        UPDATE {WEATHER_DOCUMENTS_TABLE}
        SET narrative_text = COALESCE(narrative_text, '')
        WHERE narrative_text IS NULL
        """
    )
    lakebase.run_write(
        f"""
        UPDATE {WEATHER_DOCUMENTS_TABLE}
        SET synced_at = COALESCE(synced_at, now())
        WHERE synced_at IS NULL
        """
    )

    # Constraints/defaults are added after the backfill so existing deployments
    # can be upgraded without dropping data.
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ALTER COLUMN location SET DEFAULT ''"
    )
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ALTER COLUMN source_type SET DEFAULT 'forecast'"
    )
    lakebase.run_write(
        f"ALTER TABLE {WEATHER_DOCUMENTS_TABLE} "
        "ALTER COLUMN payload SET DEFAULT '{}'::jsonb"
    )

    # Index creation must happen only after source_type exists.
    lakebase.run_write(
        f"CREATE INDEX IF NOT EXISTS idx_{WEATHER_DOCUMENTS_TABLE}_location "
        f"ON {WEATHER_DOCUMENTS_TABLE} (location)"
    )
    lakebase.run_write(
        f"CREATE INDEX IF NOT EXISTS idx_{WEATHER_DOCUMENTS_TABLE}_source_type "
        f"ON {WEATHER_DOCUMENTS_TABLE} (source_type)"
    )

    lakebase.run_write(
        f"""
        CREATE TABLE IF NOT EXISTS {WEATHER_EMBEDDINGS_TABLE} (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL REFERENCES {WEATHER_DOCUMENTS_TABLE}(id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            chunk_text TEXT NOT NULL,
            embedding VECTOR({EMBEDDING_DIM}) NOT NULL,
            model_name TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (document_id, chunk_index, model_name)
        )
        """
    )
    lakebase.run_write(
        f"CREATE INDEX IF NOT EXISTS idx_{WEATHER_EMBEDDINGS_TABLE}_embedding "
        f"ON {WEATHER_EMBEDDINGS_TABLE} USING hnsw (embedding vector_cosine_ops)"
    )
    lakebase.run_write(
        f"CREATE INDEX IF NOT EXISTS idx_{WEATHER_EMBEDDINGS_TABLE}_document "
        f"ON {WEATHER_EMBEDDINGS_TABLE} (document_id)"
    )

    seed_sample_weather_documents()


def seed_sample_weather_documents() -> int:
    """Insert starter weather documents only when the base table is empty.

    These records make the Lakebase base table immediately usable for the
    embedding notebook during development. Real operational data is populated
    by POST /weather/sync from NWS.
    """
    existing = lakebase.run_query(
        f"SELECT 1 FROM {WEATHER_DOCUMENTS_TABLE} LIMIT 1"
    )
    if existing:
        return 0

    samples = [
        (
            "seed-weather-chicago-flood",
            "Chicago, IL",
            "alert",
            "Flood Watch",
            "Periods of heavy rainfall may produce localized flooding, especially near rivers, low-lying areas, and locations with poor drainage. Monitor forecasts and be prepared for rapidly changing conditions.",
        ),
        (
            "seed-weather-austin-thunderstorm",
            "Austin, TX",
            "alert",
            "Severe Thunderstorm Risk",
            "Scattered thunderstorms are possible with damaging wind gusts and locally heavy rainfall. Stronger storms may create hazardous travel conditions and temporary flooding in low-lying areas.",
        ),
        (
            "seed-weather-denver-snow",
            "Denver, CO",
            "forecast",
            "Winter Weather Forecast",
            "A period of snow is possible with colder temperatures. Roads may become slippery, particularly overnight and during the morning commute. Travelers should monitor the latest forecast and road conditions.",
        ),
        (
            "seed-weather-miami-heat",
            "Miami, FL",
            "forecast",
            "Heat and Thunderstorm Outlook",
            "Hot and humid conditions are expected with scattered afternoon thunderstorms. Brief heavy rain, frequent lightning, and gusty winds may occur with stronger storms.",
        ),
        (
            "seed-weather-seattle-rain",
            "Seattle, WA",
            "forecast",
            "Rainy Weekend Outlook",
            "Periods of rain are expected through the weekend. Wet roads may reduce visibility and increase travel hazards, with heavier rainfall possible at times.",
        ),
    ]

    rows = lakebase.run_write_returning(
        f"""
        INSERT INTO {WEATHER_DOCUMENTS_TABLE}
            (id, location, source_type, headline, narrative_text,
             issued_at, effective_at, payload, synced_at)
        VALUES
            (%s, %s, %s, %s, %s, now(), now(), %s::jsonb, now()),
            (%s, %s, %s, %s, %s, now(), now(), %s::jsonb, now()),
            (%s, %s, %s, %s, %s, now(), now(), %s::jsonb, now()),
            (%s, %s, %s, %s, %s, now(), now(), %s::jsonb, now()),
            (%s, %s, %s, %s, %s, now(), now(), %s::jsonb, now())
        RETURNING id
        """,
        tuple(
            value
            for row in samples
            for value in (*row, json.dumps({"seed": True, "source": "development"}))
        ),
    )
    logger.info("Seeded %d starter weather documents", len(rows))
    return len(rows)


def _parse_locations(body: dict) -> list[str | dict]:
    locations = body.get("locations")
    if not isinstance(locations, list) or not locations:
        raise ValueError("locations must be a non-empty list")
    normalized = []
    for item in locations:
        if isinstance(item, str) and item.strip():
            normalized.append(item.strip())
        elif (
            isinstance(item, dict)
            and (item.get("lat") is not None or item.get("latitude") is not None)
            and (item.get("lon") is not None or item.get("longitude") is not None)
        ):
            normalized.append(item)
        else:
            raise ValueError("Each location must be 'City, ST', 'lat,lon', or a coordinate object")
    return normalized


def _parse_limit(value, default=50, maximum=200) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = default
    return max(1, min(limit, maximum))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/search")
def search_page():
    return render_template("search.html")


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok"})


@app.errorhandler(Exception)
def handle_exception(err):
    logger.exception("Unhandled request error")
    return jsonify({"error": str(err)}), getattr(err, "code", 500) if isinstance(getattr(err, "code", 500), int) else 500


@app.route("/weather/sync", methods=["POST"])
def sync_weather():
    body = request.get_json(silent=True) or {}
    try:
        locations = _parse_locations(body)
        limit = _parse_limit(body.get("limit"), default=50, maximum=200)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    ensure_weather_tables()
    client = WeatherClient()
    total = 0
    location_counts = {}

    for location in locations:
        remaining = limit - total
        if remaining <= 0:
            break
        docs = client.fetch_documents(location, limit=remaining)
        count = 0
        with lakebase.get_connection() as conn:
            with conn.cursor() as cur:
                for doc in docs:
                    cur.execute(
                        f"""
                        INSERT INTO {WEATHER_DOCUMENTS_TABLE}
                            (id, location, source_type, headline, narrative_text,
                             issued_at, effective_at, payload, synced_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                        ON CONFLICT (id) DO UPDATE SET
                            location = EXCLUDED.location,
                            source_type = EXCLUDED.source_type,
                            headline = EXCLUDED.headline,
                            narrative_text = EXCLUDED.narrative_text,
                            issued_at = EXCLUDED.issued_at,
                            effective_at = EXCLUDED.effective_at,
                            payload = EXCLUDED.payload,
                            synced_at = EXCLUDED.synced_at
                        """,
                        (
                            doc["id"],
                            doc["location"],
                            doc["source_type"],
                            doc["headline"],
                            doc["narrative_text"],
                            doc["issued_at"],
                            doc["effective_at"],
                            json.dumps(doc["payload"]),
                            doc["synced_at"],
                        ),
                    )
                    count += 1
                conn.commit()
        total += count
        location_counts[str(location)] = count

    return jsonify({"synced": total, "locations": location_counts})


@app.route("/weather/documents", methods=["GET"])
def list_weather_documents():
    ensure_weather_tables()
    limit = _parse_limit(request.args.get("limit"), default=50, maximum=200)
    rows = lakebase.run_query(
        f"""
        SELECT id, location, source_type, headline, narrative_text,
               issued_at, effective_at, synced_at
        FROM {WEATHER_DOCUMENTS_TABLE}
        ORDER BY COALESCE(issued_at, synced_at) DESC
        LIMIT %s
        """,
        (limit,),
    )
    return jsonify(rows)


@app.route("/weather/search", methods=["POST"])
def search_weather():
    body = request.get_json(silent=True) or {}
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        return jsonify({"error": "query must be a non-empty string"}), 400

    top_k = _parse_limit(body.get("top_k"), default=5, maximum=20)
    ensure_weather_tables()

    if not lakebase.run_query(f"SELECT 1 FROM {WEATHER_EMBEDDINGS_TABLE} LIMIT 1"):
        return jsonify([])

    model = get_embedding_model()
    query_embedding = model.encode(query.strip(), normalize_embeddings=True).tolist()
    vector_literal = "[" + ",".join(f"{float(x):.9g}" for x in query_embedding) + "]"

    rows = lakebase.run_query(
        f"""
        SELECT d.id,
               d.location,
               d.headline,
               d.source_type,
               d.narrative_text,
               e.chunk_text,
               e.chunk_index,
               1 - (e.embedding <=> %s::vector) AS similarity
        FROM {WEATHER_EMBEDDINGS_TABLE} e
        JOIN {WEATHER_DOCUMENTS_TABLE} d ON d.id = e.document_id
        WHERE e.model_name = %s
        ORDER BY e.embedding <=> %s::vector
        LIMIT %s
        """,
        (vector_literal, EMBEDDING_MODEL_NAME, vector_literal, top_k),
    )

    for row in rows:
        row["similarity"] = float(row["similarity"]) if row["similarity"] is not None else None
    return jsonify(rows)


if __name__ == "__main__":
    ensure_weather_tables()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
