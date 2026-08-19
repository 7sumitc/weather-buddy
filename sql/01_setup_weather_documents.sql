-- Weather document store populated from the National Weather Service API.
-- Idempotent schema for fresh databases.
CREATE TABLE IF NOT EXISTS weather_documents (
    id TEXT PRIMARY KEY,
    location TEXT NOT NULL DEFAULT '',
    source_type TEXT NOT NULL DEFAULT 'forecast'
        CHECK (source_type IN ('alert', 'forecast')),
    headline TEXT,
    narrative_text TEXT NOT NULL,
    issued_at TIMESTAMPTZ,
    effective_at TIMESTAMPTZ,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Upgrade older weather-buddy deployments in place.
ALTER TABLE weather_documents ADD COLUMN IF NOT EXISTS location TEXT;
ALTER TABLE weather_documents ADD COLUMN IF NOT EXISTS source_type TEXT;
ALTER TABLE weather_documents ADD COLUMN IF NOT EXISTS headline TEXT;
ALTER TABLE weather_documents ADD COLUMN IF NOT EXISTS narrative_text TEXT;
ALTER TABLE weather_documents ADD COLUMN IF NOT EXISTS issued_at TIMESTAMPTZ;
ALTER TABLE weather_documents ADD COLUMN IF NOT EXISTS effective_at TIMESTAMPTZ;
ALTER TABLE weather_documents ADD COLUMN IF NOT EXISTS payload JSONB;
ALTER TABLE weather_documents ADD COLUMN IF NOT EXISTS synced_at TIMESTAMPTZ DEFAULT now();
ALTER TABLE weather_documents ADD COLUMN IF NOT EXISTS event_type TEXT;
-- Some earlier weather-buddy deployments created event_type as NOT NULL with
-- no default. It's fully superseded by source_type/headline now, so relax
-- the constraint rather than trying to keep populating a dead column.
ALTER TABLE weather_documents ALTER COLUMN event_type DROP NOT NULL;
ALTER TABLE weather_documents ADD COLUMN IF NOT EXISTS metadata JSONB;

UPDATE weather_documents
SET source_type = CASE
    WHEN LOWER(COALESCE(event_type, '')) LIKE '%alert%' THEN 'alert'
    ELSE 'forecast'
END
WHERE source_type IS NULL;

UPDATE weather_documents
SET headline = COALESCE(headline, NULLIF(event_type, ''))
WHERE headline IS NULL;

UPDATE weather_documents
SET payload = COALESCE(payload, metadata, '{}'::jsonb)
WHERE payload IS NULL;

UPDATE weather_documents
SET location = COALESCE(location, ''),
    narrative_text = COALESCE(narrative_text, ''),
    synced_at = COALESCE(synced_at, now());

ALTER TABLE weather_documents ALTER COLUMN location SET DEFAULT '';
ALTER TABLE weather_documents ALTER COLUMN source_type SET DEFAULT 'forecast';
ALTER TABLE weather_documents ALTER COLUMN payload SET DEFAULT '{}'::jsonb;

CREATE INDEX IF NOT EXISTS idx_weather_documents_location
ON weather_documents (location);

CREATE INDEX IF NOT EXISTS idx_weather_documents_source_type
ON weather_documents (source_type);
