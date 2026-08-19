# Weather Lakebase schema

Run `01_setup_weather_documents.sql` followed by `02_setup_weather_embeddings.sql`.
For development/sample data, optionally run `03_seed_weather_documents.sql`.

The Flask app also creates/migrates the weather tables idempotently and seeds five
starter weather documents when `weather_documents` is empty. Real operational data
is populated by `POST /weather/sync` from the NWS API.
