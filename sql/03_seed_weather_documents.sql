-- Development seed data for the weather base table.
-- The Flask app also inserts these records automatically when weather_documents is empty.
INSERT INTO weather_documents
    (id, location, source_type, headline, narrative_text, issued_at, effective_at, payload)
VALUES
(
    'seed-weather-chicago-flood',
    'Chicago, IL',
    'alert',
    'Flood Watch',
    'Periods of heavy rainfall may produce localized flooding, especially near rivers, low-lying areas, and locations with poor drainage. Monitor forecasts and be prepared for rapidly changing conditions.',
    now(), now(), '{"seed": true, "source": "development"}'::jsonb
),
(
    'seed-weather-austin-thunderstorm',
    'Austin, TX',
    'alert',
    'Severe Thunderstorm Risk',
    'Scattered thunderstorms are possible with damaging wind gusts and locally heavy rainfall. Stronger storms may create hazardous travel conditions and temporary flooding in low-lying areas.',
    now(), now(), '{"seed": true, "source": "development"}'::jsonb
),
(
    'seed-weather-denver-snow',
    'Denver, CO',
    'forecast',
    'Winter Weather Forecast',
    'A period of snow is possible with colder temperatures. Roads may become slippery, particularly overnight and during the morning commute. Travelers should monitor the latest forecast and road conditions.',
    now(), now(), '{"seed": true, "source": "development"}'::jsonb
),
(
    'seed-weather-miami-heat',
    'Miami, FL',
    'forecast',
    'Heat and Thunderstorm Outlook',
    'Hot and humid conditions are expected with scattered afternoon thunderstorms. Brief heavy rain, frequent lightning, and gusty winds may occur with stronger storms.',
    now(), now(), '{"seed": true, "source": "development"}'::jsonb
),
(
    'seed-weather-seattle-rain',
    'Seattle, WA',
    'forecast',
    'Rainy Weekend Outlook',
    'Periods of rain are expected through the weekend. Wet roads may reduce visibility and increase travel hazards, with heavier rainfall possible at times.',
    now(), now(), '{"seed": true, "source": "development"}'::jsonb
)
ON CONFLICT (id) DO NOTHING;
