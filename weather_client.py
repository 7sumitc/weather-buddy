"""National Weather Service client for weather document harvesting.

Weather content comes exclusively from api.weather.gov. City/state names are
resolved to coordinates with Nominatim only when a caller supplies a named
location rather than latitude/longitude.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

import requests

logger = logging.getLogger(__name__)

NWS_BASE_URL = os.environ.get("NWS_API_BASE_URL", "https://api.weather.gov").rstrip("/")
GEOCODER_URL = os.environ.get("GEOCODER_URL", "https://nominatim.openstreetmap.org/search")
USER_AGENT = os.environ.get(
    "NWS_USER_AGENT",
    "databricks-lakebase-weather-homework/1.0 (contact@example.com)",
)


class WeatherClient:
    def __init__(self, timeout: int = 30):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": USER_AGENT,
                "Accept": "application/geo+json, application/ld+json, application/json",
            }
        )
        self._last_geocode_at = 0.0

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict:
        url = path if path.startswith("http") else f"{NWS_BASE_URL}{path}"
        response = self.session.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def resolve_location(self, location: str | dict[str, Any]) -> dict[str, Any]:
        """Resolve {lat,lon}, 'lat,lon', or 'City, ST' into NWS point metadata."""
        if isinstance(location, dict):
            lat = location.get("lat", location.get("latitude"))
            lon = location.get("lon", location.get("longitude"))
            label = location.get("label") or f"{lat},{lon}"
        else:
            value = location.strip()
            parts = [p.strip() for p in value.split(",")]
            if len(parts) == 2:
                try:
                    lat, lon = float(parts[0]), float(parts[1])
                    label = value
                except ValueError:
                    lat = lon = None
                    label = value
            else:
                lat = lon = None
                label = value

        if lat is None or lon is None:
            lat, lon = self._geocode_city_state(label)

        point = self._get(f"/points/{lat},{lon}")
        props = point.get("properties", {})
        return {
            "location": label,
            "latitude": float(lat),
            "longitude": float(lon),
            "office": props.get("cwa"),
            "grid_x": props.get("gridX"),
            "grid_y": props.get("gridY"),
            "forecast_url": props.get("forecast"),
            "forecast_hourly_url": props.get("forecastHourly"),
        }

    def _geocode_city_state(self, value: str) -> tuple[float, float]:
        now = time.monotonic()
        wait = 1.0 - (now - self._last_geocode_at)
        if wait > 0:
            time.sleep(wait)

        response = self.session.get(
            GEOCODER_URL,
            params={"q": value, "format": "jsonv2", "limit": 1, "countrycodes": "us"},
            headers={"Accept": "application/json"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        self._last_geocode_at = time.monotonic()
        results = response.json()
        if not results:
            raise ValueError(f"Could not resolve location: {value}")
        return float(results[0]["lat"]), float(results[0]["lon"])

    def fetch_documents(
        self, location: str | dict[str, Any], limit: int = 50
    ) -> list[dict[str, Any]]:
        """Fetch active point alerts and the latest NWS Area Forecast Discussion."""
        if limit <= 0:
            return []

        meta = self.resolve_location(location)
        docs: list[dict[str, Any]] = []

        alerts = self._get(
            "/alerts/active",
            params={"point": f"{meta['latitude']},{meta['longitude']}", "limit": limit},
        )
        for feature in alerts.get("features", []):
            if len(docs) >= limit:
                break
            props = feature.get("properties") or {}
            alert_id = feature.get("id") or props.get("id")
            description = (props.get("description") or "").strip()
            instruction = (props.get("instruction") or "").strip()
            narrative = "\n\n".join(x for x in (description, instruction) if x)
            if not alert_id or not narrative:
                continue
            docs.append(
                self._document(
                    doc_id=alert_id,
                    location=meta["location"],
                    source_type="alert",
                    headline=props.get("headline") or props.get("event") or "Weather Alert",
                    narrative_text=narrative,
                    effective_at=props.get("effective") or props.get("onset"),
                    issued_at=props.get("sent") or props.get("effective"),
                    payload=feature,
                )
            )

        # NWS Area Forecast Discussion (AFD) for the location's forecast office.
        office = meta.get("office")
        if office and len(docs) < limit:
            try:
                product = self._get(f"/products/types/AFD/locations/{office}/latest")
                product_id = product.get("id")
                text = (product.get("productText") or product.get("text") or "").strip()
                if product_id and text:
                    docs.append(
                        self._document(
                            doc_id=product_id,
                            location=meta["location"],
                            source_type="forecast",
                            headline=product.get("productName") or "Area Forecast Discussion",
                            narrative_text=text,
                            effective_at=product.get("issuanceTime") or product.get("validTime"),
                            issued_at=product.get("issuanceTime"),
                            payload=product,
                        )
                    )
            except requests.HTTPError as exc:
                logger.warning("AFD fetch failed for office %s: %s", office, exc)

        return docs[:limit]

    @staticmethod
    def _document(
        *,
        doc_id: str,
        location: str,
        source_type: str,
        headline: str,
        narrative_text: str,
        issued_at: str | None,
        effective_at: str | None,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        stable_id = doc_id if doc_id.startswith("http") else hashlib.sha256(doc_id.encode()).hexdigest()
        return {
            "id": stable_id,
            "location": location,
            "source_type": source_type,
            "headline": headline,
            "narrative_text": narrative_text,
            "issued_at": issued_at,
            "effective_at": effective_at,
            "payload": payload,
            "synced_at": now,
        }
