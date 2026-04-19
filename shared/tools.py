from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo


def get_weather(city: str) -> dict[str, str]:
    normalized = city.strip().lower()
    weather_reports = {
        "seoul": "Sunny, 23°C with light wind.",
        "new york": "Partly cloudy, 18°C with mild humidity.",
        "tokyo": "Clear skies, 21°C and dry conditions.",
    }
    report = weather_reports.get(normalized)
    if report is None:
        return {"status": "error", "error_message": f"Weather data is unavailable for '{city}'."}
    return {"status": "success", "city": city, "report": report}


def get_current_time(city: str) -> dict[str, str]:
    normalized = city.strip().lower()
    zones = {
        "seoul": "Asia/Seoul",
        "new york": "America/New_York",
        "tokyo": "Asia/Tokyo",
    }
    zone_name = zones.get(normalized)
    if zone_name is None:
        return {"status": "error", "error_message": f"Timezone data is unavailable for '{city}'."}

    now = dt.datetime.now(ZoneInfo(zone_name))
    return {
        "status": "success",
        "city": city,
        "report": now.strftime("%Y-%m-%d %H:%M:%S %Z%z"),
    }
