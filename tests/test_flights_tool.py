"""Tests for the flight tool's deterministic, no-LLM logic.

These cover the parts that must be correct regardless of the model: constraint
filtering, date normalization, response mapping, and the Google Flights deep
link. All run offline — `offline` removes the API key so the tool uses sample
data, and the deep-link tests are pure functions.
"""

import base64
from urllib.parse import unquote_plus

import pytest

from flights_tool import FlightSearchTool, google_flights_url


@pytest.fixture
def offline(monkeypatch):
    """Force the sample-data path so tests never hit the network."""
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)


# --- date normalization -----------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2027-3-15", "2027-03-15"),  # the bug the LLM actually produced
        ("2027-03-08", "2027-03-08"),  # already valid
        ("2027-3-1", "2027-03-01"),
        (None, None),
        ("", ""),
        ("not-a-date", "not-a-date"),  # left for the API to reject
    ],
)
def test_normalize_date(raw, expected):
    assert FlightSearchTool()._normalize_date(raw) == expected


# --- constraint filtering (hard, in code — not the prompt) ------------------
def test_apply_constraints_filters_stops_and_duration():
    tool = FlightSearchTool(max_stops=0, max_duration_minutes=400)
    flights = [
        {"airline": "A", "stops": 0, "duration_minutes": 300},  # keep
        {"airline": "B", "stops": 1, "duration_minutes": 300},  # too many stops
        {"airline": "C", "stops": 0, "duration_minutes": 500},  # too long
    ]
    kept = tool._apply_constraints(flights)
    assert [f["airline"] for f in kept] == ["A"]


def test_no_constraints_keeps_everything():
    tool = FlightSearchTool()
    flights = [{"stops": 2, "duration_minutes": 999}]
    assert tool._apply_constraints(flights) == flights


# --- _run behavior on sample data -------------------------------------------
def test_run_assigns_ids_and_hides_booking_token(offline):
    out = FlightSearchTool()._run("JFK", "LAX", "2026-07-04")
    assert out["flights"], "sample data should return flights"
    for i, flight in enumerate(out["flights"], 1):
        assert flight["id"] == str(i)
        assert "booking_token" not in flight  # kept out of the LLM's sight


def test_run_notes_when_constraints_filter_everything(offline):
    out = FlightSearchTool(max_stops=0, max_duration_minutes=1)._run(
        "JFK", "LAX", "2026-07-04"
    )
    assert out["flights"] == []
    assert "filtered out" in out["note"]


# --- SearchApi response mapping ---------------------------------------------
def test_map_itinerary_flattens_segments():
    itinerary = {
        "price": 500,
        "total_duration": 600,
        "booking_token": "TOK",
        "flights": [
            {
                "airline": "Delta",
                "departure_airport": {"id": "JFK", "date": "2027-03-08", "time": "09:00"},
                "arrival_airport": {"id": "ATL", "date": "2027-03-08", "time": "11:00"},
            },
            {
                "airline": "KLM",
                "departure_airport": {"id": "ATL", "date": "2027-03-08", "time": "12:00"},
                "arrival_airport": {"id": "LAX", "date": "2027-03-08", "time": "15:00"},
            },
        ],
    }
    flat = FlightSearchTool._map_itinerary(itinerary)
    assert flat["price_usd"] == 500
    assert flat["duration_minutes"] == 600
    assert flat["stops"] == 1  # 2 segments -> 1 stop
    assert flat["airline"] == "Delta / KLM"
    assert flat["departure_time"] == "2027-03-08 09:00"
    assert flat["arrival_time"] == "2027-03-08 15:00"
    assert flat["booking_token"] == "TOK"


# --- Google Flights deep link (tfs protobuf) --------------------------------
def _decode_tfs(url):
    return base64.b64decode(unquote_plus(url.split("tfs=")[1]))


def test_deep_link_encodes_round_trip_route_and_dates():
    url = google_flights_url("IST", "BUR", "2027-03-08", "2027-03-15")
    assert url.startswith("https://www.google.com/travel/flights/search?tfs=")
    raw = _decode_tfs(url)
    for token in (b"IST", b"BUR", b"2027-03-08", b"2027-03-15"):
        assert token in raw


def test_deep_link_one_way_omits_return_date():
    raw = _decode_tfs(google_flights_url("JFK", "LAX", "2026-07-04"))
    assert b"2026-07-04" in raw
    assert b"2026-07-10" not in raw  # no return leg encoded
