"""A CrewAI tool that searches for flights.

Data source lives in ONE method (`_fetch_flights`):
  - If SEARCHAPI_API_KEY is set, it calls SearchApi's real `google_flights`
    engine and maps the response into this tool's flight shape.
  - Otherwise it falls back to realistic SAMPLE data, so the crew still runs
    with no flight-API key (handy for demos).
"""

import os
from base64 import b64encode
from typing import Any
from urllib.parse import quote_plus

import httpx
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

# SearchApi's single SERP endpoint; the `engine` param selects google_flights.
SEARCHAPI_URL = "https://www.searchapi.io/api/v1/search"


# --- Google Flights deep link -----------------------------------------------
# Google Flights encodes a search in a `tfs` URL param: a base64 protobuf. These
# tiny helpers hand-encode it (no protobuf dep). Field numbers come from Google's
# own schema: Airport.airport=2; FlightData.date=2/from=13/to=14; Info.data=3/
# passengers=8/seat=9/trip=19; Trip ROUND_TRIP=1, ONE_WAY=2.
def _pb_varint(n: int) -> bytes:
    out = b""
    while True:
        b = n & 0x7F
        n >>= 7
        out += bytes([b | (0x80 if n else 0)])
        if not n:
            return out


def _pb_len(field: int, payload: bytes) -> bytes:
    """A length-delimited protobuf field (string or embedded message)."""
    return _pb_varint(field << 3 | 2) + _pb_varint(len(payload)) + payload


def _pb_int(field: int, value: int) -> bytes:
    """A varint protobuf field (enum / int)."""
    return _pb_varint(field << 3) + _pb_varint(value)


def google_flights_url(
    departure_id: str,
    arrival_id: str,
    outbound_date: str,
    return_date: str | None = None,
) -> str:
    """Build a Google Flights deep link that opens this exact search."""

    def airport(code: str) -> bytes:
        return _pb_len(2, code.encode())

    def leg(date: str, frm: str, to: str) -> bytes:
        return _pb_len(2, date.encode()) + _pb_len(13, airport(frm)) + _pb_len(
            14, airport(to)
        )

    if return_date:
        legs = [
            leg(outbound_date, departure_id, arrival_id),
            leg(return_date, arrival_id, departure_id),
        ]
        trip = 1  # ROUND_TRIP
    else:
        legs = [leg(outbound_date, departure_id, arrival_id)]
        trip = 2  # ONE_WAY

    info = b"".join(_pb_len(3, leg_bytes) for leg_bytes in legs)
    info += _pb_int(8, 1)  # passengers: one ADULT
    info += _pb_int(9, 1)  # seat: ECONOMY
    info += _pb_int(19, trip)
    tfs = quote_plus(b64encode(info).decode())
    return f"https://www.google.com/travel/flights/search?tfs={tfs}"


class FlightSearchInput(BaseModel):
    """Arguments the agent must provide to search flights."""

    departure_id: str = Field(
        ..., description="Departure airport IATA code, e.g. 'JFK'."
    )
    arrival_id: str = Field(..., description="Arrival airport IATA code, e.g. 'LAX'.")
    outbound_date: str = Field(..., description="Outbound date in YYYY-MM-DD format.")
    return_date: str | None = Field(
        None, description="Return date in YYYY-MM-DD format (round trips only)."
    )


class FlightSearchTool(BaseTool):
    name: str = "Flight Search"
    description: str = (
        "Search available flights between two airports for the given dates. "
        "Returns a list of options with price (USD), airline, total duration, "
        "and number of stops."
    )
    args_schema: type[BaseModel] = FlightSearchInput

    # Hard constraints applied to EVERY search (None = no limit). These are set
    # once in crew.py from the CLI, so the agent can never return a flight that
    # violates them — the filtering is deterministic, not up to the LLM.
    max_stops: int | None = None
    max_duration_minutes: int | None = None

    # Per-run state the BookingLinkTool reads back. We map a short flight `id`
    # to its (huge) booking_token and remember the params, so a booking link can
    # be resolved later without the LLM ever copying the raw token.
    tokens: dict[str, str] = Field(default_factory=dict)
    last_params: dict[str, Any] = Field(default_factory=dict)

    def _run(
        self,
        departure_id: str,
        arrival_id: str,
        outbound_date: str,
        return_date: str | None = None,
    ) -> Any:
        # The LLM often drops zero-padding (e.g. "2027-3-15"), which SearchApi
        # rejects. Don't trust the model's formatting — normalize it here.
        outbound_date = self._normalize_date(outbound_date)
        return_date = self._normalize_date(return_date)

        all_flights = self._fetch_flights(
            departure_id, arrival_id, outbound_date, return_date
        )
        flights = self._apply_constraints(all_flights)

        # Give each surviving flight a short id and stash its booking_token out
        # of the LLM's sight (the token is a 200+ char blob it can't reproduce).
        self.tokens.clear()
        for i, f in enumerate(flights, 1):
            f["id"] = str(i)
            token = f.pop("booking_token", None)
            if token:
                self.tokens[f["id"]] = token

        result = {
            "route": f"{departure_id} -> {arrival_id}",
            "outbound_date": outbound_date,
            "return_date": return_date,
            "constraints": {
                "max_stops": self.max_stops,
                "max_duration_minutes": self.max_duration_minutes,
            },
            # Deep link that opens this exact Google Flights search.
            "search_url": self._search_url(
                departure_id, arrival_id, outbound_date, return_date
            ),
            "flights": flights,
        }
        # If constraints filtered everything out, say so clearly — and tell the
        # agent what to do — so it relays a helpful message instead of guessing.
        if not flights:
            if all_flights:
                result["note"] = (
                    f"No flights matched the constraints "
                    f"(max_stops={self.max_stops}, "
                    f"max_duration_minutes={self.max_duration_minutes}). "
                    f"{len(all_flights)} flight(s) exist for this route but all "
                    f"were filtered out. Advise the user to relax the limits."
                )
            else:
                result["note"] = (
                    "No flights are available for this route and date at all."
                )
        return result

    @staticmethod
    def _normalize_date(date_str: str | None) -> str | None:
        """Coerce a YYYY-M-D-ish date into strict zero-padded YYYY-MM-DD."""
        if not date_str:
            return date_str
        parts = date_str.strip().split("-")
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            y, m, d = parts
            return f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
        return date_str  # leave anything unexpected for the API to report

    def _search_url(
        self,
        departure_id: str,
        arrival_id: str,
        outbound_date: str,
        return_date: str | None = None,
    ) -> str:
        """Deep link that opens this exact Google Flights search (route+dates)."""
        return google_flights_url(
            departure_id, arrival_id, outbound_date, return_date
        )

    def _apply_constraints(
        self, flights: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Drop any flight that breaks a configured limit."""
        kept = []
        for f in flights:
            if self.max_stops is not None and f["stops"] > self.max_stops:
                continue
            if (
                self.max_duration_minutes is not None
                and f["duration_minutes"] > self.max_duration_minutes
            ):
                continue
            kept.append(f)
        return kept

    def _fetch_flights(
        self,
        departure_id: str,
        arrival_id: str,
        outbound_date: str,
        return_date: str | None,
    ) -> list[dict[str, Any]]:
        """Return flights — from SearchApi if a key is set, else sample data."""
        if os.environ.get("SEARCHAPI_API_KEY"):
            return self._searchapi_flights(
                departure_id, arrival_id, outbound_date, return_date
            )
        return self._sample_flights(outbound_date)

    def _searchapi_flights(
        self,
        departure_id: str,
        arrival_id: str,
        outbound_date: str,
        return_date: str | None,
    ) -> list[dict[str, Any]]:
        """Call SearchApi's google_flights engine and map it to our shape."""
        params = {
            "engine": "google_flights",
            "departure_id": departure_id,
            "arrival_id": arrival_id,
            "outbound_date": outbound_date,
            "flight_type": "round_trip" if return_date else "one_way",
            "currency": "USD",
        }
        if return_date:
            params["return_date"] = return_date

        # Remembered so BookingLinkTool can replay them with a booking_token.
        self.last_params = dict(params)

        headers = {"Authorization": f"Bearer {os.environ['SEARCHAPI_API_KEY']}"}
        with httpx.Client(timeout=60) as client:
            resp = client.get(SEARCHAPI_URL, params=params, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        # SearchApi splits itineraries across two lists; we treat them the same.
        itineraries = data.get("best_flights", []) + data.get("other_flights", [])
        return [self._map_itinerary(it) for it in itineraries]

    @staticmethod
    def _map_itinerary(it: dict[str, Any]) -> dict[str, Any]:
        """Flatten one SearchApi itinerary into our flat flight dict."""
        segments = it.get("flights", [])
        first, last = segments[0], segments[-1]
        # An itinerary can mix carriers; list each distinct one, in order.
        airlines = list(dict.fromkeys(s.get("airline") for s in segments))
        return {
            "airline": " / ".join(a for a in airlines if a),
            "price_usd": it.get("price"),
            "duration_minutes": it.get("total_duration"),
            "stops": max(len(segments) - 1, 0),
            "departure_time": (
                f"{first['departure_airport']['date']} "
                f"{first['departure_airport']['time']}"
            ),
            "arrival_time": (
                f"{last['arrival_airport']['date']} "
                f"{last['arrival_airport']['time']}"
            ),
            # Token Google uses to open this exact itinerary's booking options.
            "booking_token": it.get("booking_token"),
        }

    @staticmethod
    def _sample_flights(outbound_date: str) -> list[dict[str, Any]]:
        """Realistic fallback data so the crew runs with no flight-API key."""
        return [
            {
                "airline": "Delta",
                "price_usd": 312,
                "duration_minutes": 372,
                "stops": 0,
                "departure_time": f"{outbound_date} 08:15",
                "arrival_time": f"{outbound_date} 11:27",
            },
            {
                "airline": "JetBlue",
                "price_usd": 289,
                "duration_minutes": 401,
                "stops": 0,
                "departure_time": f"{outbound_date} 14:40",
                "arrival_time": f"{outbound_date} 18:21",
            },
            {
                "airline": "American",
                "price_usd": 256,
                "duration_minutes": 555,
                "stops": 1,
                "departure_time": f"{outbound_date} 06:00",
                "arrival_time": f"{outbound_date} 11:15",
            },
            {
                "airline": "United",
                "price_usd": 341,
                "duration_minutes": 388,
                "stops": 0,
                "departure_time": f"{outbound_date} 19:05",
                "arrival_time": f"{outbound_date} 22:33",
            },
            {
                "airline": "Spirit",
                "price_usd": 198,
                "duration_minutes": 640,
                "stops": 1,
                "departure_time": f"{outbound_date} 22:10",
                "arrival_time": f"{outbound_date} 03:50",
            },
        ]


class BookingLinkInput(BaseModel):
    """Arguments for resolving a booking link."""

    flight_id: str = Field(
        ..., description="The `id` of a flight from the Flight Search results."
    )


class BookingLinkTool(BaseTool):
    name: str = "Booking Link"
    description: str = (
        "Given a flight `id` from the Flight Search results, return where to "
        "book it (airline, fare, price) plus a link to open the search. "
        "Call this for the flight(s) you finally recommend."
    )
    args_schema: type[BaseModel] = BookingLinkInput

    # Shares the search tool's stashed tokens + params (set in crew.py).
    search_tool: FlightSearchTool

    def _run(self, flight_id: str) -> Any:
        token = self.search_tool.tokens.get(str(flight_id))
        if not token:
            # No token => sample data, or an id that wasn't in the results.
            return {
                "flight_id": flight_id,
                "booking_link": None,
                "note": (
                    "No booking token for this flight (running on sample data, "
                    "or unknown id). Use the search_url to book."
                ),
            }

        # Replay the original search params plus the booking_token. SearchApi
        # then returns concrete booking options for this one itinerary.
        params = dict(self.search_tool.last_params)
        params["booking_token"] = token
        headers = {"Authorization": f"Bearer {os.environ['SEARCHAPI_API_KEY']}"}
        with httpx.Client(timeout=60) as client:
            resp = client.get(SEARCHAPI_URL, params=params, headers=headers)
            resp.raise_for_status()
            options = resp.json().get("booking_options", [])

        if not options:
            return {"flight_id": flight_id, "booking_link": None,
                    "note": "No booking options returned for this flight."}

        # Cheapest place to book it. Google's actual checkout is a POST redirect
        # (not a plain link), so we hand back who/what/price + the clickable
        # Google Flights search as the action.
        best = min(options, key=lambda o: o.get("price") or float("inf"))
        return {
            "flight_id": flight_id,
            "book_with": best.get("book_with"),
            "fare_type": best.get("fare_type") or best.get("option_title"),
            "price_usd": best.get("price"),
            "booking_search_url": self.search_tool._search_url(
                self.search_tool.last_params["departure_id"],
                self.search_tool.last_params["arrival_id"],
                self.search_tool.last_params["outbound_date"],
                self.search_tool.last_params.get("return_date"),
            ),
        }
