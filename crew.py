"""A CrewAI crew that finds and recommends the best-value flight.

Two agents work in sequence:
  1) Flight Search Specialist  — uses the FlightSearchTool to gather options
  2) Travel Advisor            — analyses them and recommends the best value

Run:  uv run python crew.py
(Needs an LLM key in your .env — see .env.example. Pick the provider with
 LLM_PROVIDER; the chosen one powers the agents.)
"""

from crewai import Agent, Crew, Process, Task
from dotenv import load_dotenv

from flights_tool import BookingLinkTool, FlightSearchTool
from llms import get_llm

load_dotenv()

# One LLM, chosen by LLM_PROVIDER in .env (openai / gemini / groq / ollama).
# Both agents share it; give an agent its own get_llm() if you want a mix.
llm = get_llm()

# The search tool gathers flights; the booking tool reads back its stashed
# tokens to resolve a booking link, so they must share the SAME instance.
flight_tool = FlightSearchTool()
booking_tool = BookingLinkTool(search_tool=flight_tool)

# --- Agents -----------------------------------------------------------------
# An Agent is a role + goal + backstory (which shape its behaviour) plus the
# tools it may call. The LLM "plays" this role.
researcher = Agent(
    role="Flight Search Specialist",
    goal="Find every available flight option for the requested trip.",
    backstory=(
        "You are meticulous at querying flight data and never miss an option. "
        "You always use the Flight Search tool to get real data."
    ),
    tools=[flight_tool],
    llm=llm,
    verbose=True,
)

advisor = Agent(
    role="Travel Advisor",
    goal="Recommend the cheapest and the best-value flight, with clear reasoning.",
    backstory=(
        "A seasoned travel advisor who weighs price against duration and stops, "
        "and explains trade-offs in plain language."
    ),
    tools=[booking_tool],
    llm=llm,
    verbose=True,
)

# --- Tasks ------------------------------------------------------------------
# A Task is a unit of work assigned to an agent. The {placeholders} get filled
# from the inputs passed to crew.kickoff(). `expected_output` tells the agent
# what "done" looks like.
search_task = Task(
    description=(
        "Search for flights from {departure_id} to {arrival_id}, "
        "departing {outbound_date}. Return date: {return_date} "
        "(if blank, search one-way). Pass these to the Flight Search tool."
    ),
    expected_output=(
        "A clear list of every flight option found, each with airline, price, "
        "total duration, and number of stops."
    ),
    agent=researcher,
)

recommend_task = Task(
    description=(
        "Using the flight options found, identify the single cheapest flight and "
        "the best-value flight (a sensible balance of price, duration, and stops). "
        "Explain the trade-off between them. Then call the Booking Link tool with "
        "the `id` of each flight you recommend to get where to book it (airline, "
        "fare, price). Do NOT write out any long search/booking URL yourself — "
        "the program prints the exact link separately."
    ),
    expected_output=(
        "A short report with four parts: (1) the cheapest flight, (2) the "
        "best-value flight, (3) a one-paragraph recommendation, and (4) booking "
        "details for the recommended flight(s) — airline/fare/price from the "
        "Booking Link tool. Do not paste any long URL."
    ),
    agent=advisor,
    context=[search_task],  # feeds the search results into this task
)

# --- Crew -------------------------------------------------------------------
# The Crew wires agents + tasks together. `sequential` runs tasks in order,
# passing each task's output forward.
crew = Crew(
    agents=[researcher, advisor],
    tasks=[search_task, recommend_task],
    process=Process.sequential,
    verbose=True,
)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Find the best-value flight.")
    parser.add_argument("--from", dest="departure_id", default="JFK",
                        help="Departure airport code (default: JFK)")
    parser.add_argument("--to", dest="arrival_id", default="LAX",
                        help="Arrival airport code (default: LAX)")
    parser.add_argument("--date", dest="outbound_date", default="2026-07-04",
                        help="Outbound date YYYY-MM-DD (default: 2026-07-04)")
    parser.add_argument("--return", dest="return_date", default=None,
                        help="Return date YYYY-MM-DD (omit for a one-way trip).")
    parser.add_argument("--max-stops", type=int, default=None,
                        help="Drop flights with more than this many stops.")
    parser.add_argument("--max-duration", type=int, default=None,
                        help="Drop flights longer than this many minutes.")
    args = parser.parse_args()

    # Apply the hard constraints to the tool — every search now respects them.
    flight_tool.max_stops = args.max_stops
    flight_tool.max_duration_minutes = args.max_duration

    # These keys must match the {placeholders} in the task descriptions above.
    inputs = {
        "departure_id": args.departure_id,
        "arrival_id": args.arrival_id,
        "outbound_date": args.outbound_date,
        # Empty string (not None) so it slots cleanly into the task template.
        "return_date": args.return_date or "",
    }
    result = crew.kickoff(inputs=inputs)
    print("\n\n========== FINAL RECOMMENDATION ==========\n")
    print(result)

    # Print the Google Flights deep link DETERMINISTICALLY here, not via the LLM:
    # the base64 `tfs` blob is too long for a model to reproduce without errors.
    from flights_tool import google_flights_url

    link = google_flights_url(
        args.departure_id, args.arrival_id, args.outbound_date, args.return_date
    )
    print("\nOpen this search on Google Flights:\n" + link)
