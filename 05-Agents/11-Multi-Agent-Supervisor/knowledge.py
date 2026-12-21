"""A tiny offline 'research library' so the agents have something real to look up."""

FACTS = {
    "heat pump efficiency": "Air-source heat pumps deliver about 3 to 4 units of heat per unit of electricity (a COP of 3-4).",
    "heat pump cold weather": "Modern cold-climate heat pumps keep working down to about -25°C, with lower efficiency.",
    "heat pump cost": "Installing an air-source heat pump typically costs 8,000 to 15,000 euros before subsidies.",
    "heat pump subsidies": "Many European countries subsidise heat pumps, often covering 30% to 70% of the cost.",
    "gas boiler efficiency": "A modern condensing gas boiler converts about 90% to 95% of the gas energy into heat.",
    "gas boiler emissions": "Burning natural gas emits about 0.2 kg of CO2 per kWh of heat.",
    "solar panel lifetime": "Solar panels usually come with 25-year performance warranties and degrade about 0.5% per year.",
}


def search_facts(query: str, limit: int = 3) -> list[str]:
    """Return facts whose topic shares the most words with the query."""
    words = set(query.lower().split())
    scored = sorted(((len(words & set(topic.split())), fact) for topic, fact in FACTS.items()), reverse=True)
    return [fact for score, fact in scored[:limit] if score > 0]
