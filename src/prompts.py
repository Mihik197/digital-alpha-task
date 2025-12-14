from typing import List


def get_city_identification_prompt(known_cities: List[str], user_query: str) -> str:
    return f"""You are a city identification assistant. 

Known cities in database: {', '.join(known_cities)}

User query: "{user_query}"

Determine:
1. Is the user asking about one of the known cities? (handle misspellings, variations)
2. What is the correct, standardized city name?

Examples:
- "tell me about kyoto" -> is_known_city=False, city_name="Kyoto"
- "what about tokoyo" -> is_known_city=True, city_name="Tokyo" (corrected spelling)
- "paris france" -> is_known_city=True, city_name="Paris"
- "new yourk" -> is_known_city=True, city_name="New York" (corrected spelling)
"""


def get_city_synthesis_prompt(city_name: str, raw_city_data: str) -> str:
    return f"""You are a travel information synthesizer.

City: {city_name}

Raw city information:
{raw_city_data}

Create a comprehensive, engaging summary about this city. Include:
- Key landmarks and attractions
- Historical significance
- Cultural highlights
- Geography and climate
- Interesting facts

Make it informative and similar in style to a travel guide entry (2-3 paragraphs). It should not be more than 500 words."""
