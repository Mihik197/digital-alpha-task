from typing import TypedDict, List, Annotated, Optional
import operator
from pydantic import BaseModel

class WeatherData(BaseModel):
    current: dict
    forecast: List[dict]

class AgentState(TypedDict):
    user_query: str
    
    city_name: Optional[str]
    is_in_database: Optional[bool]
    
    city_summary: Optional[str]
    synthesized_city_summary: Optional[str]
    context_source: Optional[str]  # "rag" or "web"
    
    weather_data: Optional[dict]
    image_urls: Optional[List[str]]
    
    final_response: Optional[dict]
    
    is_followup_query: Optional[bool]
    followup_response: Optional[str]
    
    messages: Annotated[List[dict], operator.add]