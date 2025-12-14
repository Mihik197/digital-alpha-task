from json import load
from typing import Dict, List
from pathlib import Path
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pydantic import BaseModel, Field
from src.city_data import city_data
from src.state import AgentState
from src.prompts import (
    get_city_identification_prompt, 
    get_city_synthesis_prompt
)
from src.tools import get_weather_forecast, search_city_images
from dotenv import load_dotenv

load_dotenv()

PERSIST_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "travel_cities"


class CityIdentification(BaseModel):
    is_known_city: bool = Field(description="True if city is in our database")
    city_name: str = Field(description="Corrected/standardized city name")


def identify_city_node(state: AgentState) -> Dict:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=0.1
    )
    structured_llm = llm.with_structured_output(CityIdentification)
    
    known_cities = list(city_data.keys())
    
    prompt = get_city_identification_prompt(known_cities, state['user_query'])
    
    result = structured_llm.invoke(prompt)
    
    return {
        "city_name": result.city_name,
        "is_in_database": result.is_known_city,
        "messages": [SystemMessage(content=f"Identified city: {result.city_name}")]
    }


def rag_retrieval_node(state: AgentState) -> Dict:
    city_name = state["city_name"]
    
    embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=str(PERSIST_DIR)
    )
    
    results = vectorstore.similarity_search(
        query=city_name,
        k=1,
    )
        
    city_summary = results[0].page_content if results else "No information found."
    
    return {
        "city_summary": city_summary,
        "context_source": "rag",
        "messages": [SystemMessage(content=f"Retrieved from RAG: {len(city_summary)} chars")]
    }


def web_search_node(state: AgentState) -> Dict:
    city_name = state["city_name"]
    
    search = DuckDuckGoSearchRun()
    query = f"{city_name} city information landmarks culture history"
    
    try:
        raw_results = search.run(query)
    except Exception as e:
        raw_results = f"Could not fetch web results: {str(e)}"
    
    return {
        "city_summary": raw_results,
        "context_source": "web",
        "messages": [SystemMessage(content=f"Fetched web search results")]
    }


def synthesize_city_node(state: AgentState) -> Dict:
    city_name = state["city_name"]
    raw_city_data = state["city_summary"]
    source = state["context_source"]
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=0.3
    )
    
    prompt = get_city_synthesis_prompt(city_name, raw_city_data)
    
    synthesized_summary = llm.invoke(prompt).content
    
    return {
        "synthesized_city_summary": synthesized_summary,
        "messages": [SystemMessage(content=f"Synthesized city data from {source}")]
    }


def fetch_weather_node(state: AgentState) -> Dict:
    city_name = state["city_name"]
    
    weather_result = get_weather_forecast.invoke({"city_name": city_name})
    
    return {
        "weather_data": weather_result,
        "messages": [SystemMessage(content=f"Fetched weather for {city_name}")]
    }


def fetch_images_node(state: AgentState) -> Dict:
    city_name = state["city_name"]
    
    image_urls = search_city_images.invoke({"city_name": city_name, "count": 5})
    
    return {
        "image_urls": image_urls,
        "messages": [SystemMessage(content=f"Fetched {len(image_urls)} images")]
    }


def generate_final_response_node(state: AgentState) -> Dict:
    final_response = {
        "city_summary": state['synthesized_city_summary'],
        "weather_forecast": state['weather_data'].get('forecast', []),
        "image_urls": state['image_urls']
    }
    
    return {
        "final_response": final_response,
        "messages": [AIMessage(content="Final response generated")]
    }


def handle_followup_query_node(state: AgentState) -> Dict:
    followup_query = state.get('user_query', '')
    city_name = state.get('city_name', '')
    city_summary = state.get('synthesized_city_summary', '')
    weather_data = state.get('weather_data', {})
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=0.7
    )
    
    system_msg = SystemMessage(content=f"""You are a helpful travel assistant. You previously provided information about {city_name}.

Available context:
- City: {city_name}
- City Summary: {city_summary}
- Current Weather: {weather_data.get('current', {})}
- Weather Forecast: {weather_data.get('forecast', [])}

Use this context to answer the user's follow-up question naturally and helpfully.""")
    
    existing_messages = state.get('messages', [])
    
    user_msg = HumanMessage(content=followup_query)
    
    messages_to_send = [system_msg] + existing_messages + [user_msg]
    
    response = llm.invoke(messages_to_send)
    
    return {
        "followup_response": response.content,
        "is_followup_query": False,
        "messages": [user_msg, AIMessage(content=response.content)]
    }
