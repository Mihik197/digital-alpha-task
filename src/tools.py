import os
import random
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import requests
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun


@tool
def get_weather_forecast(city_name: str, days_from_now: int = 5, start_date: Optional[str] = None) -> Dict[str, Any]:
    """
    Generates mock weather forecast for the specified city.
    Creates realistic weather data with semi-random variations.
    
    Args:
        city_name: Name of the city to get weather for
        days_from_now: Number of days to forecast from today (default: 5)
        start_date: Optional start date in YYYY-MM-DD format (default: today)
        
    Returns:
        Dictionary with:
        - current: {temp, condition, humidity}
        - forecast: List[{date, temp_high, temp_low, condition}]
    """
    today = datetime.now().date()
    if start_date:
        try:
            start = datetime.strptime(start_date, "%Y-%m-%d").date()
        except ValueError:
            start = today
    else:
        start = today
    
    city_hash = hash(city_name.lower()) % 30
    base_temp = 10 + city_hash  # range: 10-40°C
    
    current_temp = round(base_temp + random.uniform(-3, 3), 1)
    conditions = ["Clear", "Clear", "Clouds", "Clouds", "Rain", "Partly Cloudy", "Sunny"]
    current_condition = random.choice(conditions)
    current_humidity = random.randint(40, 80)
    
    current_weather = {
        "temp": current_temp,
        "condition": current_condition,
        "humidity": current_humidity
    }
    
    forecast = []
    for i in range(days_from_now):
        target_date = start + timedelta(days=i)
        date_str = target_date.strftime("%Y-%m-%d")
        
        day_variation = random.uniform(-5, 5)
        temp_high = round(base_temp + abs(day_variation) + random.uniform(2, 6), 1)
        temp_low = round(base_temp - abs(day_variation) - random.uniform(0, 3), 1)
        
        condition = random.choice(conditions)
        
        forecast.append({
            "date": date_str,
            "temp_high": temp_high,
            "temp_low": temp_low,
            "condition": condition
        })
    
    return {
        "current": current_weather,
        "forecast": forecast
    }


@tool
def search_city_images(city_name: str, count: int = 5) -> List[str]:
    """
    Fetches high-quality image URLs for the specified city from Unsplash.
    
    Args:
        city_name: Name of the city to search images for
        count: Number of images to return (default: 5)
        
    Returns:
        List of image URLs
    """
    access_key = os.getenv("UNSPLASH_ACCESS_KEY")
    
    if not access_key:
        raise EnvironmentError(
            "UNSPLASH_ACCESS_KEY is not set. "
        )
    
    try:
        url = "https://api.unsplash.com/search/photos"
        headers = {"Authorization": f"Client-ID {access_key}"}
        params = {
            "query": f"{city_name} city landmarks",
            "per_page": count,
            "orientation": "landscape"
        }
        
        response = requests.get(url, headers=headers, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        image_urls = [
            photo["urls"]["regular"] 
            for photo in data.get("results", [])
        ]
        
        if not image_urls:
            params["query"] = city_name
            response = requests.get(url, headers=headers, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            image_urls = [
                photo["urls"]["regular"] 
                for photo in data.get("results", [])
            ]
        
        return image_urls[:count]
        
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Failed to fetch images for {city_name}: {str(e)}")
    except (KeyError, ValueError) as e:
        raise RuntimeError(f"Failed to parse image data: {str(e)}")


@tool
def search_web_for_city(city_name: str) -> str:
    """
    Searches the web for information about the specified city using DuckDuckGo.
    
    Args:
        city_name: Name of the city to search for
        
    Returns:
        String containing search results with city information
    """
    try:
        search = DuckDuckGoSearchRun()
        query = f"{city_name} city information landmarks history culture tourism"
        results = search.run(query)
        return results
        
    except Exception as e:
        raise RuntimeError(f"Failed to search web for {city_name}: {str(e)}")
