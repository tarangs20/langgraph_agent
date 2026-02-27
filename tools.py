from langchain_community.tools import DuckDuckGoSearchRun
from langchain.tools import Tool
from huggingface_hub import list_models
import requests
import wikipedia
import os
from datetime import datetime

def get_weather_info(location: str) -> str:
    """
    Fetches current weather and next 5-hour forecast using WeatherAPI's forecast.json endpoint.
    """
    API_KEY =  os.getenv("weatherApi")
    if not API_KEY:
        return "Error: Weather API key not set in environment."

    base_url = "https://api.weatherapi.com/v1/forecast.json"
    #base_url = "https://api.weatherapi.com/v1/current.json"
    
  
    params = {
        "key": API_KEY,
        "q": location.strip(),
        "days": 1,
        "aqi": "no",
        "alerts": "no"
    }

    try:
        response = requests.get(base_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        # Current weather
        name = data["location"]["name"]
        country = data["location"]["country"]
        current = data["current"]
        temp_c = current["temp_c"]
        condition = current["condition"]["text"]
        last_updated = current["last_updated"]

        output = [f"Current weather in {name}, {country}: {condition}, {temp_c}°C"]
        
        # Forecast: next 5 hours
        now = datetime.strptime(last_updated, "%Y-%m-%d %H:%M")
        forecast_hours = data["forecast"]["forecastday"][0]["hour"]
        next_hours = [
            h for h in forecast_hours
            if datetime.strptime(h["time"], "%Y-%m-%d %H:%M") > now
        ][:5]

        if next_hours:
            output.append("Next 5-hour forecast:")
            for hour in next_hours:
                time = hour["time"][-5:]  # Extract "HH:MM"
                temp = hour["temp_c"]
                cond = hour["condition"]["text"]
                output.append(f"{time}: {cond}, {temp}°C")
        else:
            output.append("No upcoming hourly forecast available today.")

        return "\n".join(output)

    except requests.exceptions.HTTPError as e:
        return f"API error: {e.response.json().get('error', {}).get('message', 'Unknown error')}"
    except Exception as e:
        return f"Error: {str(e)}"


# Initialize the tool
weather_info_tool = Tool(
    name="get_weather_info",
    func=get_weather_info,
    description="Fetches weather information for a given location and forcasts for the next 5 hour."
)

def get_hub_stats(author: str) -> str:
    """Fetches the most downloaded model from a specific author on the Hugging Face Hub."""
    try:
        # List models from the specified author, sorted by downloads
        models = list(list_models(author=author, sort="downloads", direction=-1, limit=1))

        if models:
            model = models[0]
            return f"The most downloaded model by {author} is {model.id} with {model.downloads:,} downloads."
        else:
            return f"No models found for author {author}."
    except Exception as e:
        return f"Error fetching models for {author}: {str(e)}"

# Initialize the tool
hub_stats_tool = Tool(
    name="get_hub_stats",
    func=get_hub_stats,
    description="Fetches the most downloaded model from a specific author on the Hugging Face Hub."
)

def get_wikipedia_summary(topic: str) -> str:
    """
    Fetches a short summary of the given topic from Wikipedia.
    """
    try:
        summary = wikipedia.summary(topic, sentences=3)
        return summary
    except wikipedia.exceptions.DisambiguationError as e:
        return f"Multiple results found: {e.options[:5]}"
    except wikipedia.exceptions.PageError:
        return "Page not found."
    except Exception as e:
        return f"Error: {str(e)}"
        
# Initialize the Wikipedia summary tool
wikipedia_summary_tool = Tool(
    name="get_wikipedia_summary",
    func=get_wikipedia_summary,
    description="Fetches a short summary of the given topic from Wikipedia."
)   
