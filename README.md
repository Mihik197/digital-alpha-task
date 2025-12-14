## Multi-Modal Travel Assistant

This repository hosts a LangGraph-powered travel assistant that combines vector database retrieval, web search, weather forecasting, and image galleries to provide detailed city information.

### Demo

![Application Interface](images/image0.png)
![City Query Results](images/image1.png)
![Weather and Data Visualization](images/image2.png)
![Image Gallery](images/image3.png)

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) for environment management and execution
- API Keys (see Configuration below)

Install all dependencies with:

```bash
uv sync
```

### Configuration

Create a `.env` file in the project root with your API keys:

```bash
cp .env.example .env
```

Required API keys:
- `GOOGLE_API_KEY` - Google AI Studio (for Gemini and embeddings)
- `UNSPLASH_ACCESS_KEY` - Unsplash (for city images)

### Seed the Vector Store

Initialize the vector database with curated city information:

```bash
uv run python seed_data.py
```

On success, you will see a confirmation that three documents (Paris, Tokyo, New York) were embedded and persisted under `./chroma_db`.

### Running the Application

Launch the Streamlit web interface:

```bash
uv run streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`.

### Architecture

The system uses LangGraph to orchestrate a multi-step workflow:

![LangGraph Architecture](graph.png)

1. **City Identification** - Validates and corrects city names using Gemini Flash Lite
2. **Smart Routing** - Routes to either vector database (for known cities) or web search (for unknown cities)
3. **Parallel Data Fetching** - Simultaneously fetches weather forecasts and images
4. **Response Generation** - Synthesizes all data into a structured response

### Features

- Hybrid information retrieval (vector database + web search)
- Curated image galleries from Unsplash
- Interactive weather charts
- Clean, responsive UI