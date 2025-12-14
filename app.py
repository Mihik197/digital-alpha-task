import streamlit as st
import plotly.graph_objects as go
from langchain_core.messages import HumanMessage
from src.graph import graph

st.set_page_config(
    page_title="Multi-Modal Travel Assistant",
    page_icon=":airplane:",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main {
        padding: 0rem 0.5rem;
    }
    .stTitle {
        font-size: 2rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 0.25rem;
    }
    .stMarkdown h2 {
        color: #374151;
        font-weight: 600;
        margin-top: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .stMarkdown h3 {
        color: #4b5563;
        font-weight: 600;
        margin-top: 0.5rem;
        margin-bottom: 0.25rem;
    }
    .city-header {
        font-size: 1.75rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 0.1rem;
    }
    .source-badge {
        display: inline-block;
        padding: 0.2rem 0.5rem;
        border-radius: 0.375rem;
        font-size: 0.8rem;
        font-weight: 500;
        margin-bottom: 0.5rem;
    }
    .badge-rag {
        background-color: #dbeafe;
        color: #1e40af;
    }
    .badge-web {
        background-color: #fef3c7;
        color: #92400e;
    }
    .weather-card {
        background-color: #f9fafb;
        padding: 0.75rem;
        border-radius: 0.5rem;
        border: 1px solid #e5e7eb;
    }
    .metric-container {
        background-color: white;
        padding: 0.5rem;
        border-radius: 0.375rem;
        border: 1px solid #e5e7eb;
        margin-bottom: 0.35rem;
    }
    .stImage {
        border-radius: 0.5rem;
        margin-bottom: 0.25rem;
    }
    </style>
    """, unsafe_allow_html=True)


def render_header():
    st.title("Multi-Modal Travel Assistant")
    st.markdown(
        "Discover travel information powered by AI, including city guides, real-time weather forecasts, and curated imagery."
    )


def render_sidebar():
    with st.sidebar:
        st.markdown("## About")
        st.markdown("""
        This intelligent travel assistant combines multiple data sources to provide city information:
        
        **Technology Stack:**
        - **LangGraph** - Workflow orchestration
        - **Gemini 2.5 Flash**
        - **ChromaDB** - Vector database
        - **DuckDuckGo** - Web search
        - **Unsplash** - Image gallery
        """)
        
        st.markdown("---")
        st.markdown("**How It Works:**")
        st.markdown("""
        1. Enter a city name
        2. The system identifies and validates the city
        3. Information is retrieved from vector database or web
        4. Weather and images are fetched in parallel
        5. Results are synthesized and presented
        """)


def render_travel_info_in_chat(result: dict):
    final_data = result.get("final_response")
    
    if not final_data:
        st.error("Unable to generate a response. Please try another city or try again later.")
        return
    
    city_name = result.get("city_name", "Unknown City")
    context_source = result.get("context_source", "unknown")
    data_source = "vector_database" if context_source == "rag" else "web_search"
    
    if data_source == "vector_database":
        badge_text = "📁 Database"
    else:
        badge_text = "🌐 Web Search"
    
    st.markdown(f"### {city_name}")
    st.caption(f"Source: {badge_text}")
    
    city_summary = final_data.get("city_summary", "")
    if city_summary:
        st.markdown(city_summary)
        st.markdown("---")
    
    weather_data = result.get("weather_data", {})
    if weather_data:
        current = weather_data.get("current", {})
        st.markdown("**Current Weather**")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Temperature", f"{current.get('temp', 'N/A')}°C")
        with col2:
            st.metric("Condition", current.get('condition', 'N/A'))
        with col3:
            st.metric("Humidity", f"{current.get('humidity', 'N/A')}%")
        
        forecast = weather_data.get("forecast", [])
        if forecast:
            st.markdown("**7-Day Forecast**")
            dates = [day['date'] for day in forecast]
            temp_highs = [day['temp_high'] for day in forecast]
            temp_lows = [day['temp_low'] for day in forecast]
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=dates, y=temp_highs, name='High',
                mode='lines+markers',
                line=dict(color='#ef4444', width=2),
                marker=dict(size=6)
            ))
            fig.add_trace(go.Scatter(
                x=dates, y=temp_lows, name='Low',
                mode='lines+markers',
                line=dict(color='#3b82f6', width=2),
                marker=dict(size=6)
            ))
            fig.update_layout(
                xaxis_title="Date",
                yaxis_title="Temperature (°C)",
                height=250,
                margin=dict(l=20, r=20, t=20, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig, use_container_width=True)
    
    image_urls = final_data.get("image_urls", [])
    if image_urls:
        st.markdown("**Gallery**")
        cols_per_row = 3
        for i in range(0, len(image_urls), cols_per_row):
            cols = st.columns(cols_per_row)
            for idx, col in enumerate(cols):
                img_idx = i + idx
                if img_idx < len(image_urls):
                    with col:
                        try:
                            st.image(image_urls[img_idx], use_container_width=True)
                        except Exception:
                            pass


def main():
    render_header()
    render_sidebar()
    
    if 'conversation_state' not in st.session_state:
        st.session_state.conversation_state = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'processing' not in st.session_state:
        st.session_state.processing = False
    
    st.markdown("---")
    
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant" and "result" in message:
                result = message["result"]
                followup_response = result.get("followup_response")
                
                if followup_response:
                    st.markdown(followup_response)
                else:
                    render_travel_info_in_chat(result)
            else:
                st.markdown(message["content"])
    
    if not st.session_state.chat_history:
        st.info("Ask me about any city to get started! I'll provide you with detailed information, weather forecasts, and beautiful images.")
    
    chat_prompt = st.chat_input("Ask about any city or travel detail...")
    
    if chat_prompt:
        query = chat_prompt.strip()
        if not query:
            st.warning("Please enter a city or travel question before sending.")
        else:
            st.session_state.chat_history.append({
                "role": "user",
                "content": query
            })
            
            if not st.session_state.processing:
                st.session_state.processing = True
                st.rerun()
    
    if st.session_state.processing:
        st.session_state.processing = False
        
        last_user_message = None
        for msg in reversed(st.session_state.chat_history):
            if msg["role"] == "user":
                last_user_message = msg["content"]
                break
        
        if last_user_message:
            with st.chat_message("assistant"):
                with st.spinner("Gathering information..."):
                    try:
                        if st.session_state.conversation_state:
                            followup_state = {
                                **st.session_state.conversation_state,
                                "user_query": last_user_message,
                                "is_followup_query": True
                            }
                            result = graph.invoke(followup_state)
                        else:
                            initial_state = {
                                "user_query": last_user_message,
                                "messages": [HumanMessage(content=last_user_message)],
                                "is_followup_query": False
                            }
                            result = graph.invoke(initial_state)
                        
                        st.session_state.conversation_state = result
                        
                        followup_response = result.get("followup_response")
                        
                        if followup_response:
                            st.markdown(followup_response)
                        else:
                            render_travel_info_in_chat(result)
                        
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "result": result
                        })
                    except Exception as e:
                        error_msg = f"I ran into an issue: {str(e)}"
                        st.error(error_msg)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": error_msg
                        })
                        with st.expander("View Error Details"):
                            st.exception(e)
            
            st.rerun()


if __name__ == "__main__":
    main()
