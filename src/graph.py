import sys
from pathlib import Path
from typing import Literal
from langgraph.graph import StateGraph, START, END

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.state import AgentState
from src.nodes import (
    identify_city_node,
    rag_retrieval_node,
    synthesize_city_node,
    web_search_node,
    fetch_weather_node,
    fetch_images_node,
    generate_final_response_node,
    handle_followup_query_node
)


def route_to_source(state: AgentState) -> Literal["rag_retrieval", "web_search"]:
    if state["is_in_database"]:
        return "rag_retrieval"
    else:
        return "web_search"


def route_initial_entry(state: AgentState) -> Literal["identify_city", "handle_followup"]:
    if state.get("is_followup_query", False):
        return "handle_followup"
    else:
        return "identify_city"


def route_after_followup(state: AgentState) -> Literal["handle_followup", "end"]:
    if state.get("is_followup_query", False):
        return "handle_followup"
    else:
        return "end"


def build_graph():
    workflow = StateGraph(AgentState)
    
    workflow.add_node("identify_city", identify_city_node)
    workflow.add_node("rag_retrieval", rag_retrieval_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("synthesize_city", synthesize_city_node)
    workflow.add_node("fetch_weather", fetch_weather_node)
    workflow.add_node("fetch_images", fetch_images_node)
    workflow.add_node("generate_response", generate_final_response_node)
    workflow.add_node("handle_followup", handle_followup_query_node)
    
    # route from START based on whether it's a followup query
    workflow.add_conditional_edges(
        START,
        route_initial_entry,
        {
            "identify_city": "identify_city",
            "handle_followup": "handle_followup"
        }
    )
    
    # route to RAG or web based on city identification
    workflow.add_conditional_edges(
        "identify_city",
        route_to_source,
        {
            "rag_retrieval": "rag_retrieval",
            "web_search": "web_search"
        }
    )
    
    workflow.add_edge("rag_retrieval", "synthesize_city")
    workflow.add_edge("web_search", "synthesize_city")
    
    workflow.add_edge("synthesize_city", "fetch_weather")
    workflow.add_edge("synthesize_city", "fetch_images")
    
    workflow.add_edge("fetch_weather", "generate_response")
    workflow.add_edge("fetch_images", "generate_response")
    
    workflow.add_edge("generate_response", END)
    
    workflow.add_conditional_edges(
        "handle_followup",
        route_after_followup,
        {
            "handle_followup": "handle_followup",
            "end": END
        }
    )
    
    return workflow.compile()


graph = build_graph()


def save_graph_image():
    """
    Generate graph.png visualization for documentation.
    """
    from pathlib import Path
    
    graph_instance = build_graph()
    
    try:
        png_data = graph_instance.get_graph().draw_mermaid_png()
        output_path = Path(__file__).parent.parent / "graph.png"
        with open(output_path, "wb") as f:
            f.write(png_data)
        print(f"Graph visualization saved to {output_path}")
    except Exception as e:
        print(f"Could not generate PNG: {e}")
        print("Generating Mermaid syntax instead:")
        print(graph_instance.get_graph().draw_mermaid())


if __name__ == "__main__":
    save_graph_image()
