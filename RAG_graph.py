from langgraph.graph import StateGraph, START, END
from nodes import *
from state import *

grafo = StateGraph(State)


grafo.add_node("retrieve", retrieve)
grafo.add_node("top_chunks", top_chunks)
grafo.add_node("rewrite_questions", rewrite_questions)
grafo.add_node("generate", generate)
grafo.add_node("grade_generation", grade_generation)

grafo.add_edge(START, "retrieve")
grafo.add_edge("retrieve", "top_chunks")
grafo.add_edge("rewrite_questions", "retrieve")
grafo.add_edge("generate", "grade_generation")

grafo.add_conditional_edges("top_chunks", router_top_chunks, {
    "generate": "generate",
    "rewrite_questions": "rewrite_questions",
    "END": END
})
grafo.add_conditional_edges("grade_generation", router_grade_generation, {
    "END": END,
    "generate": "generate",
    "rewrite_questions": "rewrite_questions"
})

compiled_graph = grafo.compile()