from RAG_graph import compiled_graph
from state import State

estado_inicial = {
    "consulta": "¿Qué diferencias hay en la regla del fuera de juego entre el reglamento de 2010/11  y el de 2026/27?",
    "chunks": [],
    "contador": 0,
    "respuesta": "",
    "resultado_generacion": "",
    "temporadas": []
}

resultado = compiled_graph.invoke(estado_inicial)
print(resultado["respuesta"])