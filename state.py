from typing import TypedDict, List
from langchain_core.documents import Document

class State(TypedDict):
    consulta: str
    chunks: List[Document] 
    contador: int
    respuesta: str
    resultado_generacion: str
    temporadas: List[str]
