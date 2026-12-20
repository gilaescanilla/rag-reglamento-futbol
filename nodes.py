from RAG_lineal import recupera_chunks, prompt
from state import *
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from pydantic import BaseModel, Field 
from langchain_core.prompts import ChatPromptTemplate
import os
import re



class GradeDocuments(BaseModel):
    razonamiento: str= Field(description = "Justificación en una frase")
    relevante: bool= Field(description = "True si el documento contiene información útil para responder a la pregunta") 

class GradeGroundeness(BaseModel):
    razonamiento: str = Field(description = "Justificación en una frase")
    fundamentado: bool = Field(description = "True si la respuesta está fundamentada por el contexto")

class GradeRelevance(BaseModel):
    razonamiento: str = Field(description = "Justificación en una frase")
    respuesta_correcta: bool = Field(description = "True si la respuesta responde de forma correcta a la pregunta")



llm = ChatOpenAI(model='gpt-4o', temperature = 0)  
llm_generate = ChatOpenAI(model='gpt-4o-mini', temperature = 0)
llm_rewrite = ChatOpenAI(model = 'gpt-4o-mini', temperature = 0)
judge = llm.with_structured_output(GradeDocuments) 
llm_groundeness = llm.with_structured_output(GradeGroundeness)
llm_adequate = llm.with_structured_output(GradeRelevance)


prompt_judge = ChatPromptTemplate.from_messages([
    ("system", "Eres un evaluador experto. Tu tarea es decidir si un fragmento de documento tiene información útil para responder a la pregunta. "
    "Considera el fragmento relevante si aporta cualquier información parcial o relacionada con el tema de la pregunta, aunque no la responda de forma completa."),
    ("human", "Pregunta: {consulta}\n\nFragmento: {chunk}\n\n¿Es este fragmento relevante para responder la pregunta?")
])

prompt_rewrite = ChatPromptTemplate.from_template("""
Eres un experto en el reglamento arbitral de la FIFA.
Reformula esta pregunta en términos deportivos más cercanos al reglamento arbitral.
Además, debes de reformular la pregunta traducida al INGLÉS.

Pregunta {consulta}
""")

prompt_grade = ChatPromptTemplate.from_template("""
Eres un evaluador de respuestas a una pregunta. Debes de comprobar si la respuesta a la pregunta está fundamentada en el siguiente contexto
y no es una alucinación.

Pregunta {consulta}

Contexto {contexto}

Respuesta {respuesta}
""")

prompt_respond = ChatPromptTemplate.from_template("""
Eres un evaluador de resupuestas a una pregunta. Debes de verificar que la respuesta responda correctamente a la pregunta.

Pregunta {consulta}

Respuesta {respuesta}
""")

chain = prompt_judge|judge
chain_rewriter = prompt_rewrite|llm_rewrite
chain_generate = prompt|llm_generate
chain_groundeness = prompt_grade|llm_groundeness
chain_adequate = prompt_respond|llm_adequate

# ---------------- CARGAR BASE DE DATOS

vectorstore = Chroma(
    persist_directory = "C:\\Users\\gilae\\curso_langchain\\sistema_RAG\\chroma_db",
    embedding_function = OpenAIEmbeddings(model = 'text-embedding-3-small')
)

# ----------------- FUNCIONES, OBJETOS AUXILIARES -----------------
def formatear_chunks(doc):
    nombre_archivo = os.path.basename(doc.metadata["source"])
    pagina = doc.metadata.get("page_label")
    string = f"[{nombre_archivo}, pág. {pagina}]\n{doc.page_content}"
    return(string)

TEMPORADAS_DISPONIBLES = {
    "2010/2011": "Laws of the Game 2010_11.pdf",
    "2016/2017": "Laws of the Game 2016_17.pdf",
    "2022/2023": "Laws of the Game 2022_23.pdf",
    "2024/2025": "Laws of the Game 2024_25.pdf",
    "2025/2026": "Laws of the Game 2025_26_single pages.pdf",
    "2026/2027": "Laws of the Game 2026_27_single pages.pdf"

}

CARPETA_REGLAMENTOS = "C:\\Users\\gilae\\curso_langchain\\sistema_RAG\\reglamentos"


def detectar_temporadas(consulta):
    agnos_encontrados = re.findall(r"20\d{2}", consulta)
    temporadas = []
    for agno in dict.fromkeys(agnos_encontrados):
        for temporada in TEMPORADAS_DISPONIBLES:
            if temporada.startswith(agno):
                temporadas.append(temporada)
    return temporadas

def recuperar_por_temporada(consulta, temporada, k=10):
    ruta = os.path.join(CARPETA_REGLAMENTOS, TEMPORADAS_DISPONIBLES[temporada])
    return vectorstore.similarity_search(consulta, k=k, filter={"source": ruta})

# ----------------- NODOS -----------------------


def retrieve(state:State):
    consulta = state["consulta"]
    temporadas = detectar_temporadas(consulta)
    if temporadas:
        chunks = []
        for temporada in temporadas:
            chunks += recuperar_por_temporada(consulta, temporada)
    else:
        chunks = recupera_chunks(consulta, k = 20, vectorstore=vectorstore)
    return({"chunks": chunks , "temporadas": temporadas, "contador": state["contador"] + 1})

def top_chunks(state:State):
    consulta = state['consulta']
    chunks = state['chunks']
    lista_chunks = []
    for chunk in chunks:
        resultado = chain.invoke({"consulta": consulta, "chunk": chunk.page_content})
        if resultado.relevante == True:
            lista_chunks.append(chunk)
    return {"chunks": lista_chunks}
        
def rewrite_questions(state:State):
    consulta = state['consulta']
    nueva_consulta = chain_rewriter.invoke({"consulta":consulta}).content
    return {"consulta": nueva_consulta}

def generate(state:State):
    consulta = state['consulta']
    chunks = state['chunks']
    contexto = "\n\n".join([formatear_chunks(doc) for doc in chunks])
    respuesta = chain_generate.invoke({"question": consulta, "context": contexto}).content
    return{"respuesta": respuesta, "contador": state["contador"] + 1}


def grade_generation(state:State):
    consulta = state['consulta']
    chunks = state['chunks']
    respuesta = state['respuesta']
    contexto = "\n\n".join([formatear_chunks(doc) for doc in chunks])
    resultado_groundeness = chain_groundeness.invoke({"consulta": consulta, "contexto": contexto, "respuesta": respuesta})
    if resultado_groundeness.fundamentado == False:
        print('La respuesta es una alucinación. No se encuentra en los documentos.')
        return{"resultado_generacion": "Alucinación"}
    else:
        resultado_adequate = chain_adequate.invoke({"consulta": consulta, "respuesta": respuesta})
        if resultado_adequate.respuesta_correcta == True:
            print('La respuesta responde correctamente a la pregunta.')
            return {"resultado_generacion": "OK"}
        else:
            print('La respuesta no responde a la pregunta.')
            return{"resultado_generacion": "No relevante"}


# ---------------- ROUTERS ------------------------
# Funciones para definir que arista coger 

max_intentos_rewrite = 3

def router_top_chunks(state:State):
    chunks = state['chunks']
    contador = state['contador']
    if contador >= max_intentos_rewrite:
        return "generate"
    if len(chunks) > 0:
        return "generate"
    else:
        return "rewrite_questions"

def router_grade_generation(state:State):
    resultado_generacion = state['resultado_generacion']
    contador = state['contador']
    if resultado_generacion == "OK":
        return "END"
    if contador >= max_intentos_rewrite:
        return "END"
    if resultado_generacion == "Alucinación":
        return "generate"
    else:
        return "rewrite_questions"


