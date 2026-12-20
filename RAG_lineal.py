from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import Chroma

llm = ChatOpenAI(model = 'gpt-4o-mini', temperature = 0.2)

# Cargar la base de datos vectorial ya creada (ver crear_bd.py)
vectorstore = Chroma(
    persist_directory = "C:\\Users\\gilae\\curso_langchain\\sistema_RAG\\chroma_db",
    embedding_function = OpenAIEmbeddings(model = 'text-embedding-3-small')
)

prompt = ChatPromptTemplate.from_template("""
Responde a la pregunta únicamente con la información de el contexto recibido.
Si la pregunta no puede responderse con la información disponible, dime que no se encuentra dicha información en
el contexto.

Pregunta: {question}

Contexto: {context}

Respuesta: 
""")

def recupera_chunks(consulta:str, k:int, vectorstore):
    resultados = vectorstore.similarity_search(consulta,k = k)
    return resultados

def sistema_RAG_simple(pregunta: str, k: int = 5):
    chunks = recupera_chunks(pregunta, k = k, vectorstore=vectorstore)
    contexto = "\n\n".join([doc.page_content for doc in chunks])
    chain = prompt|llm
    respuesta = chain.invoke({"question": pregunta, "context": contexto})
    return respuesta.content


