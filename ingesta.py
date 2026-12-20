from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader, PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

loader = PyPDFDirectoryLoader("C:\\Users\\gilae\\curso_langchain\\sistema_RAG\\reglamentos")
reglamentos = loader.load()

# Dividir los documentos en chunks con el splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 800,
    chunk_overlap = 150
)
reglamentos_split = text_splitter.split_documents(reglamentos)

# Guardar los fragmentos en la base de datos vectorial
Chroma.from_documents(
    reglamentos_split,
    embedding = OpenAIEmbeddings(model = 'text-embedding-3-small'),
    persist_directory = "C:\\Users\\gilae\\curso_langchain\\sistema_RAG\\chroma_db"
)

print(f"Base de datos creada con {len(reglamentos_split)} fragmentos.")
