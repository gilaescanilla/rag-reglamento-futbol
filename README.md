# RAG agéntico sobre el Reglamento de Fútbol (IFAB Laws of the Game)

> 🚧 **Proyecto en desarrollo.** El pipeline funciona de extremo a extremo; la evaluación, la API y el despliegue están en la [hoja de ruta](#hoja-de-ruta).

Sistema de *Retrieval-Augmented Generation* que responde preguntas sobre las Reglas de Juego del fútbol en varias temporadas (2010/11 → 2026/27), citando documento y página. Por ejemplo, permite **comparar cómo ha cambiado una regla entre temporadas**:

> *"¿Qué diferencias hay en la regla del fuera de juego entre el reglamento de 2010/11 y el de 2026/27?"*

## El problema

El reglamento cambia cada temporada y son PDFs largos (100+ páginas, en inglés). Un LLM sin contexto mezcla versiones o se inventa detalles. Este proyecto:

1. Fundamenta las respuestas en el texto oficial (RAG) y cita `[documento, página]`.
2. Detecta la temporada que menciona la pregunta y **filtra la búsqueda a ese reglamento**, para no mezclar versiones.
3. Se autocorrige: filtra los fragmentos irrelevantes, detecta alucinaciones y reformula la pregunta si no encuentra nada.

## Arquitectura

Hay dos versiones: un RAG lineal de referencia ([RAG_lineal.py](RAG_lineal.py)) y un RAG agéntico con LangGraph ([RAG_graph.py](RAG_graph.py)), que es el principal.

### Ingesta ([ingesta.py](ingesta.py))

```mermaid
flowchart LR
    A[PDFs IFAB<br/>6 temporadas] -->|PyPDFDirectoryLoader| B[Páginas<br/>+ metadata source/page]
    B -->|RecursiveCharacterTextSplitter<br/>800 chars, overlap 150| C[Chunks]
    C -->|text-embedding-3-small| D[(ChromaDB<br/>persistente)]
```

### Consulta: grafo de LangGraph ([RAG_graph.py](RAG_graph.py), [nodes.py](nodes.py))

```mermaid
flowchart TD
    S([START]) --> R[retrieve<br/>detecta temporada por regex<br/>→ filtro por documento, k=10/temporada<br/>o búsqueda global, k=20]
    R --> T[top_chunks<br/>GPT-4o juzga la relevancia de cada chunk]
    T -->|hay chunks relevantes| G[generate<br/>GPT-4o-mini, temperature=0<br/>contexto con citas]
    T -->|0 chunks| W[rewrite_questions<br/>reformula en términos del reglamento<br/>y la traduce al inglés]
    W --> R
    G --> J{grade_generation}
    J -->|¿fundamentada en el contexto?<br/>No → alucinación| G
    J -->|¿responde a la pregunta?<br/>No| W
    J -->|OK| E([END])
    T -.->|límite de intentos| G
    J -.->|límite de intentos| E
```

| Componente | Elección |
|---|---|
| Orquestación | LangGraph (`StateGraph`) + LangChain |
| LLMs | `gpt-4o` (juez/evaluador), `gpt-4o-mini` (generación y reescritura) |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector store | ChromaDB (local, persistente) |
| Salida estructurada | Pydantic + `with_structured_output` en los evaluadores |

## Decisiones de diseño y trade-offs

- **Chunks de 800 caracteres con overlap de 150 (~19 %).** Una regla suele ocupar uno o pocos párrafos: con 800 caracteres cabe una subsección completa sin diluir el embedding. El overlap evita cortar una frase entre dos chunks. *Trade-off:* no respeta la estructura del documento (Regla 11, apartado 2…); un chunking por secciones sería más preciso.
- **Filtrado por metadatos según la temporada.** Si la pregunta menciona un año, busca solo en ese PDF (k=10 por temporada). Así, en las preguntas comparativas cada temporada recibe sus propios chunks y una no "tapa" a la otra en el top-k. *Trade-off:* la detección por regex es frágil ("el reglamento actual" no se detecta).
- **Recall amplio + filtro con LLM** (k=20 → juez de relevancia). Se recupera mucho y se filtra con un LLM, una especie de *reranking* por clasificación binaria. *Trade-off:* hay una llamada a GPT-4o por chunk, lo que encarece la consulta y la hace lenta.
- **Modelo fuerte para juzgar y modelo barato para generar.** La calidad de las decisiones de control (relevancia, alucinación) es la que más pesa. *Trade-off:* coste.
- **Reescritura de la consulta al inglés.** Los documentos están en inglés y las preguntas en español. Reformular en la terminología del reglamento mejora la similitud semántica cuando la primera búsqueda falla.
- **Bucles acotados** (`max_intentos_rewrite = 3`) para evitar ciclos infinitos y costes sin control.

## Cómo ejecutarlo

Requisitos: Python 3.14 y una clave de API de OpenAI.

```bash
git clone https://github.com/<tu-usuario>/<repo>.git
cd <repo>

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# Clave de OpenAI como variable de entorno
# Windows (PowerShell):  $env:OPENAI_API_KEY="sk-..."
# Linux/Mac:             export OPENAI_API_KEY="sk-..."
```

1. **Descarga los reglamentos** (no se incluyen en el repo porque pesan ~140 MB) desde [theifab.com](https://www.theifab.com/documents/) y guárdalos en `reglamentos/` con estos nombres:
   `Laws of the Game 2010_11.pdf`, `Laws of the Game 2016_17.pdf`, `Laws of the Game 2022_23.pdf`, `Laws of the Game 2024_25.pdf`, `Laws of the Game 2025_26_single pages.pdf`, `Laws of the Game 2026_27_single pages.pdf`.
2. **Ajusta las rutas** en `ingesta.py`, `RAG_lineal.py` y `nodes.py` a tu carpeta (ver limitaciones).
3. **Crea la base vectorial:** `python ingesta.py`
4. **Lanza una consulta** (edita la pregunta en `main.py`): `python main.py`

## Estructura

```
├── ingesta.py       # Carga de PDFs, chunking, embeddings → Chroma
├── RAG_lineal.py    # RAG simple (retrieve → prompt → LLM) y prompt base
├── state.py         # Estado compartido del grafo (TypedDict)
├── nodes.py         # Nodos, evaluadores LLM, routers y filtrado por temporada
├── RAG_graph.py     # Definición y compilación del grafo LangGraph
├── main.py          # Punto de entrada con una consulta de ejemplo
└── requirements.txt
```

## Limitaciones conocidas

- **Rutas absolutas de Windows** en el código. La metadata `source` de Chroma guarda la ruta absoluta y el filtro por temporada depende de ella. Hay que pasar a rutas relativas y configuración por `.env`.
- **Sin evaluación cuantitativa** todavía: la calidad se ha comprobado a mano con preguntas de ejemplo.
- **`rewrite_questions` sobrescribe la consulta original** en el estado. Tras una reescritura, los evaluadores juzgan contra la pregunta reformulada y no contra la del usuario.
- **Un mismo contador** para reintentos de recuperación y de generación, por lo que el presupuesto de reintentos se comparte.
- **Coste/latencia:** el filtro de relevancia hace hasta 20 llamadas secuenciales a GPT-4o por consulta.
- Uso de `langchain_community.vectorstores.Chroma`, que está deprecado (hay que migrar a `langchain-chroma`).

## Hoja de ruta

- [ ] Rutas relativas y configuración con `.env` (`python-dotenv`).
- [ ] **Evaluación:** set de preguntas con su página o documento relevante → `recall@k` del retriever y *faithfulness* con LLM como juez.
- [ ] Separar `consulta_original` y `consulta_reescrita` en el estado, con contadores independientes.
- [ ] Paralelizar el juez de relevancia (`batch`) o sustituirlo por un *cross-encoder reranker*.
- [ ] Búsqueda híbrida (BM25 + densa) para términos exactos ("Law 11", "DOGSO").
- [ ] Chunking por estructura (Regla / apartado) como metadata.
- [ ] API con FastAPI (`/ingest`, `/query`) + Dockerfile.
- [ ] Observabilidad con LangSmith (trazas, coste y latencia por nodo).
