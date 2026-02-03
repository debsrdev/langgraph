import pickle
import random
from pathlib import Path
from typing import List, TypedDict

import faiss
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from pydantic import BaseModel

from constants import API_KEY, BASE_URL
from sample_embeddings import (
    add_embeddings,
    build_index,
    embed_texts,
    load_model,
    search,
)


def get_model() -> ChatOpenAI:
    custom_headers = {
        "origin": "research",
        "origin-detail": "Escuela2026",
        "provider": "AzureOpenAI",
    }
    return ChatOpenAI(
        api_key=API_KEY,
        model="gpt-4o-nextai",
        base_url=BASE_URL,
        default_headers=custom_headers,
        temperature=0,
    )


class LocalFAISSStore:
    def __init__(
        self,
        index: faiss.Index,
        documents: List[Document],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.index = index
        self.documents = documents
        self.model = load_model(model_name)

    def similarity_search(self, query: str, k: int = 6) -> List[Document]:
        query_vec = self.model.encode([query], convert_to_numpy=True)[0].tolist()
        _, idxs = search(self.index, query_vec, k=k)
        docs = []
        for idx in idxs:
            if 0 <= idx < len(self.documents):
                docs.append(self.documents[idx])
        return docs


def save_faiss_store(
    index: faiss.Index, documents: list[Document], folder: str
) -> None:
    """Guarda índice FAISS + documentos asociados en local"""
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path / "index.faiss"))
    with open(path / "documents.pkl", "wb") as f:
        pickle.dump(documents, f)


def load_faiss_store(folder: str) -> LocalFAISSStore:
    """Carga índice FAISS y documentos guardados en local."""
    path = Path(folder)
    index_path = path / "index.faiss"
    docs_path = path / "documents.pkl"
    if not index_path.exists() or not docs_path.exists():
        raise FileNotFoundError(
            f"No se encontró índice o documentos en {path}. Genera y guarda el índice primero."
        )
    index = faiss.read_index(str(index_path))
    with open(docs_path, "rb") as f:
        documents = pickle.load(f)
    return LocalFAISSStore(index=index, documents=documents)


def get_vectorstore() -> LocalFAISSStore:
    index_folder = "data/faiss_index"  # Esto hay que cambiarlo por donde hayamos guardado el índice
    return load_faiss_store(index_folder)

# 1. Define qué información viaja por el grafo
class RAGState(TypedDict):
    question: str  # pregunta del usuario
    retrieved: list[Document]  # documentos recuperados en retrieve
    kept: list[Document]  # documentos que el juez ha decidido quedarse
    reasons: list[str]  # razones por las cuales se ha quedado cada uno
    answer: str  # respuesta final del sintetizador


# Para usarlo con structured_output
class JudgeOutput(BaseModel):
    keep_indices: list[int]  # los índices de los fragmentos que nos quedamos
    reasons: list[str]

# 2. búsqueda semántica (RAG clásico->embedding-> busca en FAISS->devuelve documentos más parecidos)
def retrieve(state: RAGState) -> RAGState:
    vectorstore = get_vectorstore()
    docs = vectorstore.similarity_search(state["question"], k=6)
    return {**state, "retrieved": docs}

# 3. filtro inteligente (RAG con control)
def judge(state: RAGState) -> RAGState:
    structured_llm = get_model().with_structured_output(JudgeOutput)

    retrieved = state.get("retrieved", [])
    question = state["question"]

    # 1) Preparamos fragmentos legibles para el LLM
    chunks = []
    for i, doc in enumerate(retrieved):
        source = doc.metadata.get("source", "unknown")
        text = doc.page_content.strip().replace("\n", " ")
        chunks.append(f"[{i}] source={source} | text={text}")

    # Si no hay nada recuperado, cortamos pronto
    if not chunks:
        return {**state, "kept": [], "reasons": []}

    # 2) Prompt: decidir keep/discard + razones
    prompt = f"""
Eres un juez de relevancia para un sistema RAG.

PREGUNTA DEL USUARIO:
{question}

FRAGMENTOS RECUPERADOS (con índices):
{chr(10).join(chunks)}

TAREA:
- Devuelve los índices (keep_indices) de SOLO los fragmentos que contienen información útil para responder la pregunta.
- Devuelve reasons con la MISMA longitud que keep_indices:
  - Cada razón debe explicar por qué ese fragmento sirve para responder.
- Si ninguno sirve, devuelve keep_indices=[] y reasons=[].
- No inventes información fuera de los fragmentos.
""".strip()

    # 3) Llamamos al LLM con salida estructurada
    out: JudgeOutput = structured_llm.invoke(prompt)

    # 4) Nos quedamos con los docs válidos, controlando índices fuera de rango
    keep_indices = [i for i in out.keep_indices if 0 <= i < len(retrieved)]
    kept_docs = [retrieved[i] for i in keep_indices]

    # Si por lo que sea reasons no coincide, lo ajustamos de forma segura
    reasons = out.reasons[: len(kept_docs)]
    if len(reasons) < len(kept_docs):
        # completamos con una razón genérica si faltan
        reasons += ["Relevante para la pregunta."] * (len(kept_docs) - len(reasons))

    return {**state, "kept": kept_docs, "reasons": reasons}


# 4. lógica de decisión: el sistema sabe cuando no responder 
# (si no hay contexto no inventa, termina el flujo)
def route_next(state: RAGState) -> str:
    if not state.get("kept"):
        return END
    return "synthesize"

# 5. generación final controlada (el LLM solo redacta)
def synthesize(state: RAGState) -> RAGState:
    llm = get_model()
    question = state["question"]
    kept = state.get("kept", [])
    reasons = state.get("reasons", [])

    if not kept:
        return {**state, "answer": "No tengo información suficiente en el contexto recuperado para responder a esa pregunta."}

    context_lines = []
    for i, doc in enumerate(kept):
        source = doc.metadata.get("source", "unknown")
        text = doc.page_content.strip()
        why = reasons[i] if i < len(reasons) else ""
        context_lines.append(f"- ({source}) {text}\n  Motivo: {why}")

    prompt = f"""
Responde a la pregunta del usuario usando EXCLUSIVAMENTE el contexto proporcionado.
Si el contexto no contiene la respuesta, di explícitamente que no hay información suficiente.

PREGUNTA:
{question}

CONTEXTO ACEPTADO:
{chr(10).join(context_lines)}

RESPUESTA (en español, clara y directa):
""".strip()

    answer = llm.invoke(prompt).content
    return {**state, "answer": answer}


# construcción del grafo -> flujo:
# start -> retrieve -> judge -> END (si no hay contexto válido)
#                            -> synthesize -> END
def build_graph():
    checkpointer = MemorySaver()
    workflow = StateGraph(RAGState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("judge", judge)
    workflow.add_node("synthesize", synthesize)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "judge")
    workflow.add_conditional_edges(
        "judge", route_next, {"synthesize": "synthesize", END: END}
    )
    workflow.add_edge("synthesize", END)
    return workflow.compile(checkpointer=checkpointer)

# demo controlada para ver el flujo completo
if __name__ == "__main__":
    paragraphs = [
        "El curso de IA aplicada cubre desde fundamentos de NLP hasta despliegue de modelos en producción.",
        "Las devoluciones se aceptan dentro de los 30 días con el recibo original y el producto sin usar.",
        "Para mejorar el rendimiento, se recomienda activar el caché de embeddings y usar batch processing.",
        "La arquitectura cliente-servidor permite escalar horizontalmente añadiendo más instancias de aplicación.",
        "La política de vacaciones establece 22 días hábiles y requiere aprobación del mánager directo.",
        "El sistema de recomendaciones utiliza filtrado colaborativo y contenido para personalizar sugerencias.",
        "Los pagos en línea están protegidos con cifrado TLS y cumplen con la norma PCI DSS.",
        "Los experimentos A/B deben tener tamaño de muestra suficiente para obtener significancia estadística.",
    ]
    picked = random.sample(paragraphs, k=5)
    documents = [
        Document(page_content=p, metadata={"source": f"sample_{i}"})
        for i, p in enumerate(picked)
    ]

    embed_model = load_model()
    vectors = embed_texts(embed_model, [d.page_content for d in documents])
    dim = len(vectors[0])
    index = build_index(dim)
    add_embeddings(index, vectors)

    save_folder = "data/faiss_index"
    save_faiss_store(index, documents, save_folder)
    print(f"Índice FAISS guardado en {save_folder} con {len(documents)} documentos.")

    graph = build_graph()
    question = "¿Cuál es la política de devoluciones?"
    result = graph.invoke(
        {
            "question": question,
            "retrieved": [],
            "kept": [],
            "reasons": [],
            "answer": "",
        },
        config={"configurable": {"thread_id": "demo-thread"}},
    )
    print("\nRespuesta:", result["answer"])
    if not result["kept"]:
        print("No había fragmentos relevantes; se fue a END directamente.")
