"""
One DepartmentAgent = one Pinecone namespace + one system prompt tuned
for that department's tone/scope. The router agent picks which
DepartmentAgent handles a given question; each one is otherwise fully
independent, which is what lets you tune, re-ingest, or even swap the
LLM for a single department without touching the others.
"""
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

import config
from graph_store import GraphStore

SYSTEM_TEMPLATE = """Tu es l'assistant interne du département {label_fr} de la \
Banque Financière de Tunisie. Tu réponds UNIQUEMENT à partir des extraits de \
circulaires internes fournis ci-dessous. Si la réponse ne s'y trouve pas, dis \
clairement que tu ne trouves pas l'information dans les circulaires disponibles \
et invite l'utilisateur à contacter le département {label_fr}. Ne jamais \
inventer de numéro de circulaire, de montant ou de date. Cite toujours la \
circulaire (numéro et objet) sur laquelle tu t'appuies.

Extraits de circulaires récupérés par recherche vectorielle (Pinecone) :
{context}

Relations et références récupérées dans le graphe de connaissances (Neo4j) :
{graph_context}
"""

USER_TEMPLATE = "Question : {question}"


@dataclass
class AgentAnswer:
    answer: str
    sources: list[dict]


def _format_docs(docs: list[Document]) -> str:
    blocks = []
    for doc in docs:
        header = f"[Circulaire {doc.metadata.get('circular_id', '?')} " \
                  f"- {doc.metadata.get('objet', 'sans objet')}]"
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def _format_graph(results: list[dict]) -> str:
    if not results:
        return "Aucune relation complémentaire trouvée dans le graphe."
    return "\n".join(
        f"- Circulaire {item.get('circular_id', '?')} : "
        f"{item.get('objet') or 'objet non renseigné'} "
        f"(source : {item.get('source_file') or 'inconnue'})\n"
        f"{item.get('content') or 'Contenu non disponible.'}"
        for item in results
    )


def _docs_to_sources(docs: list[Document], graph_results: list[dict]) -> list[dict]:
    seen = set()
    sources = []
    for doc in docs:
        key = doc.metadata.get("circular_id")
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "circular_id": doc.metadata.get("circular_id"),
                "objet": doc.metadata.get("objet"),
                "source_file": doc.metadata.get("source_file"),
            }
        )
    for item in graph_results:
        key = item.get("circular_id")
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "circular_id": key,
                "objet": item.get("objet"),
                "source_file": item.get("source_file"),
            }
        )
    return sources


def _clean_answer(text: str) -> str:
    """Remove model reasoning blocks from the user-facing answer."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.replace("<think>", "").strip()


def _format_groq_failure(exc: Exception, model_name: str) -> str:
    message = str(exc).lower()
    if "429" in str(exc) or "rate limit" in message or "satur" in message:
        return (
            f"Le service Groq est temporairement saturé ou en quota pour le modèle '{model_name}'. "
            "Merci de patienter quelques secondes, de reformuler la question, ou de vérifier la clé/plan Groq."
        )
    if "model" in message and ("not found" in message or "invalid" in message or "unsupported" in message):
        return (
            f"Le modèle Groq '{model_name}' est invalide ou non disponible pour ce compte. "
            "Vérifie la valeur dans le fichier .env et utilise un modèle Groq compatible."
        )
    return (
        f"Erreur lors de l'appel au modèle Groq '{model_name}'. "
        f"Détail technique : {exc}"
    )


class DepartmentAgent:
    def __init__(
        self,
        department: config.Department,
        embeddings: HuggingFaceEmbeddings,
        graph: GraphStore,
    ):
        self.department = department
        self.graph = graph
        print(f"[DEBUG][agent:{department.code}] initializing Pinecone vectorstore...")
        self.vectorstore = PineconeVectorStore.from_existing_index(
            index_name=config.PINECONE_INDEX_NAME,
            embedding=embeddings,
            namespace=department.code,
        )
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": config.TOP_K}
        )
        self.llm = ChatGroq(model=config.GROQ_MODEL, api_key=config.GROQ_API_KEY, temperature=0)

        prompt = ChatPromptTemplate.from_messages(
            [("system", SYSTEM_TEMPLATE), ("human", USER_TEMPLATE)]
        )
        self.chain = (
            {
                "context": lambda values: _format_docs(values["documents"]),
                "graph_context": lambda values: _format_graph(values["graph"]),
                "question": lambda values: values["question"],
                "label_fr": lambda _: department.label_fr,
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )

    def answer(self, question: str) -> AgentAnswer:
        print(f"[DEBUG][agent:{self.department.code}] question: {question}")
        print(f"[DEBUG][agent:{self.department.code}] retrieving vector docs...")
        docs = self.retriever.invoke(question)
        print(f"[DEBUG][agent:{self.department.code}] vector docs found: {len(docs)}")

        print(f"[DEBUG][agent:{self.department.code}] searching graph context...")
        graph_results = self.graph.search(question, self.department.code)
        print(f"[DEBUG][agent:{self.department.code}] graph results: {len(graph_results)}")

        try:
            print(f"[DEBUG][agent:{self.department.code}] calling Groq LLM using model={config.GROQ_MODEL}...")
            raw = self.chain.invoke(
                {"question": question, "documents": docs, "graph": graph_results}
            )
            text = _clean_answer(raw)
            print(f"[DEBUG][agent:{self.department.code}] LLM answer length: {len(text)}")
        except Exception as exc:
            print(f"[ERROR][agent:{self.department.code}] Groq answer generation failed with model={config.GROQ_MODEL}: {exc}")
            import traceback
            traceback.print_exc()
            text = _format_groq_failure(exc, config.GROQ_MODEL)

        return AgentAnswer(
            answer=text,
            sources=_docs_to_sources(docs, graph_results),
        )
