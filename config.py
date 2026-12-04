import os
from dataclasses import dataclass
from dotenv import load_dotenv
load_dotenv()

# Provider settings
# Keep API keys in .env only; do not commit secrets to source code.

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("Missing GROQ_API_KEY in .env")

# langchain_groq expects the model id without the provider prefix (for example: compound, llama-3.1-8b-instant).
# If the .env value is written as groq/compound, normalize it here so the app still works.
GROQ_MODEL = (os.environ.get("GROQ_MODEL") or "compound").removeprefix("groq/")
GROQ_ROUTER_MODEL = (os.environ.get("GROQ_ROUTER_MODEL") or GROQ_MODEL).removeprefix("groq/")

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
if not PINECONE_API_KEY:
    raise RuntimeError("Missing PINECONE_API_KEY in .env")

PINECONE_INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "circulaires-bft")
PINECONE_CLOUD = os.environ.get("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.environ.get("PINECONE_REGION", "us-east-1")

# Graph retrieval (Neo4j)
# Keep optional: the app should still start if Neo4j is not configured yet.
NEO4J_URI = os.environ.get("NEO4J_URI")
NEO4J_USERNAME = os.environ.get("NEO4J_USERNAME")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")
GRAPH_TOP_K = int(os.environ.get("GRAPH_TOP_K", "5"))
GRAPH_MIN_SCORE = float(os.environ.get("GRAPH_MIN_SCORE", "0.1"))

# locally via sentence-transformers (no extra API key/cost).
EMBEDDING_MODEL_NAME = os.environ.get(
    "EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-base"
)
EMBEDDING_DIMENSION = 768

# Chunking 

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
CHUNK_SEPARATORS = ["\nArticle", "\n\n", "\n", ". ", " "]

#Retrieval 

TOP_K = 5
SEMANTIC_CACHE_THRESHOLD = float(os.environ.get("SEMANTIC_CACHE_THRESHOLD", "0.88"))
SEMANTIC_CACHE_SIZE = int(os.environ.get("SEMANTIC_CACHE_SIZE", "500"))
SEMANTIC_CACHE_TTL = int(os.environ.get("SEMANTIC_CACHE_TTL", "86400"))

#Dataset root 

DATASET_ROOT = os.environ.get("DATASET_ROOT", "./master_dataset")


@dataclass(frozen=True)
class Department:
    folder: str      # subfolder name under DATASET_ROOT
    code: str        # short code used as the Pinecone namespace + filename prefix
    label_fr: str     # human label shown to users
    description: str  # used by the router agent to classify questions


DEPARTMENTS: list[Department] = [
    Department(
        folder="RH",
        code="RH",
        label_fr="Ressources Humaines",
        description=(
            "Personnel, contrats de travail, congés, indemnités de mission et "
            "de déplacement, recrutement, formation, discipline, avantages sociaux."
        ),
    ),
    Department(
        folder="Finance",
        code="FIN",
        label_fr="Finance",
        description=(
            "Comptabilité, budget, trésorerie, reporting financier, "
            "notes de frais, procédures de paiement interne."
        ),
    ),
    Department(
        folder="IT_Securite",
        code="DSI",
        label_fr="Direction des Systèmes d'Information / Sécurité",
        description=(
            "Sécurité informatique, accès systèmes, mots de passe, postes de "
            "travail, messagerie, politiques IT, cybersécurité, sauvegardes."
        ),
    ),
    Department(
        folder="Juridique",
        code="JUR",
        label_fr="Juridique",
        description=(
            "Contrats, contentieux, conformité légale, réglementation "
            "bancaire, avis juridiques internes."
        ),
    ),
    Department(
        folder="Operations",
        code="EXPL",
        label_fr="Exploitation / Opérations",
        description=(
            "Opérations bancaires courantes, procédures d'agence, traitement "
            "des opérations, back-office, exploitation quotidienne."
        ),
    ),
    Department(
        folder="Trade_Commerce_International",
        code="TCI",
        label_fr="Trade & Commerce International",
        description=(
            "Commerce international, crédits documentaires, garanties "
            "internationales, opérations de change, import-export."
        ),
    ),
    Department(
        folder="BCT_Externe",
        code="BCT",
        label_fr="Circulaires externes de la Banque Centrale de Tunisie",
        description=(
            "Circulaires et réglementations émises par la BCT (Banque "
            "Centrale de Tunisie) applicables à la banque."
        ),
    ),
    Department(
        folder="Conformite",
        code="CONF",
        label_fr="Conformité",
        description=(
            "Lutte anti-blanchiment (LAB/FT), conformité réglementaire, "
            "KYC, déontologie, sanctions internationales."
        ),
    ),
    Department(
        folder="Risque",
        code="RISK",
        label_fr="Gestion des Risques",
        description=(
            "Risque de crédit, risque de marché, risque opérationnel, "
            "limites d'exposition, stress tests, gestion des risques."
        ),
    ),
]

DEPARTMENTS_BY_CODE: dict[str, Department] = {d.code: d for d in DEPARTMENTS}
