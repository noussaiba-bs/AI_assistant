# Assistant IA multi-agents pour circulaires internes

Assistant RAG hybride qui répond aux questions du personnel à partir des
circulaires internes PDF. Chaque question est routée vers le département
pertinent (RH, Finance, IT/Sécurité, Juridique, Opérations, Trade & Commerce
International, BCT, Conformité ou Risque), puis enrichie par les recherches
Pinecone, Groq et, facultativement, Neo4j.

## Fonctionnalités

- Interface utilisateur Streamlit multi-utilisateur
- Routage automatique vers un département métier
- Recherche vectorielle Pinecone par namespace
- Génération avec les modèles Groq configurés
- Recherche optionnelle dans un graphe Neo4j
- Cache exact et cache sémantique
- Historique utilisateur local
- Authentification locale
- Configuration des secrets via `.env`

## Architecture

```text
Utilisateur
    |
    v
Streamlit
    |
    v
Orchestrateur -> Cache sémantique / cache exact
    |
    v
Router Agent -> Département approprié
    |
    +-> Pinecone (documents vectorisés)
    +-> Neo4j (relations, optionnel)
    |
    v
Groq -> Réponse avec sources
```

## Prérequis

- Python 3.11 ou 3.12 recommandé
- PowerShell sous Windows
- Clé API Groq
- Clé API Pinecone
- Instance Neo4j facultative
- Docker Desktop facultatif

## Installation locale

Créer et activer l'environnement virtuel :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Créer la configuration locale :

```powershell
Copy-Item .env.example .env
```

Puis renseigner les valeurs dans `.env` :

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=groq/compound
GROQ_ROUTER_MODEL=groq/compound

PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=circulaires-bft
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

EMBEDDING_MODEL_NAME=intfloat/multilingual-e5-base
DATASET_ROOT=./master_dataset
```

Pour Neo4j :

```dotenv
NEO4J_URI=neo4j+s://your-instance.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j
```

Neo4j est facultatif : l'application continue de démarrer et désactive les fonctions de graphe si aucune variable Neo4j n'est fournie.

## Lancer l'interface

```powershell
streamlit run streamlit_app.py
```

L'adresse locale affichée dans le terminal est généralement :

```text
http://localhost:8501
```

## Ingestion des circulaires

Placez les PDF dans `master_dataset/`, avec un sous-dossier par département :

```text
master_dataset/
├── RH/
├── Finance/
├── IT_Securite/
├── Juridique/
├── Operations/
├── Trade_Commerce_International/
├── BCT_Externe/
├── Conformite/
└── Risque/
```

Lancer l'ingestion :

```powershell
python -m ingestion.ingest
```

Limiter à certains départements :

```powershell
python -m ingestion.ingest --dept RH FIN
```

Recréer entièrement l'index :

```powershell
python -m ingestion.ingest --recreate
```

## Lancer avec Docker

Après avoir rempli `.env` et démarré Docker Desktop :

```powershell
docker compose up --build
```

Puis ouvrir :

```text
http://localhost:8501
```

Arrêter les conteneurs :

```powershell
docker compose down
```

## Tests rapides

Vérifier la syntaxe Python :

```powershell
python -m compileall -q .
```

Vérifier le chargement de la configuration :

```powershell
python -c "import config; print(config.GROQ_MODEL); print(config.PINECONE_INDEX_NAME)"
```

## Sécurité

- Ne jamais envoyer `.env`, les clés API ou les données locales sur GitHub.
- `.env`, `data/`, `master_dataset/` et `.venv/` sont exclus par `.gitignore`.
- Utilisez `.env.example` comme modèle sans ajouter de secret réel.
- Si une clé a déjà été affichée ou publiée, révoquez-la puis créez une nouvelle clé.
- Les données d'utilisateurs locales dans `data/` ne doivent pas être déployées telles quelles en production.

## Structure du projet

```text
AI_assistant/
├── agents/                 # Router et agents par département
├── ingestion/              # Chargement, découpage et indexation des PDF
├── data/                   # Données locales exclues de Git
├── master_dataset/         # PDF locaux exclus de Git
├── auth.py                 # Authentification locale
├── config.py               # Chargement de la configuration
├── graph_store.py          # Recherche Neo4j optionnelle
├── orchestrator.py          # Orchestration RAG et caches
├── streamlit_app.py        # Interface utilisateur
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── .gitignore
```

## Comment ça marche

1. **Ingestion (hors ligne)** : chaque PDF est découpé en chunks, transformé
  en vecteurs (embeddings multilingues), puis stocké dans Pinecone — un
  namespace par département dans un seul index. Les mêmes circulaires sont
  aussi indexées dans Neo4j sous forme de graphe (`Circular` reliée à
  `Department`).
2. **Question time** : le *router agent* (petit modèle Groq rapide) lit la
   question et détermine le département concerné. Le *department agent*
  correspondant récupère les chunks pertinents dans Pinecone et les
  circulaires liées dans Neo4j, puis génère une seule réponse complète avec
  un modèle Groq plus puissant, en citant les circulaires utilisées.

## 1. Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Remplissez `.env` :
- `GROQ_API_KEY` : https://console.groq.com/keys (gratuit, limites de débit généreuses)
- `PINECONE_API_KEY` : https://app.pinecone.io (le plan gratuit "Starter" suffit largement pour ce volume de documents)
- `NEO4J_URI` : URI de votre instance Neo4j, par exemple `neo4j+s://...databases.neo4j.io`
- `NEO4J_USERNAME` : généralement `neo4j`
- `NEO4J_PASSWORD` : mot de passe de votre instance Neo4j
- `NEO4J_DATABASE` : base cible, généralement `neo4j`

Placez le dossier `master_dataset/` (avec les 9 sous-dossiers de
département) à la racine du projet, ou ajustez `DATASET_ROOT` dans `.env`.

## 2. Ingestion des PDFs dans Pinecone

```bash
python -m ingestion.ingest              # tous les départements
python -m ingestion.ingest --dept RH FIN  # un sous-ensemble seulement
python -m ingestion.ingest --recreate    # repart de zéro (supprime l'index)
```

Ceci crée l'index Pinecone (dimension 768, cosine) s'il n'existe pas, puis
pour chaque département : charge les PDFs, découpe le texte (en respectant
les frontières d'articles autant que possible), calcule les embeddings, et
upsert dans le namespace du département.

Ré-ingérez un seul département avec `--dept CODE` quand ses circulaires sont
mises à jour — les autres namespaces ne sont pas touchés.

## 3. Tester en local

```bash
python cli.py
```

```
Question > Quel est le barème de l'indemnité kilométrique ?

[Département : Ressources Humaines]
L'indemnité kilométrique est fixée à 0,450 TND par kilomètre...

Sources :
  - Circulaire 2026-04 : Fixation du barème des indemnités de mission...
```

## 4. Exposer une API

```bash
uvicorn api:app --reload --port 8000
```

- `GET /departments` — liste des départements et de leur description
- `POST /ask` — `{"question": "...", "department": "RH"}` (le champ
  `department` est optionnel ; s'il est omis, le router agent décide).
  `user_id` est obligatoire pour isoler les conversations.
- `GET /users/{user_id}/history` — récupère uniquement l'historique de cet utilisateur.

Les routes `POST /ask` et `GET /users/{user_id}/history` nécessitent un header
`Authorization: Bearer <token>` obtenu avec `/auth/login`.

## 5. Interface Streamlit multi-utilisateur

Installez les dépendances puis lancez l'interface :

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Saisissez un identifiant stable, par exemple `alice` ou `bob`. Chaque
identifiant possède son propre historique dans `data/user_sessions.json`.
Une question envoyée avec `alice` est enregistrée sous `alice` et n'est pas
visible dans la session `bob`. Le `user_id` est également intégré à la clé du
cache exact privé. Le cache sémantique global, lui, compare les embeddings de
tous les utilisateurs avec `SEMANTIC_CACHE_THRESHOLD` (valeur par défaut :
`0.88`) et peut servir une réponse existante à un autre utilisateur.

## 5. Étapes suivantes (roadmap au-delà du scaffold)

| Étape | Ce qu'il faut ajouter | Pourquoi |
|---|---|---|
| Contrôle d'accès | Middleware d'auth (ex. JWT) + mapping utilisateur → départements autorisés | Une circulaire RH ne doit pas fuiter vers n'importe qui |
| Évaluation | Un petit jeu de questions/réponses de référence par département + script de scoring (exactitude, bon département choisi) | Détecter les régressions quand vous changez le chunking ou le modèle |
| Fallback multi-département | Si le router hésite entre 2 codes, interroger les deux agents et fusionner les réponses | Certaines questions touchent plusieurs départements (ex. Conformité + Juridique) |
| Historique de conversation | Passer les derniers tours de dialogue dans le prompt de chaque agent | Permettre des questions de suivi ("et pour l'étranger ?") |
| Ré-ingestion automatique | Watcher de dossier ou webhook qui relance `ingestion.ingest --dept X` quand une nouvelle circulaire est déposée | Éviter les ré-ingestions manuelles oubliées |
| Observabilité | Logger les questions, département choisi, docs récupérés, latence | Diagnostiquer les mauvaises réponses et mesurer l'usage |
| Déploiement | Conteneuriser l'API (Dockerfile), déployer sur un service comme Render/Fly.io/un VM interne | Passer du prototype local à un service accessible à l'ensemble du personnel |
| Frontend | Interface web simple (ex. Streamlit ou React) au-dessus de l'API `/ask` | Adoption par des utilisateurs non techniques |

## Structure du projet

```
rag_multiagent_bft/
├── config.py              # clés d'API, modèles, registre des 9 départements
├── graph_store.py         # indexation et recherche des relations Neo4j
├── ingestion/
│   ├── loader.py          # charge les PDFs + extrait métadonnées (n° circulaire, objet)
│   └── ingest.py          # découpe, embed, upsert Pinecone + Neo4j (CLI)
├── agents/
│   ├── base_agent.py      # DepartmentAgent : retriever + LLM Groq + citations
│   └── router_agent.py    # RouterAgent : classifie la question vers un département
├── orchestrator.py        # relie router + agents, gère le cas "département inconnu"
├── cli.py                 # boucle interactive pour tester en local
├── api.py                 # FastAPI: /ask, /departments
├── requirements.txt
└── .env.example
```

## Notes de conception

- **Un namespace Pinecone par département**, pas un index séparé : plus
  simple à gérer, et le plan gratuit Pinecone limite le nombre d'index mais
  pas le nombre de namespaces.
- **Deux modèles Groq différents** : un petit modèle rapide pour le
  routage (appelé sur chaque requête, donc la latence compte), un modèle
  plus puissant pour la génération de réponse (appelé une fois par requête,
  la qualité compte plus que la vitesse).
- **Embeddings locaux (sentence-transformers)** plutôt qu'une API payante :
  gratuit, pas de dépendance réseau supplémentaire pendant l'ingestion,
  et `intfloat/multilingual-e5-base` est fait pour le français.
- **Chaque agent refuse de répondre s'il ne trouve rien** dans ses
  circulaires (voir le prompt système dans `base_agent.py`) — critique pour
  un assistant qui répond sur des règles internes contraignantes (montants,
  délais).
