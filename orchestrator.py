from copy import deepcopy
from dataclasses import dataclass, field
import time
import hashlib
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from collections import OrderedDict
import concurrent.futures

from langchain_huggingface import HuggingFaceEmbeddings

import config
from agents.base_agent import AgentAnswer, DepartmentAgent
from agents.router_agent import RouterAgent
from graph_store import GraphStore
from semantic_cache import GlobalSemanticCache
from user_sessions import UserSessionStore


@dataclass
class OrchestratorAnswer:
    """Réponse structurée de l'orchestrateur."""
    department_code: str | None
    department_label: str | None
    answer: str
    sources: list[dict]
    cached: bool = False
    processing_time_ms: float = 0.0
    from_fallback: bool = False


@dataclass
class CacheStats:
    """Statistiques des différents caches."""
    # Cache des agents
    agent_hits: int = 0
    agent_misses: int = 0
    agent_invalidations: int = 0
    agents_in_cache: int = 0
    
    # Cache des réponses
    answer_hits: int = 0
    answer_misses: int = 0
    answer_expirations: int = 0
    answers_in_cache: int = 0
    
    # Global
    total_requests: int = 0
    avg_processing_time_ms: float = 0.0
    cache_enabled: bool = True
    
    @property
    def agent_hit_rate(self) -> float:
        total = self.agent_hits + self.agent_misses
        return self.agent_hits / total if total > 0 else 0.0
    
    @property
    def answer_hit_rate(self) -> float:
        total = self.answer_hits + self.answer_misses
        return self.answer_hits / total if total > 0 else 0.0


class LRUCache:
    """
    Cache LRU (Least Recently Used) pour les réponses.
    Élimine automatiquement les entrées les moins récemment utilisées.
    """
    def __init__(self, max_size: int = 1000, ttl: int = 3600):
        self.max_size = max_size
        self.ttl = ttl
        self._cache: OrderedDict = OrderedDict()
        self._timestamps: Dict[str, float] = {}
        self._hits = 0
        self._misses = 0
        self._expirations = 0
    
    def get(self, key: str) -> Optional[any]:
        """Récupère une valeur du cache."""
        if key not in self._cache:
            self._misses += 1
            return None
        
        # Vérifier l'expiration
        if time.time() - self._timestamps[key] > self.ttl:
            del self._cache[key]
            del self._timestamps[key]
            self._expirations += 1
            self._misses += 1
            return None
        
        # Mettre à jour la position (LRU)
        self._cache.move_to_end(key)
        self._hits += 1
        return self._cache[key]
    
    def put(self, key: str, value: any):
        """Ajoute une valeur au cache."""
        if key in self._cache:
            # Mettre à jour
            self._cache.move_to_end(key)
        else:
            # Gérer la taille maximale
            if len(self._cache) >= self.max_size:
                # Supprimer la plus ancienne (premier élément)
                oldest = next(iter(self._cache))
                del self._cache[oldest]
                del self._timestamps[oldest]
        
        self._cache[key] = value
        self._timestamps[key] = time.time()
    
    def clear(self):
        """Vide le cache."""
        self._cache.clear()
        self._timestamps.clear()
        self._hits = 0
        self._misses = 0
        self._expirations = 0
    
    def remove(self, key: str):
        """Supprime une clé spécifique."""
        if key in self._cache:
            del self._cache[key]
            del self._timestamps[key]
    
    @property
    def size(self) -> int:
        return len(self._cache)
    
    @property
    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "size": self.size,
            "hits": self._hits,
            "misses": self._misses,
            "expirations": self._expirations,
            "hit_rate": self._hits / total if total > 0 else 0.0
        }


class Orchestrator:
    """
    Orchestrateur principal avec optimisation du temps de réponse.
    Implémente un double cache : agents + réponses.
    """
    
    def __init__(
        self,
        cache_ttl: int = 3600,           # TTL des agents (secondes)
        answer_cache_ttl: int = 86400,    # TTL des réponses (24h)
        answer_cache_size: int = 500,     # Nombre max de réponses en cache
        enable_answer_cache: bool = True,
        enable_agent_cache: bool = True,
        parallel_fallback: bool = True
    ):

        # Initialisation légère: on ne charge pas les modèles lourds au démarrage
        print(" Initialisation de l'Orchestrator (mode léger)...")
        start_time = time.time()

        self.embeddings = None
        self.router = None
        self.graph = None
        self._runtime_ready = False
        self.sessions = UserSessionStore()

        # Configuration des caches
        self._enable_agent_cache = enable_agent_cache
        self._enable_answer_cache = enable_answer_cache
        self._cache_ttl = cache_ttl
        self._parallel_fallback = parallel_fallback

        # Cache des agents
        self._agents: Dict[str, DepartmentAgent] = {}
        self._agent_timestamps: Dict[str, float] = {}

        # Cache des réponses (LRU)
        self._answer_cache = LRUCache(
            max_size=answer_cache_size,
            ttl=answer_cache_ttl
        )

        # Cache de similarité sémantique (optimisation pour questions similaires)
        self._semantic_cache = GlobalSemanticCache(
            threshold=config.SEMANTIC_CACHE_THRESHOLD,
            max_size=config.SEMANTIC_CACHE_SIZE,
            ttl=config.SEMANTIC_CACHE_TTL,
        )

        # Version des données
        self._last_ingestion_time = time.time()
        self._data_hash = self._compute_data_hash()

        # Statistiques
        self._stats = CacheStats()
        self._processing_times: List[float] = []

        init_time = time.time() - start_time
        print(f" Orchestrator initialisé en {init_time:.2f}s (chargement différé)")
        print(f" Cache agent: {'ACTIVÉ' if enable_agent_cache else 'DÉSACTIVÉ'}")
        print(f" Cache réponse: {'ACTIVÉ' if enable_answer_cache else 'DÉSACTIVÉ'}")
        print(f" Taille max du cache: {answer_cache_size}")
        print("=" * 50)

    def _ensure_runtime(self):
        """Charge les dépendances lourdes uniquement au moment où elles sont nécessaires."""
        if self._runtime_ready:
            return

        print(" Chargement de l'environnement IA...")
        start_time = time.time()

        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME
        )
        self.router = RouterAgent()
        self.graph = GraphStore()
        self.graph.ensure_schema()

        self._runtime_ready = True

        elapsed = time.time() - start_time
        print(f" Environnement IA prêt en {elapsed:.2f}s")
    
    def _preheat_connections(self):
        """Préchauffe les connexions aux services, sans bloquer le lancement Streamlit."""
        if not self._runtime_ready:
            return

        try:
            first_dept = next(iter(config.DEPARTMENTS_BY_CODE.values()))
            test_agent = DepartmentAgent(first_dept, self.embeddings, self.graph)
            self._agents[first_dept.code] = test_agent
            self._agent_timestamps[first_dept.code] = time.time()
            print(f" Connexions préchauffées avec le département {first_dept.code}")
        except Exception as e:
            print(f" Erreur lors du préchauffage: {e}")
    
    def _compute_data_hash(self) -> str:
        """
        Calcule un hash des données pour détecter les changements.
        """
        try:
            hash_md5 = hashlib.md5()
            
            # 1. Parcourir tous les PDFs
            pdf_found = False
            for dept in config.DEPARTMENTS:
                dept_dir = Path(config.DATASET_ROOT) / dept.folder
                if dept_dir.exists():
                    for pdf_path in sorted(dept_dir.glob("*.pdf")):
                        pdf_found = True
                        hash_md5.update(pdf_path.name.encode())
                        hash_md5.update(str(pdf_path.stat().st_mtime).encode())
            
            # 2. Si aucun PDF, utiliser un timestamp
            if not pdf_found:
                hash_md5.update(str(time.time()).encode())
            
            # 3. Ajouter la version des données
            hash_md5.update(str(self._last_ingestion_time).encode())
            
            return hash_md5.hexdigest()
            
        except Exception as e:
            print(f" Erreur lors du calcul du hash: {e}")
            return hashlib.md5(str(time.time()).encode()).hexdigest()
    
    def _is_agent_cache_stale(self, code: str) -> bool:
        """
        Vérifie si le cache d'un agent est obsolète.
        """
        if not self._enable_agent_cache:
            return True
        
        if code not in self._agents or code not in self._agent_timestamps:
            return True
        
        # Vérifier le TTL
        age = time.time() - self._agent_timestamps[code]
        if age > self._cache_ttl:
            return True
        
        # Vérifier les changements de données
        current_hash = self._compute_data_hash()
        if current_hash != self._data_hash:
            return True
        
        return False
    
    def _get_agent(self, code: str) -> DepartmentAgent:
        """
        Récupère ou crée un agent avec gestion du cache.
        """
        self._ensure_runtime()

        # Vérifier si le cache est stale
        if self._is_agent_cache_stale(code):
            if code in self._agents:
                del self._agents[code]
                del self._agent_timestamps[code]
                self._stats.agent_invalidations += 1
            
            # Mettre à jour le hash
            self._data_hash = self._compute_data_hash()
        
        # Créer l'agent si nécessaire
        if code not in self._agents:
            dept = config.DEPARTMENTS_BY_CODE[code]
            self._agents[code] = DepartmentAgent(dept, self.embeddings, self.graph)
            self._agent_timestamps[code] = time.time()
            self._stats.agent_misses += 1
        else:
            self._stats.agent_hits += 1
        
        self._stats.agents_in_cache = len(self._agents)
        return self._agents[code]
    
    def _get_cache_key(
        self, 
        question: str, 
        user_id: str,
        department_hint: str | None = None,
        use_semantic: bool = False
    ) -> str:
        """
        Crée une clé de cache pour une question.
        Si use_semantic=True, utilise une approche plus tolérante.
        """
        if use_semantic:
            # Version sémantique : normalise la question
            normalized = question.lower().strip()
            # Supprimer la ponctuation
            import re
            normalized = re.sub(r'[^\w\s]', '', normalized)
            # Supprimer les mots vides courants
            stop_words = {'le', 'la', 'les', 'un', 'une', 'des', 'pour', 'par', 'dans', 'sur'}
            words = [w for w in normalized.split() if w not in stop_words]
            normalized = ' '.join(words[:20])  # Limiter pour éviter des clés trop longues
            key = f"{user_id}:semantic:{normalized}"
        else:
            # Version exacte
            key = f"{user_id}:exact:{question}|{department_hint if department_hint else ''}"
        
        return hashlib.md5(key.encode()).hexdigest()
    
    def _is_negative_answer(self, answer: str) -> bool:
        """
        Détection rapide des réponses négatives.
        """
        normalized = answer.lower()
        negative_phrases = (
            "ne trouve pas",
            "je ne trouve pas",
            "pas l'information",
            "pas trouvé",
            "je n'arrive pas",
            "je ne peux pas",
            "contacter le département",
            "invite l'utilisateur",
            "je ne sais pas",
            "aucune information",
            "pas de réponse",
            "non trouvé",
            "je n'ai pas trouvé",
            "impossible de trouver",
        )
        return any(phrase in normalized for phrase in negative_phrases)
    
    def _ask_single_department(
        self, 
        code: str, 
        question: str
    ) -> Tuple[str, str, AgentAnswer, float]:
        """
        Interroge un seul département et mesure le temps.
        Retourne: (code, label, result, processing_time)
        """
        start_time = time.time()
        agent = self._get_agent(code)
        result = agent.answer(question)
        processing_time = (time.time() - start_time) * 1000  # en ms
        return (code, agent.department.label_fr, result, processing_time)
    
    def _ask_all_departments_parallel(
        self, 
        question: str, 
        exclude: str | None = None
    ) -> Optional[OrchestratorAnswer]:
        """
        Interroge tous les départements en parallèle.
        """
        departments = list(config.DEPARTMENTS_BY_CODE.keys())
        if exclude:
            departments = [d for d in departments if d != exclude]
        
        if not departments:
            return None
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            # Lancer toutes les requêtes en parallèle
            future_to_code = {
                executor.submit(self._ask_single_department, code, question): code
                for code in departments
            }
            
            # Récupérer les résultats au fur et à mesure
            for future in concurrent.futures.as_completed(future_to_code):
                code = future_to_code[future]
                try:
                    code, label, result, processing_time = future.result()
                    
                    # Dès qu'une réponse positive est trouvée, on la retourne
                    if not self._is_negative_answer(result.answer):
                        return OrchestratorAnswer(
                            department_code=code,
                            department_label=label,
                            answer=result.answer,
                            sources=result.sources,
                            from_fallback=True,
                            processing_time_ms=processing_time
                        )
                except Exception as e:
                    print(f" Erreur avec {code}: {e}")
                    continue
        
        return None
    
    def _ask_all_departments_sequential(
        self, 
        question: str, 
        exclude: str | None = None
    ) -> Optional[OrchestratorAnswer]:
        """
        Interroge tous les départements séquentiellement (fallback).
        """
        for code in config.DEPARTMENTS_BY_CODE:
            if exclude and code == exclude:
                continue
            
            try:
                code, label, result, processing_time = self._ask_single_department(
                    code, question
                )
                
                if not self._is_negative_answer(result.answer):
                    return OrchestratorAnswer(
                        department_code=code,
                        department_label=label,
                        answer=result.answer,
                        sources=result.sources,
                        from_fallback=True,
                        processing_time_ms=processing_time
                    )
            except Exception as e:
                print(f" Erreur avec {code}: {e}")
                continue
        
        return None
    
    def ask(
        self,
        question: str,
        user_id: str,
        department_hint: str | None = None,
        use_semantic_cache: bool = True,
        force_refresh: bool = False,
    ) -> OrchestratorAnswer:

        self._ensure_runtime()
        user_id = self.sessions.validate_user_id(user_id)
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        self._stats.total_requests += 1
        start_time = time.time()

        print(f"[DEBUG][ask] start user_id={user_id} question={question}")

        query_vector = self.embeddings.embed_query(question)
        print("[DEBUG][ask] embedding generated")

        if self._enable_answer_cache and not force_refresh and use_semantic_cache:
            print("[DEBUG][ask] checking semantic cache...")
            semantic_answer = self._semantic_cache.get(query_vector, department_hint)
            if semantic_answer is not None:
                shared_answer = deepcopy(semantic_answer)
                shared_answer.cached = True
                shared_answer.processing_time_ms = (time.time() - start_time) * 1000
                self.sessions.add_turn(
                    user_id,
                    question,
                    shared_answer.answer,
                    shared_answer.department_code,
                    shared_answer.department_label,
                )
                print("[DEBUG][ask] semantic cache hit")
                return shared_answer

        if self._enable_answer_cache and not force_refresh:
            cache_key = self._get_cache_key(question, user_id, department_hint, False)
            print(f"[DEBUG][ask] answer cache key={cache_key}")
            cached_answer = self._answer_cache.get(cache_key)

            if cached_answer:
                self._stats.answer_hits += 1
                processing_time = (time.time() - start_time) * 1000
                cached_answer.cached = True
                cached_answer.processing_time_ms = processing_time
                self.sessions.add_turn(
                    user_id,
                    question,
                    cached_answer.answer,
                    cached_answer.department_code,
                    cached_answer.department_label,
                )
                print(f"[DEBUG][ask] answer cache hit in {processing_time:.1f}ms")
                return cached_answer

            self._stats.answer_misses += 1

        print(f"[DEBUG][ask] routing question: {question[:80]}...")
        route_start = time.time()
        code = department_hint.upper() if department_hint else self.router.route(question)
        route_time = (time.time() - route_start) * 1000
        print(f"[DEBUG][ask] route selected: {code} in {route_time:.1f}ms")

        if code is None:
            print("[DEBUG][ask] no department identified, checking all departments...")
            if self._parallel_fallback:
                result = self._ask_all_departments_parallel(question)
            else:
                result = self._ask_all_departments_sequential(question)

            if result:
                result.processing_time_ms = (time.time() - start_time) * 1000
                result.cached = False
                if self._enable_answer_cache:
                    cache_key = self._get_cache_key(question, user_id, department_hint, False)
                    self._answer_cache.put(cache_key, result)
                self.sessions.add_turn(
                    user_id,
                    question,
                    result.answer,
                    result.department_code,
                    result.department_label,
                )
                print("[DEBUG][ask] fallback result accepted")
                return result

            no_answer = OrchestratorAnswer(
                department_code=None,
                department_label=None,
                answer=(
                    "Je n'arrive pas à déterminer quel département peut répondre "
                    "à cette question. Peux-tu préciser (RH, Finance, IT/Sécurité, "
                    "Juridique, Opérations, Trade & Commerce International, "
                    "BCT, Conformité, Risque) ?"
                ),
                sources=[],
                cached=False,
                processing_time_ms=(time.time() - start_time) * 1000,
                from_fallback=True,
            )

            if self._enable_answer_cache:
                cache_key = self._get_cache_key(question, user_id, department_hint, False)
                self._answer_cache.put(cache_key, no_answer)
            self.sessions.add_turn(
                user_id,
                question,
                no_answer.answer,
                no_answer.department_code,
                no_answer.department_label,
            )
            print("[DEBUG][ask] no valid answer found after fallback")
            return no_answer

        agent_start = time.time()
        agent = self._get_agent(code)
        result: AgentAnswer = agent.answer(question)
        agent_time = (time.time() - agent_start) * 1000
        print(f"[DEBUG][ask] agent {code} answered in {agent_time:.1f}ms")

        final_result = result
        from_fallback = False
        final_code = code
        final_label = agent.department.label_fr

        if department_hint is None and self._is_negative_answer(result.answer):
            print(f"[DEBUG][ask] negative answer for {code}, trying other departments...")
            fallback_start = time.time()

            if self._parallel_fallback:
                fallback_result = self._ask_all_departments_parallel(question, exclude=code)
            else:
                fallback_result = self._ask_all_departments_sequential(question, exclude=code)

            if fallback_result:
                final_result = AgentAnswer(answer=fallback_result.answer, sources=fallback_result.sources)
                final_code = fallback_result.department_code
                final_label = fallback_result.department_label
                from_fallback = True
                print(f"[DEBUG][ask] fallback to {final_code} in {(time.time() - fallback_start) * 1000:.1f}ms")

        orchestrator_answer = OrchestratorAnswer(
            department_code=final_code,
            department_label=final_label,
            answer=final_result.answer,
            sources=final_result.sources,
            cached=False,
            processing_time_ms=(time.time() - start_time) * 1000,
            from_fallback=from_fallback,
        )

        if self._enable_answer_cache:
            cache_key = self._get_cache_key(question, user_id, department_hint, False)
            self._answer_cache.put(cache_key, orchestrator_answer)
            if not self._is_negative_answer(orchestrator_answer.answer):
                self._semantic_cache.put(question, query_vector, orchestrator_answer)
            print("[DEBUG][ask] response cached")

        self.sessions.add_turn(
            user_id,
            question,
            orchestrator_answer.answer,
            orchestrator_answer.department_code,
            orchestrator_answer.department_label,
        )

        self._processing_times.append(orchestrator_answer.processing_time_ms)
        if len(self._processing_times) > 1000:
            self._processing_times = self._processing_times[-1000:]

        self._stats.avg_processing_time_ms = sum(self._processing_times) / len(self._processing_times)
        self._stats.answers_in_cache = self._answer_cache.size

        print(f"[DEBUG][ask] final answer ready; dept={final_code}; length={len(orchestrator_answer.answer)}")
        return orchestrator_answer
    
    def ask_batch(
        self, 
        questions: List[str],
        user_id: str,
        department_hint: str | None = None
    ) -> List[OrchestratorAnswer]:
        """
        Traite plusieurs questions en batch (parallélisation).
        """
        results = []
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = {
                executor.submit(self.ask, q, user_id, department_hint): q 
                for q in questions
            }
            
            for future in concurrent.futures.as_completed(futures):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    print(f" Erreur dans batch: {e}")
                    results.append(OrchestratorAnswer(
                        department_code=None,
                        department_label=None,
                        answer=f"Erreur: {e}",
                        sources=[],
                        processing_time_ms=0
                    ))
        
        # Garder l'ordre original
        order_map = {q: i for i, q in enumerate(questions)}
        results.sort(key=lambda r: order_map.get(r.answer, 0))
        
        return results
    
    def clear_cache(self, code: str | None = None):
        """
        Vide le cache (agents et réponses).
        """
        if code:
            # Vider un département spécifique
            if code in self._agents:
                del self._agents[code]
                del self._agent_timestamps[code]
            print(f" Cache vidé pour le département {code}")
        else:
            # Vider tout
            self._agents.clear()
            self._agent_timestamps.clear()
            self._answer_cache.clear()
            self._semantic_cache.clear()
            print(" Tous les caches vidés")
        
        # Mettre à jour le hash
        self._data_hash = self._compute_data_hash()
        self._stats.agent_invalidations += 1
    
    def refresh_all_agents(self):
        """
        Recrée tous les agents pour forcer une mise à jour complète.
        """
        print(" Recréation de tous les agents...")
        start_time = time.time()
        
        self.clear_cache()
        self._data_hash = self._compute_data_hash()
        
        # Précharger tous les agents
        for code in config.DEPARTMENTS_BY_CODE:
            self._get_agent(code)
        
        elapsed = (time.time() - start_time) * 1000
        print(f" Tous les agents recréés en {elapsed:.1f}ms")
    
    def ingest_after_update(self):
        """
        Méthode à appeler APRÈS une ingestion pour invalider le cache.
        """
        print(" Nouvelle ingestion détectée...")
        self._last_ingestion_time = time.time()
        self._data_hash = self._compute_data_hash()
        self.clear_cache()
        print(" Cache invalidé après ingestion")
    
    def get_cache_stats(self) -> dict:
        
        #Retourne les statistiques détaillées des caches.
        
        return {
            "agents": {
                "in_cache": self._stats.agents_in_cache,
                "hits": self._stats.agent_hits,
                "misses": self._stats.agent_misses,
                "invalidations": self._stats.agent_invalidations,
                "hit_rate": self._stats.agent_hit_rate,
                "ttl_seconds": self._cache_ttl
            },
            "answers": {
                "in_cache": self._stats.answers_in_cache,
                "hits": self._stats.answer_hits,
                "misses": self._stats.answer_misses,
                "expirations": self._answer_cache._expirations,
                "hit_rate": self._stats.answer_hit_rate,
                "ttl_seconds": self._answer_cache.ttl,
                "max_size": self._answer_cache.max_size
            },
            "semantic": {
                "in_cache": self._semantic_cache.size,
                "hit_rate": self._semantic_cache.stats["hit_rate"],
                "ttl_seconds": self._semantic_cache.ttl
            },
            "global": {
                "total_requests": self._stats.total_requests,
                "avg_processing_time_ms": self._stats.avg_processing_time_ms,
                "cache_enabled": self._stats.cache_enabled,
                "data_hash": self._data_hash[:8] + "...",
                "parallel_fallback": self._parallel_fallback
            }
        }
    
    def warmup_cache(self):
        #Préchauffe le cache avec des questions fréquentes.
        common_questions = [
            "Comment poser des congés ?",
            "Quelle est la procédure de remboursement ?",
            "Comment déclarer un conflit d'intérêts ?",
            "Quelles sont les règles de sécurité informatique ?",
            "Comment obtenir un budget ?"
        ]
        
        print(" Préchauffage du cache...")
        start_time = time.time()
        
        for question in common_questions:
            self.ask(question, user_id="system-warmup")
        
        elapsed = (time.time() - start_time) * 1000
        print(f"Cache préchauffé en {elapsed:.1f}ms")
    


# Fonction de création pour faciliter l'utilisation
def create_orchestrator(
    cache_ttl: int = 3600,
    answer_cache_ttl: int = 86400,
    answer_cache_size: int = 500,
    enable_answer_cache: bool = True,
    enable_agent_cache: bool = True,
    parallel_fallback: bool = True
) -> Orchestrator:
    
    #Factory pour créer un orchestrator avec les paramètres optimisés.
    return Orchestrator(
        cache_ttl=cache_ttl,
        answer_cache_ttl=answer_cache_ttl,
        answer_cache_size=answer_cache_size,
        enable_answer_cache=enable_answer_cache,
        enable_agent_cache=enable_agent_cache,
        parallel_fallback=parallel_fallback
    )