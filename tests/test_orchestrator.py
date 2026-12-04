import orchestrator as orchestrator_module


class DummyEmbeddings:
    def embed_query(self, question: str):
        return [0.1, 0.2, 0.3]


class DummyRouter:
    def route(self, question: str):
        return "RH"


class DummyGraphStore:
    def ensure_schema(self):
        return None

    def close(self):
        return None


class DummyAgent:
    def __init__(self, department, embeddings, graph):
        self.department = department

    def answer(self, question: str):
        return type("Result", (), {"answer": "Réponse", "sources": []})()


def test_orchestrator_init_is_lazy(monkeypatch):
    called = []

    def fake_embeddings(*args, **kwargs):
        called.append("embeddings")
        return DummyEmbeddings()

    def fake_router(*args, **kwargs):
        called.append("router")
        return DummyRouter()

    def fake_graph(*args, **kwargs):
        called.append("graph")
        return DummyGraphStore()

    monkeypatch.setattr(orchestrator_module, "HuggingFaceEmbeddings", fake_embeddings)
    monkeypatch.setattr(orchestrator_module, "RouterAgent", fake_router)
    monkeypatch.setattr(orchestrator_module, "GraphStore", fake_graph)
    monkeypatch.setattr(orchestrator_module.config, "DEPARTMENTS_BY_CODE", {"RH": type("D", (), {"code": "RH", "label_fr": "Ressources Humaines"})()})

    orchestrator = orchestrator_module.Orchestrator()

    assert "embeddings" not in called
    assert "router" not in called
    assert "graph" not in called
    assert orchestrator.sessions is not None
    assert hasattr(orchestrator, "_ensure_runtime")

    orchestrator._ensure_runtime()
    assert "embeddings" in called
    assert "router" in called
    assert "graph" in called
