from fastapi.testclient import TestClient

from app.embeddings import FakeEmbedder
from app.main import create_app
from app.repository import InMemoryRepository


def make_client() -> TestClient:
    app = create_app(embedder=FakeEmbedder(), repository=InMemoryRepository())
    return TestClient(app)


def test_health():
    client = make_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ingest_document_returns_id_and_chunk_count():
    client = make_client()
    response = client.post(
        "/documents",
        json={"title": "Manual", "text": " ".join(["conteudo"] * 300)},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["title"] == "Manual"
    assert body["document_id"]
    assert body["chunks"] > 1  # 300 words do not fit in one 120-word chunk


def test_ingest_rejects_empty_text():
    client = make_client()
    response = client.post("/documents", json={"title": "Vazio", "text": ""})
    assert response.status_code == 422


def test_search_ranks_most_similar_chunk_first():
    client = make_client()
    client.post(
        "/documents",
        json={
            "title": "Animais",
            "text": "o cachorro e o gato dormem no sofa da sala",
        },
    )
    client.post(
        "/documents",
        json={
            "title": "Infraestrutura",
            "text": "kubernetes orquestra containers docker em clusters",
        },
    )

    response = client.get("/search", params={"q": "cachorro gato sofa", "k": 2})
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 2
    assert results[0]["title"] == "Animais"
    assert results[0]["score"] > results[1]["score"]


def test_search_respects_k_and_empty_store():
    client = make_client()
    assert client.get("/search", params={"q": "nada"}).json()["results"] == []

    for i in range(3):
        client.post(
            "/documents",
            json={"title": f"Doc {i}", "text": f"texto numero {i} sobre pedidos"},
        )
    results = client.get("/search", params={"q": "pedidos", "k": 2}).json()["results"]
    assert len(results) == 2
