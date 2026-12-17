"""Phase 2 tests: POST /ask with a fake LLM (no Ollama needed)."""

from fastapi.testclient import TestClient

from app.embeddings import FakeEmbedder
from app.llm import FakeLLM, LLMUnavailable, build_prompt
from app.main import create_app
from app.repository import InMemoryRepository


def make_client(llm=None) -> TestClient:
    app = create_app(
        embedder=FakeEmbedder(),
        repository=InMemoryRepository(),
        llm=llm if llm is not None else FakeLLM(),
    )
    return TestClient(app)


def test_ask_answers_with_citations():
    llm = FakeLLM(answer="O cachorro e o gato dormem no sofá [1].")
    client = make_client(llm)
    client.post(
        "/documents",
        json={"title": "Animais", "text": "o cachorro e o gato dormem no sofa"},
    )

    response = client.post("/ask", json={"question": "onde dormem o cachorro e o gato?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "O cachorro e o gato dormem no sofá [1]."
    assert len(body["citations"]) == 1
    assert body["citations"][0]["source"] == 1
    assert body["citations"][0]["title"] == "Animais"
    # The retrieved chunk and the question must reach the model.
    assert "cachorro e o gato" in llm.prompts[0]
    assert "onde dormem" in llm.prompts[0]


def test_ask_without_documents_does_not_call_llm():
    llm = FakeLLM()
    client = make_client(llm)

    response = client.post("/ask", json={"question": "qualquer coisa?"})
    assert response.status_code == 200
    body = response.json()
    assert body["citations"] == []
    assert "Não encontrei" in body["answer"]
    assert llm.prompts == []  # no chunks, no generation


def test_ask_returns_503_when_llm_is_down():
    class DownLLM:
        def generate(self, prompt: str) -> str:
            raise LLMUnavailable("Ollama not reachable")

    client = make_client(DownLLM())
    client.post("/documents", json={"title": "Doc", "text": "texto qualquer aqui"})

    response = client.post("/ask", json={"question": "texto?"})
    assert response.status_code == 503
    assert "Ollama" in response.json()["detail"]


def test_ask_rejects_empty_question():
    client = make_client()
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_build_prompt_numbers_sources_and_grounds_answer():
    prompt = build_prompt(
        "Qual o prazo?",
        [("Contrato", "o prazo é de 30 dias"), ("Manual", "outro texto")],
    )
    assert "[1] (Contrato) o prazo é de 30 dias" in prompt
    assert "[2] (Manual) outro texto" in prompt
    assert "SOMENTE" in prompt
    assert "Qual o prazo?" in prompt
