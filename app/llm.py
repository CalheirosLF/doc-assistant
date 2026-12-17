"""LLM providers for phase 2 (answering with citations).

Same pattern as embeddings: the app depends only on the :class:`LLM`
protocol. Production uses a local Ollama server (free, no data leaves
the machine); tests use a deterministic fake, so they never need Ollama
running or a model downloaded.
"""

import json
import urllib.error
import urllib.request
from typing import Protocol


class LLMUnavailable(RuntimeError):
    """Raised when the local LLM server cannot be reached."""


class LLM(Protocol):
    """Anything that turns a prompt into a text answer."""

    def generate(self, prompt: str) -> str:
        """Return the model's answer for the prompt."""
        ...


class OllamaLLM:
    """Real LLM backed by a local Ollama server (HTTP API).

    Uses only the standard library, so no new dependency. The model
    must be pulled once (``ollama pull <model>``); after that it runs
    fully locally.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:1.5b",
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        payload = json.dumps(
            {"model": self.model, "prompt": prompt, "stream": False}
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise LLMUnavailable(
                f"Ollama not reachable at {self.base_url} "
                f"(model {self.model}). Is the ollama service up and "
                f"the model pulled?"
            ) from error
        return body.get("response", "").strip()


class FakeLLM:
    """Deterministic fake for tests: echoes what it was asked, roughly.

    Records every prompt so tests can assert the retrieved chunks and
    the question actually reached the model.
    """

    def __init__(self, answer: str = "Resposta baseada nos documentos [1].") -> None:
        self.answer = answer
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answer


def build_prompt(question: str, chunks: list[tuple[str, str]]) -> str:
    """Build the RAG prompt: answer only from the retrieved chunks.

    ``chunks`` is a list of (document title, chunk text). Sources are
    numbered so the model can cite them as [1], [2], ... and the API
    returns the same numbering in the citations list.
    """
    sources = "\n\n".join(
        f"[{index}] ({title}) {text}"
        for index, (title, text) in enumerate(chunks, start=1)
    )
    return (
        "Você é um assistente que responde perguntas usando SOMENTE os "
        "trechos de documentos abaixo. Se os trechos não tiverem a "
        "resposta, diga que não encontrou nos documentos. Cite as "
        "fontes no formato [1], [2] ao usar cada trecho. Responda no "
        "mesmo idioma da pergunta, de forma curta e direta.\n\n"
        f"Trechos:\n{sources}\n\n"
        f"Pergunta: {question}\n\n"
        "Resposta:"
    )
