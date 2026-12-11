# Doc Assistant

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-336791)](https://github.com/pgvector/pgvector)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)](https://docs.docker.com/compose/)

> 🇺🇸 [Read in English](README.md)

Um assistente de perguntas sobre documentos, construído passo a passo, 100%
local e gratuito — sem APIs pagas, sem dados saindo da máquina. Esta é a
**fase 1: busca semântica**. Os documentos são divididos em pedaços
(chunks), cada pedaço vira um vetor de embedding, e a busca encontra os
pedaços cujo significado é mais próximo da pergunta.

Ele usa a stack com a qual trabalhei como bolsista de iniciação científica
no **LNCC** (Laboratório Nacional de Computação Científica): **Python,
Docker e PostgreSQL** — agora aplicada a IA.

## Como funciona

```
POST /documents ──> chunker ──> embedder ──> PostgreSQL + pgvector
                                                  │
GET /search?q=... ──> embedder ──> busca por cosseno em SQL ──> top-k chunks
```

- **Chunking** — janelas de palavras com sobreposição (120 palavras, 20 de
  overlap), para ideias que cruzam a fronteira não se perderem.
- **Embeddings** — `paraphrase-multilingual-MiniLM-L12-v2` via
  sentence-transformers: modelo pequeno que roda localmente e entende
  português e inglês. Fica atrás de uma interface `Embedder`, então os
  testes usam um fake determinístico e nunca baixam modelo.
- **Armazenamento e busca** — PostgreSQL com a extensão pgvector. A busca é
  similaridade de cosseno calculada em SQL (`1 - (embedding <=> query)`).

## Como rodar

Pré-requisito: Docker com o plugin Compose.

```bash
docker compose up --build        # ou: make up
```

Na primeira subida, o modelo de embeddings (~470 MB) é baixado para um
volume do Docker; depois fica em cache. A documentação da API fica em
http://localhost:8000/docs

Ingerir um documento:

```bash
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"title": "Manual", "text": "O cachorro e o gato dormem no sofá..."}'
# 201 Created
# {"document_id": "...", "title": "Manual", "chunks": 1}
```

Buscar por significado, não por palavra-chave:

```bash
curl "http://localhost:8000/search?q=animais+de+estimação&k=5"
# {"query": "...", "results": [{"title": "Manual", "text": "...", "score": 0.71}]}
```

Para parar tudo: `docker compose down` (ou `make down`). Com `-v`, apaga
também os documentos guardados e o cache do modelo.

## Testes

Os testes usam embedder fake e repositório em memória, então rodam em
qualquer lugar, sem infraestrutura e sem baixar modelo:

```bash
pip install -r requirements-dev.txt
python -m pytest          # ou: make test
```

## Estrutura do projeto

```
doc-assistant/
├── app/
│   ├── main.py          # rotas FastAPI (documentos, busca, health)
│   ├── chunking.py      # chunker de palavras com sobreposição
│   ├── embeddings.py    # interface Embedder + implementações real/fake
│   ├── repository.py    # repositório pgvector + fake em memória
│   └── models.py        # schemas de requisição/resposta
├── tests/               # suíte pytest (só fakes, sem infra)
├── docker-compose.yml   # api + postgres/pgvector
├── Dockerfile           # imagem non-root
└── requirements*.txt    # dependências de runtime / só de teste
```

## Roadmap

- **Fase 1 (esta)** — busca semântica sobre documentos ingeridos.
- **Fase 2** — um LLM local via [Ollama](https://ollama.com) responde
  perguntas usando os chunks recuperados, citando o documento de origem
  (RAG clássico). Continua tudo local e gratuito.
- **Fase 3** — upload de PDF com extração de texto e uma telinha web.

## Sobre o autor

**Lucas Fernandes Calheiros** — Engenheiro de Computação formado pela
Universidade Católica de Petrópolis (UCP). Como bolsista de iniciação
científica no **LNCC** (2020–2022), trabalhei com Python, microsserviços,
Docker, Kubernetes, Kafka, containers PostgreSQL e monitoramento com
Grafana. Inglês fluente. Este é um projeto de portfólio/aprendizado,
construído enquanto estudo IA aplicada.

- LinkedIn: https://www.linkedin.com/in/calheiroslf
