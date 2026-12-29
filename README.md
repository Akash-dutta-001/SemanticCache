# SemanticCache

An intelligent semantic caching API built with FastAPI, Redis vector search, Sentence Transformers, NLI reranking, and LLM-based answer relevance evaluation.

## Features

- Exact normalized question matching.
- Semantic vector search using Redis and RediSearch.
- 384-dimensional sentence embeddings.
- Cross-encoder NLI reranking.
- Operation-conflict detection.
- LLM-based answer relevance evaluation.
- Conservative fallback to fresh answer generation.
- Best-effort cache storage and request statistics.
- Docker support.

## Architecture

1. Receive and normalize a question.
2. Check for an exact normalized question match.
3. Generate an embedding when no exact match exists.
4. Retrieve similar questions from Redis.
5. Apply NLI reranking and operation-conflict checks.
6. Evaluate the relevance of the cached answer.
7. Reuse the answer only when the evaluator returns RELEVANT.
8. Otherwise, generate a fresh answer and attempt to cache it.

NOT_RELEVANT and UNCERTAIN both trigger fresh answer generation. If the evaluator fails, the semantic candidate is not accepted.

Exact normalized matches bypass the additional answer relevance evaluation.

## Technology Stack

| Component | Technology |
|---|---|
| API | Python, FastAPI |
| Vector database | Redis with RediSearch |
| Embeddings | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Reranker | cross-encoder/nli-deberta-v3-small |
| Vector dimension | 384 |
| Vector format | FLOAT32 |
| Distance metric | COSINE |
| LLM integration | OpenAI-compatible Chat Completions API |
| Containerization | Docker |
| Testing | Pytest |

## Project Structure

- `app/` - Application source code.
- `tests/` - Automated tests.
- `scripts/` - Evaluation and diagnostic scripts.
- `Dockerfile` - API container configuration.
- `.env.example` - Example environment configuration.
- `requirements.txt` - Python dependencies.
- `pytest.ini` - Pytest configuration.

## Requirements

- Python 3.12 recommended.
- Redis Stack with RediSearch.
- An API key for a supported OpenAI-compatible LLM provider.
- Docker (optional).

## Local Setup

Create a virtual environment with `python -m venv .venv` and activate it using `source .venv/bin/activate`.

Install dependencies using `pip install -r requirements.txt`.

Create your environment file using `cp .env.example .env`.

Configure Redis and LLM provider settings in `.env`. Never commit this file or expose your API key.

## Redis Configuration

The application expects an existing Redis vector index.

| Setting | Value |
|---|---|
| Index | semanticcache_idx |
| Key prefix | semanticcache: |
| Storage type | HASH |
| Vector field | embedding |
| Dimension | 384 |
| Data type | FLOAT32 |
| Distance metric | COSINE |

The Redis index must be provisioned separately. The API Docker image does not create or start Redis.

## Running Locally

Start the API with:

`uvicorn app.main:app --reload --port 8000`

API documentation:
- http://localhost:8000/docs
- http://localhost:8000/redoc

Health endpoint: http://localhost:8000/health

## Docker

Build the image with:

`docker build -t semanticcache-api .`

Run the API on host port 8001 with:

`docker run --env-file .env -p 8001:8000 --add-host=host.docker.internal:host-gateway semanticcache-api`

When Redis runs on the host, configure the container's REDIS_URL to use `host.docker.internal` and the appropriate Redis port.

The Docker image does not start Redis or create the Redis index.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome |
| GET | `/health` | Health check |
| GET | `/info` | Application information |
| POST | `/api/v1/cache/query` | Submit a question |
| GET | `/api/v1/cache/stats` | Cache statistics |

Example request:

`POST /api/v1/cache/query`

JSON body:

`{"question":"What is a Python context manager?"}`

## Tests

Run the automated test suite with:

`python -m pytest -q`

## Limitations

- Semantic answer relevance evaluation depends on the configured LLM provider.
- Model downloads may be required on first startup.
- Redis availability is required for cache retrieval.
- Conservative relevance decisions can cause additional fresh answer generation.
- Evaluation results depend on the questions and answers tested.

## Future Improvements

- Broader independent relevance evaluation datasets.
- More performance and load testing.
- Production deployment and monitoring.
- Improved cache eviction and lifecycle management.

## License

No license has been specified yet. Add a license before distributing the project under an open-source license.

## Environment Variables

| Variable | Description |
|---|---|
| REDIS_URL | Redis connection URL |
| LLM_BASE_URL | LLM API base URL |
| LLM_API_KEY | LLM provider API key |
| LLM_MODEL | Model identifier |
| LLM_TIMEOUT_SECONDS | LLM request timeout |
| RERANKER_MODEL | Cross-encoder model |
| NLI_ENTAILMENT_THRESHOLD | Minimum entailment score |
| NLI_MAX_CONTRADICTION_SCORE | Maximum allowed contradiction score |

Never commit your actual `.env` file or API keys.

## API Request Example

Endpoint: `POST /api/v1/cache/query`

Example JSON request:

    {
      "question": "What is machine learning?"
    }

A successful response includes the question, generated or cached answer, and cache status (`HIT` or `MISS`).

## Additional Verification

Run the complete test suite:

    python -m pytest -q

Compile application and test modules:

    python -m compileall -q app tests

The automated tests mock external services where appropriate.

## Important Semantic Matching Consideration

NLI entailment alone does not guarantee that two questions require identical answers. Semantic thresholds should be calibrated against representative positive and hard-negative question pairs.
