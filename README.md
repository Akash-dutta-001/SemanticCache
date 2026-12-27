# SemanticCache

An intelligent semantic caching system built with Python, FastAPI, Redis Vector Search, sentence embeddings, an NLI-based reranker, and an LLM provider.

SemanticCache aims to reduce repeated LLM calls by retrieving previously generated answers for sufficiently similar questions.

## Features

- **Semantic embeddings:** Converts questions into 384-dimensional vectors using `sentence-transformers/all-MiniLM-L6-v2`.
- **Redis Vector Search:** Stores and retrieves question-answer pairs using vector similarity.
- **Semantic reranking:** Uses `cross-encoder/nli-deberta-v3-small` to evaluate candidate question relationships.
- **LLM integration:** Generates answers through an OpenAI-compatible Chat Completions API.
- **Cache hit and miss handling:** Returns cached answers when a suitable match is found; otherwise generates a new answer.
- **Statistics:** Tracks cache requests, hits, misses, and latency.
- **Automated tests:** Tests cache logic, LLM error handling, and API behavior.

## Architecture

```text
                 User Question
                       |
                       v
                 FastAPI API
                       |
                       v
               Generate Embedding
                       |
                       v
               Redis Vector Search
                       |
                       v
              Retrieve Top Candidates
                       |
                       v
                NLI Reranking
                       |
              +--------+--------+
              |                 |
           Accepted           Rejected
              |                 |
              v                 v
         Return Cached       Call LLM API
            Answer                |
                                 v
                           Generate Answer
                                 |
                                 v
                           Store in Redis
                                 |
                                 v
                           Return Answer
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| API | FastAPI |
| Vector database | Redis with vector search support |
| Embedding model | all-MiniLM-L6-v2 |
| Reranking model | cross-encoder/nli-deberta-v3-small |
| LLM integration | OpenAI-compatible API |
| Testing | Pytest |

## Project Structure

```text
SemanticCache/
│
├── app/
│   ├── main.py
│   ├── cache.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── redis_client.py
│   ├── reranker.py
│   ├── llm.py
│   ├── schemas.py
│   └── stats.py
│
├── tests/
│   ├── test_api_flow.py
│   ├── test_cache.py
│   └── test_llm.py
│
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

Additional diagnostic scripts may also be present in the project root.

## Requirements

- Python
- Redis with vector search support
- An LLM provider API key
- pip

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd SemanticCache
```

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create your environment file:

```bash
cp .env.example .env
```

Edit `.env` and configure your Redis connection and LLM credentials.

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

Example configuration:

```env
REDIS_URL=redis://localhost:6380/0

LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your_api_key
LLM_MODEL=gpt-4o-mini
LLM_TIMEOUT_SECONDS=45

RERANKER_MODEL=cross-encoder/nli-deberta-v3-small
NLI_ENTAILMENT_THRESHOLD=0.70
NLI_MAX_CONTRADICTION_SCORE=0.15
```

Never commit your actual `.env` file or API keys.

## Running the Application

Start the FastAPI server:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

API documentation:

```text
http://localhost:8000/docs
```

Health endpoint:

```text
http://localhost:8000/health
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Health check |
| GET | `/info` | Project information |
| POST | `/api/v1/cache/query` | Submit a question |
| GET | `/api/v1/cache/stats` | Cache statistics |

### Submit a Question

Request:

```json
{
  "question": "What is machine learning?"
}
```

Example response on a cache miss:

```json
{
  "question": "What is machine learning?",
  "answer": "Machine learning is a branch of artificial intelligence.",
  "cache_status": "MISS"
}
```

A suitable cached answer can instead be returned with `cache_status` set to `HIT`.

## Running Tests

Run the complete automated test suite:

```bash
python -m pytest -q
```

Compile application and test modules:

```bash
python -m compileall -q app tests
```

The tests mock external services where appropriate, so the automated suite does not need to make real LLM API calls or modify Redis data.

## How It Works

1. A user submits a question through the FastAPI endpoint.
2. The embedding model converts the question into a vector.
3. Redis Vector Search retrieves candidate questions.
4. Exact matches are checked first.
5. Candidate questions are evaluated by the NLI cross-encoder.
6. If an acceptable candidate is found, its cached answer is returned.
7. Otherwise, the configured LLM provider generates an answer.
8. Successfully generated answers are stored in Redis for future retrieval.

The reranker thresholds are configurable and should be calibrated against representative positive and hard-negative question pairs before production use. NLI entailment alone does not guarantee that two questions require identical answers.

## Future Improvements

- Benchmark cache hit rate and latency.
- Calibrate semantic matching thresholds.
- Add authentication and rate limiting.
- Add monitoring and structured logging.
- Deploy the API and configure production Redis.
- Add production load and reliability testing.

## License

Add your chosen open-source license before publishing the repository.
