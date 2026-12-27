
import time

from fastapi import FastAPI, HTTPException

from app.schemas import QueryRequest
from app.cache import get_cached_answer, store_answer
from app.llm import (
    generate_answer,
    LLMConfigurationError,
    LLMProviderError,
)
from app.stats import record_cache_request, get_cache_stats


app = FastAPI(
    title="SemanticCache API",
    description="An intelligent semantic caching system",
    version="1.1.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to SemanticCache API!",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "SemanticCache"
    }


@app.get("/info")
def project_info():
    return {
        "name": "SemanticCache",
        "description": "AI-powered semantic caching system",
        "backend": "Python + FastAPI",
        "version": "1.1.0"
    }


@app.post("/api/v1/cache/query")
def submit_query(request: QueryRequest):

    start_time = time.perf_counter()
    question = request.question

    # First search the semantic cache.
    cached_result = get_cached_answer(question)

    if cached_result:

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        record_cache_request(
            cache_status="HIT",
            latency_ms=latency_ms
        )

        return {
            "question": question,
            "answer": cached_result["answer"],
            "cache_status": "HIT",
            "matched_question": cached_result["matched_question"],
            "similarity": round(
                cached_result["similarity"], 4
            ),
            "reranker_score": cached_result["reranker_score"],
            "match_type": cached_result["match_type"]
        }

    # Cache miss: request a genuine LLM answer.
    try:
        answer = generate_answer(question)

    except LLMConfigurationError as error:

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        record_cache_request(
            cache_status="MISS",
            latency_ms=latency_ms
        )

        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except LLMProviderError as error:

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        record_cache_request(
            cache_status="MISS",
            latency_ms=latency_ms
        )

        raise HTTPException(
            status_code=502,
            detail=str(error)
        )

    # Store only a successfully generated answer.
    try:
        store_answer(question, answer)

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Answer generated, but cache storage failed."
        )

    latency_ms = (
        time.perf_counter() - start_time
    ) * 1000

    record_cache_request(
        cache_status="MISS",
        latency_ms=latency_ms
    )

    return {
        "question": question,
        "answer": answer,
        "cache_status": "MISS"
    }


@app.get("/api/v1/cache/stats")
def cache_statistics():
    return get_cache_stats()

