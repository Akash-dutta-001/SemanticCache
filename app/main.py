
import time

import redis
from fastapi import FastAPI, HTTPException

from app.schemas import QueryRequest
from app.cache import get_cached_answer, store_answer
from app.answer_relevance import evaluate_answer_relevance
from app.llm import (
    generate_answer,
    LLMConfigurationError,
    LLMProviderError,
)
from app.stats import record_cache_request, get_cache_stats
from app.redis_client import check_redis_connection


app = FastAPI(
    title="SemanticCache API",
    description="An intelligent semantic caching system",
    version="1.1.0"
)


def record_stats_safely(cache_status, start_time):
    """Statistics must never break a successful API request."""
    try:
        latency_ms = (time.perf_counter() - start_time) * 1000
        record_cache_request(cache_status, latency_ms)
    except redis.RedisError:
        pass


@app.get("/")
def home():
    return {
        "message": "Welcome to SemanticCache API!",
        "status": "running"
    }


@app.get("/health")
def health_check():
    try:
        check_redis_connection()
        return {
            "status": "healthy",
            "project": "SemanticCache",
            "redis": "connected"
        }
    except redis.RedisError:
        return {
            "status": "degraded",
            "project": "SemanticCache",
            "redis": "unavailable"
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
    cache_warning = None

    # Attempt cache lookup. Redis failures become cache misses.
    try:
        cached_result = get_cached_answer(question)
    except redis.RedisError:
        cached_result = None
        cache_warning = (
            "Redis lookup unavailable; generated without cache."
        )

    if cached_result:

        match_type = cached_result.get("match_type")

        # Exact matches are already verified by normalized equality.
        if match_type == "exact":
            record_stats_safely("HIT", start_time)

            return {
                "question": question,
                "answer": cached_result["answer"],
                "cache_status": "HIT",
                "matched_question": cached_result["matched_question"],
                "similarity": round(cached_result["similarity"], 4),
                "reranker_score": cached_result["reranker_score"],
                "match_type": match_type
            }

        # Semantic matches need an additional answer-relevance check.
        if match_type == "semantic":
            try:
                relevance = evaluate_answer_relevance(
                    incoming_question=question,
                    cached_question=cached_result["matched_question"],
                    cached_answer=cached_result["answer"]
                )

            except Exception:
                relevance = "UNCERTAIN"
                cache_warning = (
                    "Cached answer relevance could not be verified; "
                    "generated a fresh answer."
                )

            if relevance == "RELEVANT":
                record_stats_safely("HIT", start_time)

                return {
                    "question": question,
                    "answer": cached_result["answer"],
                    "cache_status": "HIT",
                    "matched_question": cached_result["matched_question"],
                    "similarity": round(cached_result["similarity"], 4),
                    "reranker_score": cached_result["reranker_score"],
                    "match_type": match_type
                }

    # Cache miss, rejected semantic match, or uncertain relevance:
    # generate a fresh answer.
    try:
        answer = generate_answer(question)

    except LLMConfigurationError as error:
        record_stats_safely("MISS", start_time)
        raise HTTPException(status_code=503, detail=str(error))

    except LLMProviderError as error:
        record_stats_safely("MISS", start_time)
        raise HTTPException(status_code=502, detail=str(error))

    # Cache storage is best-effort. Never discard a valid answer.
    try:
        store_answer(question, answer)

    except redis.RedisError:
        storage_warning = (
            "Answer generated successfully, but Redis storage was unavailable."
        )

        if cache_warning:
            cache_warning = f"{cache_warning} {storage_warning}"
        else:
            cache_warning = storage_warning

    record_stats_safely("MISS", start_time)

    response = {
        "question": question,
        "answer": answer,
        "cache_status": "MISS"
    }

    if cache_warning:
        response["cache_warning"] = cache_warning

    return response


@app.get("/api/v1/cache/stats")
def cache_statistics():
    try:
        return get_cache_stats()
    except redis.RedisError:
        raise HTTPException(
            status_code=503,
            detail="Cache statistics are temporarily unavailable."
        )

