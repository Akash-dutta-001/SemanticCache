
from app.redis_client import redis_client


# Redis keys for cache statistics
HITS_KEY = "semantic_cache:stats:hits"
MISSES_KEY = "semantic_cache:stats:misses"
REQUESTS_KEY = "semantic_cache:stats:requests"
TOTAL_LATENCY_KEY = "semantic_cache:stats:total_latency_ms"


def record_cache_request(cache_status: str, latency_ms: float):
    """
    Record cache statistics in Redis.

    Redis INCR operations keep counters persistent
    and atomic across application restarts.
    """

    if cache_status not in ("HIT", "MISS"):
        raise ValueError("Invalid cache status")

    pipe = redis_client.pipeline(transaction=True)

    if cache_status == "HIT":
        pipe.incr(HITS_KEY)
    else:
        pipe.incr(MISSES_KEY)

    pipe.incr(REQUESTS_KEY)
    pipe.incrbyfloat(TOTAL_LATENCY_KEY, latency_ms)

    pipe.execute()


def get_cache_stats():
    """
    Retrieve cache statistics from Redis.
    """

    values = redis_client.mget(
        HITS_KEY,
        MISSES_KEY,
        REQUESTS_KEY,
        TOTAL_LATENCY_KEY
    )

    hits = int(values[0] or 0)
    misses = int(values[1] or 0)
    requests = int(values[2] or 0)
    total_latency = float(values[3] or 0)

    hit_ratio = (
        (hits / requests) * 100
        if requests > 0
        else 0
    )

    average_latency = (
        total_latency / requests
        if requests > 0
        else 0
    )

    return {
        "total_requests": requests,
        "cache_hits": hits,
        "cache_misses": misses,
        "hit_ratio_percent": round(hit_ratio, 2),
        "average_response_time_ms": round(
            average_latency, 3
        )
    }

