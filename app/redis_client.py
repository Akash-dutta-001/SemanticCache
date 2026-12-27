import os
import redis

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Redis connection URL
REDIS_URL = os.getenv(
    "REDIS_URL",
    "redis://localhost:6380/0"
)

# Create Redis client
redis_client = redis.Redis.from_url(
    REDIS_URL,
    decode_responses=False,
    socket_connect_timeout=5,
    socket_timeout=5
)


def check_redis_connection():
    return redis_client.ping()
