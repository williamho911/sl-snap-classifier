import pickle
from typing import Any

import redis.asyncio as aioredis
import ujson

from core.cache.base import BaseBackend
from core.config import config

# Create Redis connection based on whether password is configured
if config.REDIS_PASSWORD:
    redis = aioredis.from_url(
        url=str(config.redis_url),
        socket_connect_timeout=5,
        socket_timeout=5,
        retry_on_timeout=True,
        health_check_interval=30
    )
else:
    redis = aioredis.Redis(
        host=config.REDIS_HOST,
        port=config.REDIS_PORT,
        db=config.REDIS_DB,
        socket_connect_timeout=5,
        socket_timeout=5,
        retry_on_timeout=True,
        health_check_interval=30
    )


class RedisBackend(BaseBackend):
    async def get(self, key: str) -> Any:
        try:
            result = await redis.get(key)
            if not result:
                return

            try:
                return ujson.loads(result.decode("utf8"))
            except UnicodeDecodeError:
                return pickle.loads(result)
        except Exception as e:
            print(f"Redis GET error for key {key}: {e}")
            return None

    async def set(self, response: Any, key: str, ttl: int = 60) -> None:
        try:
            if isinstance(response, dict):
                response = ujson.dumps(response)
            elif isinstance(response, object):
                response = pickle.dumps(response)

            await redis.set(name=key, value=response, ex=ttl)
        except Exception as e:
            print(f"Redis SET error for key {key}: {e}")

    async def delete_startswith(self, value: str) -> None:
        async for key in redis.scan_iter(f"{value}::*"):
            await redis.delete(key)
