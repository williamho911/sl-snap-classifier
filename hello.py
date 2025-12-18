import os
import logging
from fastapi import FastAPI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()


@app.get("/classifier")
async def classifier():
    return {"message": "hello world"}


@app.get("/classifier/health")
async def health():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn

    # Log environment variables
    logger.info("Starting server with environment variables:")
    logger.info(f"DB_HOST: {os.getenv('DB_HOST')}")
    logger.info(f"DB_PORT: {os.getenv('DB_PORT')}")
    logger.info(f"DB_USERNAME: {os.getenv('DB_USERNAME')}")
    logger.info(f"DB_DATABASE: {os.getenv('DB_DATABASE')}")
    logger.info(f"DATABASE_SSL_ENABLED: {os.getenv('DATABASE_SSL_ENABLED')}")
    logger.info(f"REDIS_CACHE_ENABLED: {os.getenv('REDIS_CACHE_ENABLED')}")
    logger.info(f"REDIS_TLS_ENABLED: {os.getenv('REDIS_TLS_ENABLED')}")
    logger.info(f"REDIS_HOST: {os.getenv('REDIS_HOST')}")
    logger.info(f"REDIS_PORT: {os.getenv('REDIS_PORT')}")
    logger.info(f"NODE_ENV: {os.getenv('NODE_ENV')}")
    logger.info(f"TZ: {os.getenv('TZ')}")

    uvicorn.run(app, host="0.0.0.0", port=8000)
