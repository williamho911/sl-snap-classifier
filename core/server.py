from typing import List

from fastapi import Depends, FastAPI, Request
from fastapi.middleware import Middleware
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api import router
from core.cache import Cache, CustomKeyMaker, RedisBackend
from core.config import config
from core.exceptions import CustomException
from core.fastapi.dependencies import Logging
from core.fastapi.middlewares import (
    AuthBackend,
    AuthenticationMiddleware,
    ResponseLoggerMiddleware,
    SQLAlchemyMiddleware,
)


def on_auth_error(request: Request, exc: Exception):
    status_code, error_code, message = 401, None, str(exc)
    if isinstance(exc, CustomException):
        status_code = int(exc.code)
        error_code = exc.error_code
        message = exc.message

    return JSONResponse(
        status_code=status_code,
        content={"error_code": error_code, "message": message},
    )


def init_routers(app_: FastAPI) -> None:
    app_.include_router(router)


def init_demo_routes(app_: FastAPI) -> None:
    @app_.get("/classifier/health")
    async def health():
        """
        Comprehensive health check including Redis and Database connectivity
        """
        import time
        from datetime import datetime
        
        health_status = {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "version": "0.1.0",
            "checks": {}
        }
        
        overall_healthy = True
        
        # 1. Redis Health Check
        try:
            import redis.asyncio as aioredis
            from core.config import config
            
            start_time = time.time()
            
            # Create Redis connection without authentication if no password
            if config.REDIS_PASSWORD:
                redis_client = aioredis.from_url(config.redis_url, socket_connect_timeout=3, socket_timeout=3)
            else:
                redis_client = aioredis.Redis(
                    host=config.REDIS_HOST,
                    port=config.REDIS_PORT,
                    db=config.REDIS_DB,
                    socket_connect_timeout=3,
                    socket_timeout=3
                )
            
            # Test Redis connectivity  
            ping_result = await redis_client.ping()
            redis_time = round((time.time() - start_time) * 1000, 2)
            
            # Test basic operations
            test_key = f"health_check_{int(time.time())}"
            await redis_client.set(test_key, "ok", ex=30)
            test_value = await redis_client.get(test_key)
            await redis_client.delete(test_key)
            await redis_client.close()
            
            health_status["checks"]["redis"] = {
                "status": "healthy",
                "response_time_ms": redis_time,
                "host": config.REDIS_HOST,
                "port": config.REDIS_PORT,
                "db": config.REDIS_DB,
                "operations": "ping,set,get,delete",
                "test_result": bool(ping_result)
            }
            
        except Exception as e:
            overall_healthy = False
            health_status["checks"]["redis"] = {
                "status": "unhealthy", 
                "error": str(e),
                "error_type": type(e).__name__
            }
        
        # 2. Database Health Check
        try:
            from core.database import session
            from core.config import config
            from sqlalchemy import text
            from uuid import uuid4
            
            start_time = time.time()
            
            # Test basic connectivity
            result = await session.execute(text("SELECT 1 as health_check"))
            health_check_result = result.scalar()
            
            # Test table access
            try:
                result = await session.execute(text("SELECT COUNT(*) FROM alembic_version"))
                migration_count = result.scalar()
            except:
                migration_count = "unknown"
            
            db_time = round((time.time() - start_time) * 1000, 2)
            
            health_status["checks"]["database"] = {
                "status": "healthy",
                "response_time_ms": db_time,
                "host": config.DB_HOST,
                "database": config.DB_DATABASE,
                "migrations": migration_count,
                "test_result": health_check_result
            }
                
        except Exception as e:
            overall_healthy = False
            health_status["checks"]["database"] = {
                "status": "unhealthy",
                "error": str(e),
                "error_type": type(e).__name__
            }
        
        # 3. Celery Health Check (Optional)
        try:
            from worker import celery_app
            
            start_time = time.time()
            # Check if Celery is configured
            broker_url = celery_app.conf.broker_url
            result_backend = celery_app.conf.result_backend
            celery_time = round((time.time() - start_time) * 1000, 2)
            
            health_status["checks"]["celery"] = {
                "status": "configured",
                "response_time_ms": celery_time,
                "broker": broker_url.split('@')[-1] if '@' in str(broker_url) else str(broker_url),
                "backend": result_backend.split('@')[-1] if '@' in str(result_backend) else str(result_backend)
            }
            
        except Exception as e:
            health_status["checks"]["celery"] = {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }
        
        # Set overall status
        health_status["status"] = "healthy" if overall_healthy else "unhealthy"
        health_status["overall_healthy"] = overall_healthy
        
        # Return appropriate HTTP status code
        from fastapi import HTTPException
        if not overall_healthy:
            raise HTTPException(status_code=503, detail=health_status)
        
        return health_status


def init_listeners(app_: FastAPI) -> None:
    @app_.exception_handler(CustomException)
    async def custom_exception_handler(request: Request, exc: CustomException):
        return JSONResponse(
            status_code=exc.code,
            content={"error_code": exc.error_code, "message": exc.message},
        )


def make_middleware() -> List[Middleware]:
    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        ),
        Middleware(
            AuthenticationMiddleware,
            backend=AuthBackend(),
            on_error=on_auth_error,
        ),
        Middleware(SQLAlchemyMiddleware),
        Middleware(ResponseLoggerMiddleware),
    ]
    return middleware


def init_cache() -> None:
    Cache.init(backend=RedisBackend(), key_maker=CustomKeyMaker())


def create_app() -> FastAPI:
    app_ = FastAPI(
        title="FastAPI Boilerplate",
        description="FastAPI Boilerplate by @iam-abbas",
        version="1.0.0",
        docs_url=None if config.ENVIRONMENT == "production" else "/docs",
        redoc_url=None if config.ENVIRONMENT == "production" else "/redoc",
        dependencies=[Depends(Logging)],
        middleware=make_middleware(),
    )
    init_routers(app_=app_)
    init_demo_routes(app_=app_)
    init_listeners(app_=app_)
    init_cache()
    return app_


app = create_app()
