import json
import time
from typing import Any, Dict, Optional

import redis.asyncio as aioredis
import redis  # Synchronous Redis for stream operations
from core.config import config


class RedisStreamManager:
    """
    Redis Stream Manager for AMA query status management
    Mirrors the functionality from cmrs-poc
    """
    
    def __init__(self):
        self.redis_client = None  # Async client
        self.sync_redis_client = None  # Sync client for streams
        self._initialize_redis()
    
    def _initialize_redis(self):
        """Initialize Redis connection using cmrs-classifier configuration"""
        try:
            # Always use URL-based connection to properly handle TLS and passwords
            redis_url = config.redis_url
            
            # Async client for async operations
            async_ssl_config = {}
            if config.redis_tls_enabled:
                async_ssl_config = {
                    'ssl_cert_reqs': None,
                    'ssl_check_hostname': False,
                    'ssl_ca_certs': None,
                }
            self.redis_client = aioredis.from_url(
                redis_url,
                socket_connect_timeout=5,
                socket_timeout=5,
                **async_ssl_config,
            )
            
            # Sync client for stream operations
            ssl_config = {}
            if config.redis_tls_enabled:
                ssl_config = {
                    'ssl_cert_reqs': None,  # Don't verify SSL certs for AWS ElastiCache
                    'ssl_check_hostname': False,
                    'ssl_ca_certs': None
                }
            
            self.sync_redis_client = redis.from_url(
                redis_url,
                socket_connect_timeout=10,  # Longer timeout for production
                socket_timeout=10,
                **ssl_config
            )
                
        except Exception as e:
            print(f"❌ Failed to initialize Redis client: {e}")
            self.redis_client = None
            self.sync_redis_client = None
    
    async def set_query_status(
        self, 
        query_id: str, 
        status: str, 
        task_id: Optional[str] = None,
        question: Optional[str] = None,
        model: Optional[str] = None,
        answer_style: Optional[str] = None,
        created_at: Optional[float] = None,
        **kwargs
    ):
        """
        Store query status in Redis using hash - matches cmrs-poc implementation
        """
        if not self.redis_client:
            print("⚠️ Redis client not available")
            return
        
        try:
            query_key = f"query_status:{query_id}"
            status_data = {
                'status': status,
                'updated_at': str(time.time())
            }
            
            if task_id:
                status_data['task_id'] = task_id
            if question:
                status_data['question'] = question
            if model:
                status_data['model'] = model
            if answer_style:
                status_data['answer_style'] = answer_style
            if created_at:
                status_data['created_at'] = str(created_at)
                
            # Add any additional kwargs
            for key, value in kwargs.items():
                status_data[key] = str(value)
            
            # Use hash operations for better compatibility
            await self.redis_client.hset(query_key, mapping=status_data)
            await self.redis_client.expire(query_key, 1200)  # 20 minutes
            
        except Exception as e:
            print(f"❌ Failed to set query status for {query_id}: {e}")
    
    async def get_query_status(self, query_id: str) -> Optional[Dict[str, Any]]:
        """
        Get query status from Redis using hash operations
        """
        if not self.redis_client:
            return None
        
        try:
            query_key = f"query_status:{query_id}"
            data = await self.redis_client.hgetall(query_key)
            if data:
                # Convert byte strings to regular strings if needed
                return {k.decode() if isinstance(k, bytes) else k: 
                       v.decode() if isinstance(v, bytes) else v 
                       for k, v in data.items()}
            return None
        except Exception as e:
            print(f"❌ Failed to get query status for {query_id}: {e}")
            return None
    
    async def is_available(self) -> bool:
        """
        Check if Redis is available
        """
        if not self.redis_client:
            return False
        
        try:
            await self.redis_client.ping()
            return True
        except Exception:
            return False
    
    def publish_message(self, query_id: str, message_type: str, content: str, 
                       progress: int = None, total: int = None, chunk_index: int = None):
        """
        Publish a message to Redis stream - exact implementation from cmrs-poc
        """
        if not self.sync_redis_client:
            print(f"⚠️ Redis not available, cannot publish message: {message_type}")
            return
            
        message_data = {
            'type': message_type,
            'content': content,
            'timestamp': time.time(),
            'query_id': query_id
        }
        
        if progress is not None:
            message_data['progress'] = progress
        if total is not None:
            message_data['total'] = total
        if chunk_index is not None:
            message_data['chunk_index'] = chunk_index
        
        try:
            # Publish to Redis stream
            stream_key = f"query_stream:{query_id}"
            msg_id = self.sync_redis_client.xadd(stream_key, message_data)
            print(f"📨 [Redis] xadd OK: type={message_type}, stream={stream_key}, msg_id={msg_id}")

            # Also publish to pub/sub for real-time notifications
            channel = f"query_updates:{query_id}"
            self.sync_redis_client.publish(channel, json.dumps(message_data))

            # Set expiration for stream (20 minutes)
            self.sync_redis_client.expire(stream_key, 1200)
        except Exception as e:
            print(f"⚠️ Redis publish error: type={message_type}, error={e}")
            import traceback
            traceback.print_exc()
    
    def get_stream_messages(self, query_id: str, last_id: str = "0"):
        """
        Get new messages from Redis stream since last_id (simple, fast, non-blocking)
        Line-by-line implementation from cmrs-poc
        """
        if not self.sync_redis_client:
            return []
            
        stream_key = f"query_stream:{query_id}"
        
        try:
            # Use simple XRANGE for guaranteed non-blocking operation
            if last_id == "0":
                # First read - get all available messages
                result = self.sync_redis_client.xrange(stream_key, count=100)
            else:
                # Subsequent reads - get messages after last_id
                # Use (last_id to exclude the last_id itself
                result = self.sync_redis_client.xrange(stream_key, min=f"({last_id}", count=100)
            
            # Convert byte strings to regular strings for JSON serialization
            decoded_result = []
            for msg_id, msg_data in result:
                # Decode message ID (bytes to string)
                decoded_id = msg_id.decode() if isinstance(msg_id, bytes) else msg_id
                
                # Decode message data (convert bytes keys/values to strings)
                decoded_data = {}
                for key, value in msg_data.items():
                    decoded_key = key.decode() if isinstance(key, bytes) else key
                    decoded_value = value.decode() if isinstance(value, bytes) else value
                    decoded_data[decoded_key] = decoded_value
                
                decoded_result.append((decoded_id, decoded_data))
            
            return decoded_result
            
        except Exception as e:
            print(f"❌ Error reading stream: {e}")
            return []
    
    def increment_completed_chunks(self, query_id: str, total_chunks: int):
        """
        Increment completed chunks counter and send progress update
        """
        if not self.sync_redis_client:
            return
            
        try:
            # Use Redis atomic increment for thread-safe counting
            counter_key = f"completed_chunks:{query_id}"
            completed_count = self.sync_redis_client.incr(counter_key)
            self.sync_redis_client.expire(counter_key, 1200)  # 20 minutes
            
            # Send progress update with sequential numbering
            self.publish_message(
                query_id,
                'segment_progress',
                f'Processing data: ({completed_count}/{total_chunks} data segments processed)',
                progress=completed_count,
                total=total_chunks
            )
            
            print(f"📊 [PROGRESS] Chunk completed: {completed_count}/{total_chunks}")
            
        except Exception as e:
            print(f"⚠️ Redis increment error: {e}")
    
    def cleanup_query(self, query_id: str):
        """
        Cleanup query data from Redis
        """
        if not self.sync_redis_client:
            return

        try:
            # Clean up all query-related keys
            keys_to_delete = [
                f"query_stream:{query_id}",
                f"query_status:{query_id}",
                f"completed_chunks:{query_id}",
                f"cancelled:{query_id}"
            ]

            for key in keys_to_delete:
                self.sync_redis_client.delete(key)

            print(f"🧹 Cleaned up query data for {query_id}")

        except Exception as e:
            print(f"❌ Error cleaning up query {query_id}: {e}")

    def set_cancelled(self, query_id: str) -> bool:
        """
        Set cancellation flag for a query.
        Also publishes a 'cancelled' event to the stream for immediate frontend response.

        Args:
            query_id: The query ID to cancel

        Returns:
            True if successfully set, False otherwise
        """
        if not self.sync_redis_client:
            print("⚠️ Redis not available for cancellation")
            return False

        try:
            # Set cancellation flag with expiration
            cancel_key = f"cancelled:{query_id}"
            self.sync_redis_client.set(cancel_key, "true", ex=1200)  # 20 minutes expiration

            # Publish cancellation event to stream for immediate frontend response
            self.publish_message(
                query_id,
                'cancelled',
                'Query cancelled by user'
            )

            print(f"🛑 [CANCEL] Set cancellation flag for query {query_id}")
            return True

        except Exception as e:
            print(f"❌ Failed to set cancellation for {query_id}: {e}")
            return False

    def is_cancelled(self, query_id: str) -> bool:
        """
        Check if a query has been cancelled.

        Args:
            query_id: The query ID to check

        Returns:
            True if cancelled, False otherwise
        """
        if not self.sync_redis_client:
            return False

        try:
            cancel_key = f"cancelled:{query_id}"
            result = self.sync_redis_client.get(cancel_key)
            is_cancelled = result is not None and (
                result == b"true" or result == "true"
            )

            if is_cancelled:
                print(f"🛑 [CANCEL] Query {query_id} is cancelled")

            return is_cancelled

        except Exception as e:
            print(f"❌ Failed to check cancellation for {query_id}: {e}")
            return False
    
    def _get_redis_client(self):
        """
        Get sync Redis client for compatibility with cmrs-poc patterns
        """
        return self.sync_redis_client