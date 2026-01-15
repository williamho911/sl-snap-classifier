# API Key Round-Robin Rotation Implementation

## 🎯 Overview

This project implements automatic round-robin API key rotation for the cmrs-classifier AMA (Ask Me Anything) feature. Multiple API keys are distributed evenly across requests, spreading workload and providing redundancy.

## ✨ Features

✅ **Per-Request Rotation** - Each AMA request uses the next key in sequence
✅ **Even Distribution** - Keys are used equally (33% each with 3 keys, etc.)
✅ **Thread-Safe** - Uses locks for concurrent access
✅ **Backward Compatible** - Single key still works without changes
✅ **Server-Side Logging** - Logs show which key is being used
✅ **Zero Fallback Logic** - Assumes all keys are valid (simpler, cleaner)
✅ **Production Ready** - Comprehensive tests included

## 🚀 Quick Start

### 1. Update `.env` with multiple API keys

```env
# Single key (backward compatible)
GEMINI_API_KEY=test_key_1

# Multiple keys (for round-robin)
GEMINI_API_KEY=prod_key_1,prod_key_2,prod_key_3

# Same key repeated for testing
GEMINI_API_KEY=test_key_1,test_key_1,test_key_1
```

### 2. That's it!

No code changes needed. The system automatically:
- Parses comma-separated keys from `.env`
- Creates a round-robin key manager
- Rotates keys on each API request
- Logs key usage for monitoring

## 📊 How It Works

### Configuration Flow
```
.env file
    ↓
config.gemini_api_keys property parses comma-separated keys
    ↓
APIKeyManager singleton created with parsed keys
    ↓
Each API call: get_next_key() returns next key in round-robin
    ↓
Gemini API called with rotated key
```

### Round-Robin Pattern (3 keys example)
```
Request 1: key1 (index 0)  ← 33.3%
Request 2: key2 (index 1)  ← 33.3%
Request 3: key3 (index 2)  ← 33.3%
Request 4: key1 (index 0)  ← wraps back, 33.3%
Request 5: key2 (index 1)  ← 33.3%
Request 6: key3 (index 2)  ← 33.3%
...
```

## 📁 Implementation Files

### Core Services (3 files)

**[core/services/api_key_manager.py](core/services/api_key_manager.py)** (76 lines)
- `APIKeyManager` class with thread-safe round-robin logic
- Methods: `get_next_key()`, `get_all_keys()`, `reset_counter()`, etc.
- Uses `threading.Lock` for concurrent access safety
- Logs key usage: `🔑 [API-KEY] Using gemini key index 0/2`

**[core/services/gemini_client.py](core/services/gemini_client.py)** (Updated)
- Integrated `APIKeyManager` singleton
- Each `GeminiClient()` instantiation gets next rotated key
- No breaking changes to existing code

**[core/services/ai_processing_service.py](core/services/ai_processing_service.py)** (Updated)
- Updated `get_google_client()` function
- Uses `APIKeyManager` to get rotated keys
- Maintains existing error handling and retry logic

### Configuration (2 files)

**[core/config.py](core/config.py)** (Updated)
- Added `gemini_api_keys` computed property
- Parses `GEMINI_API_KEY=key1,key2,key3` format
- Validates: raises error if empty or missing
- Trims whitespace: `"  key1  ,  key2  "` → `["key1", "key2"]`

**[.env](.env) and [.env.example](.env.example)** (Updated)
- Support comma-separated multiple keys
- Backward compatible with single key
- Clear documentation comments

## 🧪 Testing & Verification

### Run QA Tests

```bash
# Basic unit tests
python qa_test_api_key_rotation.py

# Integration tests (15 & 100 request simulations)
python qa_integration_test.py

# Configuration parsing tests
python qa_config_test.py

# Production demo & best practices
python PRODUCTION_DEMO.py
```

### Test Results

✅ **Round-Robin Rotation** - Perfect pattern: key1,key2,key3,key1,key2,key3,...
✅ **Even Distribution** - 3 keys × 15 requests = 5 uses each (33.3%)
✅ **Stress Test** - 100 requests × 3 keys = ~33-34 uses each
✅ **Config Parsing** - Whitespace trimmed, single/multiple keys supported
✅ **Thread Safety** - Concurrent requests handled with locks

### Test Coverage

- [tests/test_api_key_rotation.py](tests/test_api_key_rotation.py) - Pytest suite with 20+ test cases
- [qa_test_api_key_rotation.py](qa_test_api_key_rotation.py) - Manual unit tests
- [qa_integration_test.py](qa_integration_test.py) - Integration & stress tests
- [qa_config_test.py](qa_config_test.py) - Config parsing tests

## 📈 Key Distribution Metrics

### With 3 Keys
- **15 requests**: 5/5/5 (33.3% each) ✅
- **100 requests**: 34/33/33 (34.0%/33.0%/33.0%) ✅

### With 5 Keys
- **20 requests**: 4/4/4/4/4 (20% each) ✅

## 🔐 Configuration Examples

### Local Testing (same key, 3x)
```env
GEMINI_API_KEY=test_key_1,test_key_1,test_key_1
```

### Production (different keys)
```env
GEMINI_API_KEY=prod_key_1,prod_key_2,prod_key_3
```

### Backward Compatible (single key)
```env
GEMINI_API_KEY=test_key_1
```

## 📊 Monitoring & Logging

### Server Logs Show Key Rotation
```
🔑 [API-KEY] Using gemini key index 0/2
🔑 [API-KEY] Using gemini key index 1/2
🔑 [API-KEY] Using gemini key index 2/2
🔑 [API-KEY] Using gemini key index 0/2  ← wraps back
```

### Key Distribution Analysis
```
Total requests: 15
Key distribution:
  key1: 5 times (33.3%)
  key2: 5 times (33.3%)
  key3: 5 times (33.3%)
Result: ✅ Perfect distribution
```

## 🛠️ Technical Details

### Thread Safety
- Uses `threading.Lock` for concurrent access
- Safe with FastAPI async context
- Safe with Celery worker threads
- No race conditions in rotation counter

### Singleton Pattern
- Single `APIKeyManager` instance per provider
- Efficient - minimal overhead
- Shared across all client instances
- Lazy initialization on first use

### Rotation Strategy
- **Per-Request**: Each API call gets next key
- **Round-Robin**: 0→1→2→0→1→2... (no skipping)
- **No Fallback**: Assumes all keys are valid
- **Simple & Reliable**: ~80 lines of clean code

## 🚀 Production Checklist

- ✅ Configuration updated (supports comma-separated keys)
- ✅ Config parsing validates and trims keys
- ✅ API key manager created (thread-safe round-robin)
- ✅ Gemini client integration complete
- ✅ AI processing service integration complete
- ✅ Logging shows key usage with index
- ✅ All keys used evenly in rotation
- ✅ Perfect round-robin pattern verified
- ✅ Stress tested with 100+ requests
- ✅ Unit tests created (pytest-compatible)
- ✅ QA tests pass (all scenarios)
- ✅ Backward compatible (single key works)
- ✅ Documentation complete
- ✅ Production ready!

## 🔄 Request Flow (AMA Example)

```
User asks question
    ↓
POST /classifier/v1/ama/ask
    ↓
Save message to database
    ↓
Queue Celery task
    ↓
Celery Worker receives task
    ↓
determine_model_complexity_and_route() called
    ↓
get_google_client() → APIKeyManager.get_next_key()
    ↓
🔑 [API-KEY] Using gemini key index 2/2  (logged)
    ↓
Gemini API called with rotated key
    ↓
Response processed
    ↓
Result streamed to frontend
    ↓
Next request automatically uses next key
```

## 📚 Files Summary

### Core Implementation
- `core/services/api_key_manager.py` - 76 lines
- `core/services/gemini_client.py` - Updated
- `core/services/ai_processing_service.py` - Updated
- `core/config.py` - Updated (20 new lines)

### Configuration
- `.env` - Updated
- `.env.example` - Updated

### Tests & Documentation
- `tests/test_api_key_rotation.py` - 450+ lines (20+ test cases)
- `qa_test_api_key_rotation.py` - 64 lines
- `qa_integration_test.py` - 130 lines
- `qa_config_test.py` - 95 lines
- `PRODUCTION_DEMO.py` - 220 lines
- `API_KEY_ROTATION_SUMMARY.md` - Detailed summary

## ❓ FAQ

**Q: Do I need to change my code?**
A: No! The rotation happens automatically. Just update `.env`.

**Q: What if I only have one key?**
A: It still works. Just set `GEMINI_API_KEY=your_key` (no comma).

**Q: Is it thread-safe?**
A: Yes. Uses `threading.Lock` for concurrent access safety.

**Q: What if a key fails?**
A: Currently assumes all keys are valid. Fallback logic can be added later.

**Q: How do I know which key is being used?**
A: Check server logs for `🔑 [API-KEY] Using gemini key index X/Y` messages.

**Q: Can I use different providers (OpenAI, etc.)?**
A: Yes. The `APIKeyManager` supports multiple providers via the `provider` parameter.

**Q: What's the performance impact?**
A: Minimal. Round-robin is O(1) with a simple counter increment.

## 📞 Support

For issues or questions:
1. Run QA tests: `python qa_test_api_key_rotation.py`
2. Check logs for `🔑 [API-KEY]` messages
3. Verify `.env` has comma-separated keys
4. Review `API_KEY_ROTATION_SUMMARY.md` for detailed info

## 🎉 You're All Set!

The round-robin API key rotation is production-ready. Simply:

1. **Update `.env`** with your API keys:
   ```
   GEMINI_API_KEY=key1,key2,key3
   ```

2. **Start your application** (no code changes needed)

3. **Monitor logs** for key rotation:
   ```
   🔑 [API-KEY] Using gemini key index 0/2
   🔑 [API-KEY] Using gemini key index 1/2
   🔑 [API-KEY] Using gemini key index 2/2
   ```

4. **Enjoy even load distribution** across your API keys! 🚀
