# Database Configuration Migration Guide

## Overview

The CMRS Classifier project has been updated to use **individual database environment variables** instead of a single `POSTGRES_URL` string. This provides better flexibility for DevOps teams and follows industry best practices.

## New Database Configuration

### ✅ **New Format (Individual Variables)**
```bash
# Database Configuration (Individual Components)
DB_TYPE=postgresql+asyncpg
DB_HOST=localhost
DB_PORT=5432
DB_USERNAME=postgres
DB_PASSWORD=your_secure_password
DB_DATABASE=cmrs_classifier
```

### ❌ **Old Format (Single URL)**
```bash
# Legacy format (no longer required)
POSTGRES_URL=postgresql+asyncpg://postgres:password@localhost:5432/cmrs_classifier
```

## Benefits of New Configuration

1. **🔧 Easier Management**: Individual variables are easier to manage in different environments
2. **🔒 Better Security**: Passwords can be injected separately from other config
3. **🐳 Docker Friendly**: Works better with container orchestration
4. **🔄 Backward Compatible**: Legacy URLs are still parsed if needed
5. **📊 Environment Specific**: Easy to override individual components per environment

## Migration Steps

### For DevOps Teams

1. **Update Environment Files**:
   ```bash
   # Instead of:
   POSTGRES_URL=postgresql+asyncpg://user:pass@host:port/db
   
   # Use:
   DB_TYPE=postgresql+asyncpg
   DB_HOST=host
   DB_PORT=port
   DB_USERNAME=user
   DB_PASSWORD=pass
   DB_DATABASE=db
   ```

2. **Docker Compose**: Already updated in `docker-compose.prod.yml`
3. **Kubernetes**: Update your deployment YAML files
4. **CI/CD**: Update your pipeline environment variable configuration

### For Developers

1. **Local Development**: Update your `.env` file:
   ```bash
   DB_TYPE=postgresql+asyncpg
   DB_HOST=127.0.0.1
   DB_PORT=5431
   DB_USERNAME=postgres
   DB_PASSWORD=password123
   DB_DATABASE=db-test
   ```

2. **Testing**: The test suite supports both formats

## Environment Variable Reference

### Required Database Variables
| Variable | Description | Example |
|----------|-------------|---------|
| `DB_TYPE` | Database driver/type | `postgresql+asyncpg` |
| `DB_HOST` | Database hostname | `localhost` or `postgres` |
| `DB_PORT` | Database port | `5432` |
| `DB_USERNAME` | Database username | `postgres` |
| `DB_PASSWORD` | Database password | `secure_password` |
| `DB_DATABASE` | Database name | `cmrs_classifier` |

### Environment-Specific Examples

#### Local Development
```bash
DB_HOST=127.0.0.1
DB_PORT=5431
DB_DATABASE=db-test
```

#### Docker Development
```bash
DB_HOST=postgres
DB_PORT=5432
DB_DATABASE=cmrs_classifier
```

#### Production
```bash
DB_HOST=prod-postgres.example.com
DB_PORT=5432
DB_USERNAME=app_user
DB_PASSWORD=${VAULT_DB_PASSWORD}  # From secret management
DB_DATABASE=cmrs_classifier_prod
```

#### Kubernetes
```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: cmrs-classifier-config
data:
  DB_TYPE: "postgresql+asyncpg"
  DB_HOST: "postgres-service"
  DB_PORT: "5432"
  DB_USERNAME: "postgres"
  DB_DATABASE: "cmrs_classifier"
---
apiVersion: v1
kind: Secret
metadata:
  name: cmrs-classifier-secret
data:
  DB_PASSWORD: <base64-encoded-password>
```

## Backward Compatibility

The system still supports the legacy `POSTGRES_URL` format for backward compatibility:

1. **Priority Order**:
   - Individual variables (DB_HOST, DB_PORT, etc.) take precedence
   - Legacy POSTGRES_URL is used if individual variables are not set

2. **Migration Period**: Both formats work during transition

3. **Automatic Parsing**: Legacy URLs are automatically parsed into components

## Validation

To verify your configuration is working:

```bash
# Test database connection
docker exec cmrs-classifier-api python -c "
from core.config import config
print(f'Database URL: {config.database_url}')
"

# Check environment variables
docker exec cmrs-classifier-api env | grep -E "^DB_"
```

## Troubleshooting

### Common Issues

1. **Missing Variables**: Ensure all required DB_* variables are set
   ```bash
   # Check variables
   env | grep -E "^DB_" | sort
   ```

2. **Wrong Port**: Ensure DB_PORT is an integer
   ```bash
   DB_PORT=5432  # ✅ Correct
   DB_PORT="5432"  # ❌ Will cause issues in some contexts
   ```

3. **Connection Refused**: Verify host and port
   ```bash
   # Test connection manually
   psql -h $DB_HOST -p $DB_PORT -U $DB_USERNAME -d $DB_DATABASE
   ```

### Debug Commands

```bash
# View computed database URL
docker exec cmrs-classifier-api python -c "
from core.config import config; 
print('Individual vars:', config.DB_HOST, config.DB_PORT, config.DB_DATABASE);
print('Computed URL:', config.database_url)
"

# Test database connectivity
docker exec cmrs-classifier-api python -c "
import asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from core.config import config
async def test():
    engine = create_async_engine(config.database_url)
    async with engine.connect() as conn:
        result = await conn.execute('SELECT 1')
        print('Database connection successful!')
    await engine.dispose()
asyncio.run(test())
"
```

## Next Steps

1. **Update your environment configuration** using the new individual variables
2. **Test thoroughly** in development environment
3. **Deploy to staging** for validation
4. **Roll out to production** once validated

For questions or issues, contact the development team or create an issue in the project repository.