# CMRS Classifier Docker Deployment Guide

This guide covers deploying the CMRS Classifier using Docker containers.

## Quick Start

### Development Environment
```bash
# Clone the repository
git clone <repository-url>
cd cmrs-classifier

# Copy environment file and configure
cp .env.docker .env
# Edit .env with your actual API keys and configuration

# Start development environment
docker-compose up --build

# Access services:
# - API: http://localhost:8000
# - API Docs: http://localhost:8000/docs
# - Flower (optional): http://localhost:5555
```

### Production Environment
```bash
# Use production compose file
docker-compose -f docker-compose.prod.yml up --build -d

# Run migrations
docker-compose -f docker-compose.prod.yml --profile migration up migrate

# Monitor with Flower (optional)
docker-compose -f docker-compose.prod.yml --profile monitoring up -d flower
```

## Architecture

The application consists of these services:

- **API Server** (`api`): FastAPI application serving REST endpoints
- **Celery Worker** (`worker`): Background task processor for S3 classification
- **PostgreSQL** (`postgres`): Primary database
- **Redis** (`redis`): Message broker and cache
- **Flower** (`flower`): Celery monitoring (optional)
- **Migration** (`migrate`): Database migration service

## Configuration

### Required Environment Variables

Copy `.env.docker` to `.env` and set these required variables:

```bash
# Database Configuration (Individual Components)
DB_TYPE=postgresql+asyncpg
DB_HOST=postgres                    # Use 'localhost' for local development
DB_PORT=5432
DB_USERNAME=postgres
DB_PASSWORD=secure_database_password
DB_DATABASE=cmrs_classifier

# Google Gemini API
GEMINI_API_KEY=your_actual_gemini_api_key_here

# AWS S3 Configuration
AWS_ACCESS_KEY_ID=your_aws_access_key_id
AWS_SECRET_ACCESS_KEY=your_aws_secret_access_key
AWS_S3_BUCKET_NAME=your-s3-bucket-name

# Security (Change in production)
SECRET_KEY=super-secure-secret-key-minimum-32-chars
```

### Optional Configuration

```bash
# Database Options
DB_TYPE=postgresql+asyncpg            # Database driver (default: postgresql+asyncpg)
DB_HOST=postgres                      # Database host
DB_PORT=5432                          # Database port

# Docker PostgreSQL Container (for docker-compose)
POSTGRES_DB=cmrs_classifier           # Database name
POSTGRES_PASSWORD=secure_password     # Database password

# Application
ENVIRONMENT=production                # production/development
DEBUG=0                              # 0=false, 1=true
SHOW_SQL_ALCHEMY_QUERIES=0           # Show SQL queries in logs
AWS_S3_BUCKET_REGION=ap-southeast-1  # S3 region

# JWT
JWT_EXPIRE_MINUTES=1440              # Token expiry (24 hours)
```

## Deployment Commands

### Development
```bash
# Start all services
docker-compose up --build

# Start specific service
docker-compose up api worker

# View logs
docker-compose logs -f api
docker-compose logs -f worker

# Stop services
docker-compose down
```

### Production
```bash
# Deploy production environment
docker-compose -f docker-compose.prod.yml up --build -d

# Run database migrations
docker-compose -f docker-compose.prod.yml --profile migration up migrate

# Scale workers
docker-compose -f docker-compose.prod.yml up --scale worker=3 -d

# View production logs
docker-compose -f docker-compose.prod.yml logs -f

# Stop production environment
docker-compose -f docker-compose.prod.yml down
```

### Health Checks
```bash
# Check API health
curl http://localhost:8000/v1/monitoring/health/

# Check worker health
docker exec cmrs-classifier-worker celery -A worker inspect ping

# Check all container status
docker-compose -f docker-compose.prod.yml ps
```

## API Endpoints

### Classification
- `POST /v1/classification/queue-s3-classification` - Queue S3 file for processing
- `GET /v1/classification/job-status/{job_id}` - Check job status
- `GET /v1/classification/job-results/{job_id}` - Get job results
- `GET /v1/classification/jobs` - List active jobs

### Monitoring
- `GET /v1/monitoring/health/` - API health check
- `GET /docs` - Interactive API documentation

### Example Usage
```bash
# Queue a classification job
curl -X POST http://localhost:8000/v1/classification/queue-s3-classification \
  -F "s3_file_key=uploads/data.xlsx" \
  -F "batch_size=100"

# Check job status
curl http://localhost:8000/v1/classification/job-status/{job_id}

# Get results
curl http://localhost:8000/v1/classification/job-results/{job_id}
```

## Monitoring

### Flower Dashboard
If monitoring profile is enabled, access Flower at:
- URL: http://localhost:5555
- Features: Task monitoring, worker management, real-time updates

### Docker Health Checks
```bash
# Check container health
docker ps --filter "name=cmrs-classifier" --format "table {{.Names}}\\t{{.Status}}"

# View health check logs
docker inspect cmrs-classifier-api --format='{{json .State.Health}}'
```

## Scaling

### Horizontal Scaling
```bash
# Scale API servers
docker-compose -f docker-compose.prod.yml up --scale api=3 -d

# Scale workers
docker-compose -f docker-compose.prod.yml up --scale worker=5 -d
```

### Load Balancer Configuration
For production, place services behind a load balancer:
- API: Multiple instances behind HTTP load balancer
- Workers: Auto-scale based on queue length

## Troubleshooting

### Common Issues

1. **Database Connection Failed**
   ```bash
   # Check postgres health
   docker exec cmrs-classifier-postgres pg_isready -U postgres
   
   # Check connection string in logs
   docker-compose logs api | grep -i postgres
   ```

2. **Worker Not Processing Jobs**
   ```bash
   # Check worker status
   docker exec cmrs-classifier-worker celery -A worker inspect active
   
   # Check Redis connection
   docker exec cmrs-classifier-redis redis-cli ping
   ```

3. **Missing Environment Variables**
   ```bash
   # Validate environment
   docker exec cmrs-classifier-api env | grep -E "(GEMINI|AWS|POSTGRES)"
   ```

### Logs
```bash
# View all logs
docker-compose -f docker-compose.prod.yml logs -f

# Service-specific logs
docker-compose -f docker-compose.prod.yml logs -f api
docker-compose -f docker-compose.prod.yml logs -f worker
docker-compose -f docker-compose.prod.yml logs -f postgres
```

### Database Management
```bash
# Access database
docker exec -it cmrs-classifier-postgres psql -U postgres -d cmrs_classifier

# Run migrations manually
docker exec cmrs-classifier-api alembic upgrade head

# Database backup
docker exec cmrs-classifier-postgres pg_dump -U postgres cmrs_classifier > backup.sql
```

## Security Notes

1. **Change default passwords** in production
2. **Use secrets management** for API keys
3. **Enable SSL/TLS** in production
4. **Restrict network access** using Docker networks
5. **Keep containers updated** regularly

## Performance Tuning

### Worker Concurrency
Adjust based on available CPU cores:
```yaml
# In docker-compose.prod.yml
command: celery -A worker worker -l info --concurrency=4
```

### Database Connections
Configure PostgreSQL for production workload:
```yaml
# Add to postgres environment
POSTGRES_SHARED_BUFFERS: 256MB
POSTGRES_EFFECTIVE_CACHE_SIZE: 1GB
```

### Redis Memory
Configure Redis memory limits:
```yaml
# In docker-compose.prod.yml
command: redis-server --maxmemory 512mb --maxmemory-policy allkeys-lru
```