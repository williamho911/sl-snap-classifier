# Build configuration
# -------------------

APP_NAME := `sed -n 's/^ *name.*=.*"\([^"]*\)".*/\1/p' pyproject.toml`
APP_VERSION := `sed -n 's/^ *version.*=.*"\([^"]*\)".*/\1/p' pyproject.toml`
GIT_REVISION = `git rev-parse HEAD`

# Introspection targets
# ---------------------

.PHONY: help
help: header targets

.PHONY: header
header:
	@echo "\033[34mEnvironment\033[0m"
	@echo "\033[34m---------------------------------------------------------------\033[0m"
	@printf "\033[33m%-23s\033[0m" "APP_NAME"
	@printf "\033[35m%s\033[0m" $(APP_NAME)
	@echo ""
	@printf "\033[33m%-23s\033[0m" "APP_VERSION"
	@printf "\033[35m%s\033[0m" $(APP_VERSION)
	@echo ""
	@printf "\033[33m%-23s\033[0m" "GIT_REVISION"
	@printf "\033[35m%s\033[0m" $(GIT_REVISION)
	@echo "\n"

.PHONY: targets
targets:
	@echo "\033[34mDevelopment Targets\033[0m"
	@echo "\033[34m---------------------------------------------------------------\033[0m"
	@perl -nle'print $& if m{^[a-zA-Z_-]+:.*?## .*$$}' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-22s\033[0m %s\n", $$1, $$2}'

# Development targets
# -------------

.PHONY: install
install: ## Install dependencies
	poetry install

.PHONY: run
run: start

.PHONY: start
start: ## Starts the server
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))

	poetry run python main.py

.PHONY: migrate
migrate: ## Run the migrations
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))

	poetry run alembic upgrade head

.PHONY: rollback
rollback: ## Rollback migrations one level
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))

	poetry run alembic downgrade -1

.PHONY: reset-database
reset-database: ## Rollback all migrations
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))

	poetry run alembic downgrade base

.PHONY: generate-migration
generate-migration: ## Generate a new migration
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))

	@read -p "Enter migration message: " message; \
	poetry run alembic revision --autogenerate -m "$$message"

.PHONY: worker
worker: ## Start celery worker for classification tasks
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))

	poetry run celery -A worker worker -l info --concurrency=20 --queues=classification-queue,test-queue,ama-queue

.PHONY: celery-worker
celery-worker: worker ## Alias for worker command

.PHONY: start-all
start-all: ## Start both API and Celery worker (using supervisord)
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))

	mkdir -p logs
	poetry run supervisord -c supervisord.conf

.PHONY: stop-all
stop-all: ## Stop supervisord and all managed processes
	poetry run supervisorctl -c supervisord.conf shutdown || true

# Check, lint and format targets
# ------------------------------

.PHONY: check
check: check-format lint

.PHONY: check-format
check-format: ## Dry-run code formatter
	poetry run black ./ --check
	poetry run isort ./ --profile black --check

.PHONY: lint
lint: ## Run linter
	poetry run pylint ./api ./app ./core

.PHONY: format
format: ## Run code formatter
	poetry run black ./
	poetry run isort ./ --profile black

.PHONY: check-lockfile
check-lockfile: ## Compares lock file with pyproject.toml
	poetry lock --check

.PHONY: test
test: ## Run the test suite
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))

	poetry run pytest -vv -s --cache-clear ./

# Migration targets
# -----------------

.PHONY: migrate-sqlite
migrate-sqlite: ## Migrate data from SQLite to PostgreSQL
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))

	poetry run python scripts/migrate_sqlite_to_postgres.py

.PHONY: migrate-sqlite-dry
migrate-sqlite-dry: ## Dry run migration (no data inserted)
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))

	DRY_RUN=true poetry run python scripts/migrate_sqlite_to_postgres.py

# OpenSearch targets
# ------------------
# Multi-tenant support: Use TENANT=<slug> to specify tenant
# Example: make opensearch-sync TENANT=acme-corp

.PHONY: opensearch-up
opensearch-up: ## Start OpenSearch containers
	docker-compose up -d opensearch opensearch-dashboards

.PHONY: opensearch-down
opensearch-down: ## Stop OpenSearch containers
	docker-compose stop opensearch opensearch-dashboards

.PHONY: opensearch-sync
opensearch-sync: ## Sync PostgreSQL data to OpenSearch (requires TENANT=<slug>)
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))
ifndef TENANT
	$(error TENANT is required. Usage: make opensearch-sync TENANT=acme-corp)
endif
	poetry run python scripts/sync_to_opensearch.py --tenant $(TENANT)

.PHONY: opensearch-sync-dataset
opensearch-sync-dataset: ## Sync specific dataset (requires TENANT=<slug> DATASET=<name>)
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))
ifndef TENANT
	$(error TENANT is required. Usage: make opensearch-sync-dataset TENANT=acme-corp DATASET="My Dataset")
endif
ifndef DATASET
	$(error DATASET is required. Usage: make opensearch-sync-dataset TENANT=acme-corp DATASET="My Dataset")
endif
	poetry run python scripts/sync_to_opensearch.py --tenant $(TENANT) --dataset "$(DATASET)"

.PHONY: opensearch-sync-recreate
opensearch-sync-recreate: ## Recreate index and sync all data (requires TENANT=<slug>)
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))
ifndef TENANT
	$(error TENANT is required. Usage: make opensearch-sync-recreate TENANT=acme-corp)
endif
	poetry run python scripts/sync_to_opensearch.py --tenant $(TENANT) --recreate

.PHONY: opensearch-count
opensearch-count: ## Show document counts (requires TENANT=<slug>)
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))
ifndef TENANT
	$(error TENANT is required. Usage: make opensearch-count TENANT=acme-corp)
endif
	poetry run python scripts/sync_to_opensearch.py --tenant $(TENANT) --count

.PHONY: opensearch-list-tenants
opensearch-list-tenants: ## List all tenant indexes in OpenSearch
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))

	poetry run python scripts/sync_to_opensearch.py --list-tenants

.PHONY: opensearch-create-index
opensearch-create-index: ## Create OpenSearch index for tenant (requires TENANT=<slug>)
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))
ifndef TENANT
	$(error TENANT is required. Usage: make opensearch-create-index TENANT=acme-corp)
endif
	poetry run python scripts/create_tenant_index.py --tenant $(TENANT)

.PHONY: opensearch-recreate-index
opensearch-recreate-index: ## Recreate OpenSearch index for tenant (requires TENANT=<slug>)
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))
ifndef TENANT
	$(error TENANT is required. Usage: make opensearch-recreate-index TENANT=acme-corp)
endif
	poetry run python scripts/create_tenant_index.py --tenant $(TENANT) --recreate

.PHONY: opensearch-check-index
opensearch-check-index: ## Check OpenSearch index status for tenant (requires TENANT=<slug>)
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))
ifndef TENANT
	$(error TENANT is required. Usage: make opensearch-check-index TENANT=acme-corp)
endif
	poetry run python scripts/create_tenant_index.py --tenant $(TENANT) --check

.PHONY: opensearch-delete-dataset
opensearch-delete-dataset: ## Delete OpenSearch docs by dataset_id (requires TENANT=<slug> DATASET_ID=<id>)
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))
ifndef TENANT
	$(error TENANT is required. Usage: make opensearch-delete-dataset TENANT=acme-corp DATASET_ID=123)
endif
ifndef DATASET_ID
	$(error DATASET_ID is required. Usage: make opensearch-delete-dataset TENANT=acme-corp DATASET_ID=123)
endif
	poetry run python scripts/delete_os_by_dataset.py $(TENANT) $(DATASET_ID)

.PHONY: opensearch-health
opensearch-health: ## Check OpenSearch cluster health
	curl -s http://localhost:9200/_cluster/health?pretty

# Data fix targets
# ----------------

.PHONY: fix-sentiment
fix-sentiment: ## Fix missing main_sentiment (dry run)
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))

	poetry run python scripts/fix_missing_main_sentiment.py

.PHONY: fix-sentiment-apply
fix-sentiment-apply: ## Fix missing main_sentiment (apply changes)
	$(eval include .env)
	$(eval export $(sh sed 's/=.*//' .env))

	poetry run python scripts/fix_missing_main_sentiment.py --apply
