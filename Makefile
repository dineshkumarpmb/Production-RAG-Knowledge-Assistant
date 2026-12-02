# Shortcuts for scripts/rag (docs/runbook.md). Without make: ./scripts/rag <command>.
RAG := ./scripts/rag

.PHONY: help up up-hosted up-gpu up-observability down status logs seed seed-sample \
        eval-retrieval eval-answers backup migrate migrations rollback reset psql shell check

help:
	@$(RAG) help

up:                ## build and start with local models; waits until healthy
	$(RAG) up --local
up-hosted:         ## start with hosted Voyage models (needs VOYAGE_API_KEY)
	$(RAG) up --hosted
up-gpu:            ## start with local models on an NVIDIA GPU
	$(RAG) up --gpu
up-observability:  ## also start Jaeger, Prometheus and Grafana
	$(RAG) up --observability
down:
	$(RAG) down
status:
	$(RAG) status
logs:              ## make logs s=worker
	$(RAG) logs $(s)

seed:              ## the 68-document evaluation corpus with demo users (long)
	$(RAG) seed
seed-sample:       ## the 4-document sample with demo users (a minute)
	$(RAG) seed --sample

eval-retrieval:    ## make eval-retrieval args="--split dev"
	$(RAG) eval retrieval $(args)
eval-answers:      ## needs ANTHROPIC_API_KEY; prints a cost estimate first
	$(RAG) eval answers $(args)

backup:
	$(RAG) backup
migrate:
	$(RAG) migrate
migrations:
	$(RAG) migrations
rollback:          ## make rollback to=-1
	$(RAG) rollback $(to)
reset:             ## delete data, keep the downloaded models
	$(RAG) reset
psql:
	$(RAG) psql
shell:
	$(RAG) shell

check:             ## the CI checks, locally (no Docker needed)
	cd backend && ruff check . && ruff format --check . && mypy app && pytest -q
	cd frontend && npm run typecheck && npm test && npm run build
