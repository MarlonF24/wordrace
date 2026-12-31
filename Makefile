.PHONY: dev docker-dev

# Use the database configured for host applications in the repository .env file.
dev:
	./scripts/dev.sh

# Compose starts PostgreSQL, web, search and evaluation processing. Caddy serves deployment traffic.
docker-dev:
	docker compose up --build db nextjs_app search_agent_app nextjs_evaluations
