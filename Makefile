.PHONY: dev docker-dev

# Use the database configured for host applications in the repository .env file.
dev:
	./scripts/dev.sh

# Compose starts PostgreSQL and both apps. Caddy is only needed for deployment.
docker-dev:
	docker compose up --build db nextjs_app search_agent_app
