.PHONY: dev docker-dev

# Use the database configured for host applications in the repository .env file.
dev:
	./scripts/dev.sh

# Start the game and its private dashboard. Only production uses Caddy.
docker-dev:
	docker compose up --build db nextjs_app search_agent_app game_history_worker prometheus grafana
