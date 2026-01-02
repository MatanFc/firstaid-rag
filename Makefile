.PHONY: help build up down logs shell index query info clean

help:
	@echo "Available commands:"
	@echo "  build     - Build the Docker image"
	@echo "  up        - Start all services"
	@echo "  down      - Stop all services"
	@echo "  logs      - Show logs"
	@echo "  shell     - Open shell in the service container"
	@echo "  index     - Index the dataset"
	@echo "  query     - Query the RAG system (usage: make query QUERY='your question')"
	@echo "  info      - Show collection info"
	@echo "  clean     - Remove containers, images, and volumes"

build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f

shell:
	docker compose exec firstaid-rag bash

index:
	docker compose exec firstaid-rag python main.py index --recreate

query:
	docker compose exec firstaid-rag python main.py query "$(QUERY)"

info:
	docker compose exec firstaid-rag python main.py info

clean:
	docker compose down -v --rmi all
