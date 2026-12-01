# Convenience wrappers; the plain docker compose commands are the documented interface.
.PHONY: up down test logs benchmark
up:
	docker compose up --build -d
down:
	docker compose down -v
test:
	docker compose run --rm tests
logs:
	docker compose logs -f engine
benchmark:
	docker compose run --rm benchmark
