#!/usr/bin/env bash
# Reset the streaming stack to an empty state (topics, consumer offsets, Redis state).
set -euo pipefail
docker compose stop worker
docker compose exec -T redpanda rpk topic delete txns scores alerts >/dev/null 2>&1 || true
docker compose exec -T redis redis-cli FLUSHALL >/dev/null
docker compose run --rm topics >/dev/null
docker compose up -d worker
