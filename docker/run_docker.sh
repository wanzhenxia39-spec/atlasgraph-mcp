#!/bin/sh
set -eu
# Prepare config/config.yaml and a compatible local image before running.
TASK_PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
TASK_RAG_IMAGE=${RAG_IMAGE:-atlasgraph-mcp:local}
mkdir -p "$TASK_PROJECT_DIR/logs" "$TASK_PROJECT_DIR/upload"
docker run --rm --init \
  --cpus "${RAG_CPUS:-2}" --memory "${RAG_MEMORY:-4g}" --memory-swap "${RAG_MEMORY:-4g}" \
  --pids-limit "${RAG_PIDS:-512}" --cap-drop ALL --security-opt no-new-privileges:true \
  --network "${RAG_NETWORK:-bridge}" \
  --name atlasgraph-mcp \
  -p "${RAG_BIND:-127.0.0.1}:21032:21032" \
  -e PYTHONPATH=/root/rag/src \
  -v "$TASK_PROJECT_DIR/config:/root/rag/config:ro" \
  -v "$TASK_PROJECT_DIR/logs:/root/rag/logs" \
  -v "$TASK_PROJECT_DIR/upload:/root/rag/upload" \
  -w /root/rag \
  --entrypoint python \
  "$TASK_RAG_IMAGE" src/rag/service/service.py --rag_config config/config.yaml
