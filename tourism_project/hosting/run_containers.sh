#!/usr/bin/env bash
# run_containers.sh
# Step 4 of the pipeline: build the backend (Flask API) and frontend (Streamlit UI) images and run them
# as two separate containers on one Docker network (GitHub Codespace / GitHub Actions runner).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="${SCRIPT_DIR}/../deployment"
NETWORK="tourism-net"
BACKEND="tourism-backend"
FRONTEND="tourism-frontend"

# 1. Docker network (containers on it can reach each other by container name)
docker network inspect "${NETWORK}" >/dev/null 2>&1 || docker network create "${NETWORK}"

# 2. Remove old containers from a previous run
docker rm -f "${BACKEND}" "${FRONTEND}" >/dev/null 2>&1 || true

# 3. Build the images
docker build -t "${BACKEND}"  "${DEPLOY_DIR}/backend"
docker build -t "${FRONTEND}" "${DEPLOY_DIR}/frontend"

# 4. Run the containers
docker run -d --name "${BACKEND}"  --network "${NETWORK}" -p 7860:7860 "${BACKEND}"
docker run -d --name "${FRONTEND}" --network "${NETWORK}" -p 8501:8501 \
  -e BACKEND_URL="http://${BACKEND}:7860" "${FRONTEND}"

# 5. Wait until the API is up
for i in $(seq 1 30); do
  if curl -sf http://localhost:7860/health >/dev/null; then
    echo "Backend is up:   http://localhost:7860"
    echo "Frontend is up:  http://localhost:8501"
    docker ps --filter "name=tourism-"
    exit 0
  fi
  sleep 2
done
echo "Backend did not become healthy - logs:"; docker logs "${BACKEND}"; exit 1
