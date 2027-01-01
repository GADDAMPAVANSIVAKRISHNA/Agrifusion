# Isolated Option D Worker Container Prototype — Offline Status

- **Actual Docker Build Status:** **`PENDING_BASE_IMAGE_DOWNLOAD`** (checked via `docker images`; no standalone `python:3.11-slim` / `python:3.12-slim` image is cached locally; existing `openfarm-api`/`openfarm-ml-processor` images were intentionally NOT altered or reused).
- **Production Safety:** Existing `docker-compose.yml` and `docker-compose.dev.yml` were **NOT modified**. Zero containers were replaced or started. Zero `.env` credentials are mounted.
- **Note on `Dockerfile.cpu-worker`:** Remove `|| true` and generate exact wheel SHA-256 hashes (`pip hash` / lockfile) once an approved base image & wheelhouse are available, and choose between dual-container (`worker-py314-torch` + `worker-py311-tabular`) vs single validated image (see `../AGRIFUSION_PINNED_RUNTIME_RECOMMENDATION.md`).

## Proposed Future Offline Smoke Command (Once Approved Base Image Available)
```powershell
docker build -f Dockerfile.cpu-worker -t agrifusion-cpu-worker-proto:0.1.0 ..\..\..\..\..
docker run --rm --network none --read-only --memory 2g --cpus 1.0 `
  -v C:\OpenFarm\OpenFarm\services\api\model_development:/models_ro:ro `
  agrifusion-cpu-worker-proto:0.1.0
```
