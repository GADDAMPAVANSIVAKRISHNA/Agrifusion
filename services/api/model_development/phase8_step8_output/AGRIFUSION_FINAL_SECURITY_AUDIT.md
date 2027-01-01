# AgriFusion — Final Security & Privacy Audit

## 1. Verified Security Controls
| Control Domain | Status | Verified Evidence |
|---|---|---|
| Authentication & Org Scoping | **PASS** | Missing/forged JWT → `401`; missing `X-Org-Id` → `400`; wrong org → `403`; cross-org GET/POST → `404` |
| Role-Based Access Control (RBAC) | **PASS** | Viewer `POST` → `403`; Viewer `GET` → `200`; `owner`/`admin`/`member` authorized |
| Input Validation & DoS Limits | **PASS** | Invalid `model_id`, invalid `input_mode`, or extra fields → `422`; `slowapi` rate limit `10/min` on POST; idempotency conflict → `409` |
| External Data Privacy Protection | **PASS** | `input_mode="live_gee_blocked"` hard-rejected with HTTP `403` (`GEE_EXTRACTION_AUTHORIZATION_REQUIRED`); Redis envelopes carry zero GPS, JWTs, secrets, or filesystem paths |
| Database Integrity Constraints | **PASS** | Alembic `0020` adds 4 `CheckConstraint`s forcing `experimental_only=true`, `production_serving_authorized=false`, `confidence_score IS NULL`, and prediction interval bounds `IS NULL` |
| Container Isolation (`ai-soil-inference`) | **PASS** | Non-root `10001:10001`, `read_only: true` (`EROFS 30`), `cap_drop: [ALL]`, `no-new-privileges: true`, zero exposed ports, `mem_limit: 2g`, `cpus: 1.0` |
| Mount Least Privilege | **PASS** | Frozen artifacts mounted `:ro`; **zero** `.env`, **zero** `data/`, **zero** `phase7_step4_output/` confirmatory labels mounted into worker |
| Artifact Tamper Protection | **PASS** | Pre-load SHA-256 verification rejects mutated model weights/preprocessors; `16/16` suites verified |
| Secret Hygiene | **PASS** | Zero `.env` secrets, OAuth credentials, JWT signing keys, or private field coordinates printed or committed in Step 8 reports |

## 2. Hardening Follow-Ups (Deferred — Non-Blocking for Research Demo)
1. **Unused CUDA Wheel Directory:** `xgboost 3.2.0` Linux wheel transitively installed `nvidia-nccl-cu12 2.32.7` (`416.6 MiB` unused dir; `cuda_available: False`). Pin/strip only if a future regression-verified rebuild re-confirms `0.0` exact numerical parity.
2. **Minor `scikit-learn` Patch Warning:** Worker `1.9.0` vs training `1.9.1` emits `InconsistentVersionWarning` (verified `0.0` exact diff). Align wheel version only in a future authorized parity-checked rebuild.
3. **Host `.dockerignore` Recommendation:** Frontend root lacked `.dockerignore` (uploading >824 MB during naive builds); Step 7 used a clean staged `9.93 MB` context. Adding a repo-root `.dockerignore` is recommended before future CI/CD automation.
4. **TLS / Reverse Proxy:** Local demonstration binds `localhost` HTTP (`:3000`, `:8000`, `:8501`). Any multi-user internet deployment requires HTTPS termination, secure cookie flags, centralized secret rotation, and network segmentation.
