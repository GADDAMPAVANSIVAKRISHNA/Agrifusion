# AI Soil API & Worker Security Verification Report

| Security Control | Test / Probe | Result |
|---|---|---|
| Unauthenticated `GET /v1/ai-soil/models` | No `Authorization` header | `401` |
| Unauthenticated `POST /v1/fields/{id}/ai-soil-predictions` | No `Authorization` header | `401` |
| Forged JWT | Invalid signature token | `401` |
| Missing org header | Valid JWT, no `X-Org-Id` | `400` |
| Wrong org membership | Org B JWT + Org A `X-Org-Id` | `403` |
| RBAC viewer write block | Viewer JWT `POST` | `403` (`GET` = `200`) |
| Cross-org field/prediction read/write | Org B JWT targeting Org A field/prediction | `404` |
| Allowlisted model enforcement | `model_id="bad_model_xyz"` | `422` |
| Extra injected payload key | `extra="forbid"` (`evil: 1`) | `422` |
| External GEE privacy gate | `input_mode="live_gee_blocked"` | `403` (`GEE_EXTRACTION_AUTHORIZATION_REQUIRED`) |
| Idempotency & conflict | Same key → same job; cross-field key reuse | `202` same ID / `409` |
| Worker invalid Redis payload | `execution_mode="production"` missing keys | `job_rejected` logged, dropped |
| Container isolation | `uid`/`gid`, `RO FS`, `.env`, `data/`, `phase7` | `10001:10001`, `EROFS (30)`, all `False` |
| DB scientific guardrails | Direct insert `prod_auth=true, conf=99.0` | `CheckViolation` rejected |
