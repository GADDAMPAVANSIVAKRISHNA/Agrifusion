# Inference Error Handling & Failure Taxonomy

- `ArtifactSecurityError`: unregistered model, path traversal, symlink escape, bad extension, SHA-256 mismatch, runtime mismatch, param-count mismatch.
- `SchemaValidationError`: missing/unexpected/duplicate/misordered predictors, prohibited target/GPS/ID columns, infinite values.
- `JobValidationError`: invalid request ID, duplicate ID, unsafe `fixture_ref` path, unsupported contract/schema version, `execution_mode != "offline_experimental"`, oversized payload (`>1 MiB`), extra unexpected payload keys.
- Subprocess timeout / handler crash: cleanly returns `TIMED_OUT` / `FAILED` without crashing worker loop.
