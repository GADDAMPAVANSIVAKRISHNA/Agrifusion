# Worker Prototype Security Report

- Least-privilege container spec: non-root UID/GID `10001:10001`, read-only root filesystem, read-only `/models_ro` mount, no credentials/env files mounted, `--network none` offline smoke config.
- Strict allowlist job contract rejects path traversal, arbitrary executable keys, unknown models, duplicate IDs, oversized payloads (`>1 MiB`), and unapproved `production` execution mode.
- Legacy pickle/joblib trust boundary explicitly restricted to SHA-256-verified local artifacts inside isolated subprocesses.
