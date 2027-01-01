# `agrifusion_inference_engine` Local CLI & Python Guide (Offline Experimental Only)

```powershell
python -m agrifusion_inference_engine registry
python -m agrifusion_inference_engine verify-integrity
python -m agrifusion_inference_engine check-load --model-id S6_D01_ph_clean
python -m agrifusion_inference_engine worker-smoke
```

No HTTP server, no Redis connection, no database writes, and no production predictions are exposed.
