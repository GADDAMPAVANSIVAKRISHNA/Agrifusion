# AgriFusion — Final Installation & Startup Guide (Windows PowerShell)

## 1. Prerequisites
- Windows 10/11 with **Docker Desktop** (Linux containers engine, >=6.7 GiB RAM allocated).
- Repository directory: `C:\OpenFarm\OpenFarm` with an existing configured `.env` (never commit or share `.env`).
- Host Python 3.14 (`C:\Users\Pavan\AppData\Local\Python\pythoncore-3.14-64\python.exe`) with `streamlit 1.62.0` & `plotly 6.9.0` for the Model Performance dashboard.
- Optional host Python 3.11 (`C:\Users\Pavan\AppData\Local\Programs\Python\Python311\python.exe`) for tabular research verification.

## 2. Start the Core 8 Services + Opt-In Isolated AI Worker (`9` Total)
```powershell
Set-Location C:\OpenFarm\OpenFarm
docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference up -d
docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference ps
```
> **Important:** Do **not** pass `--remove-orphans` if starting the core 8 services without `-f docker-compose.ai-inference.yml --profile ai-inference`.

## 3. Start the Core 8 Services Only (Without AI Worker)
```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d
```
The Next.js **AI Soil** tab and FastAPI backend continue operating normally and show the worker badge as offline.

## 4. Start the Streamlit Model Performance Dashboard (`:8501`)
```powershell
.\start_model_performance_dashboard.ps1
```
(Optional flag: `-LegacyV1` opens the preserved v1 `model_evaluation/app.py`.)

## 5. Access URLs
- **Web App:** `http://localhost:3000/en`
- **FastAPI Docs:** `http://localhost:8000/docs` (Health: `/healthz`)
- **Silo (MinIO) Console:** `http://localhost:9001`
- **TiTiler:** `http://localhost:8080`
- **Streamlit Model Performance v2.0:** `http://localhost:8501`

## 6. Clean Shutdown (Preserving All Database Volumes & Data)
```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.ai-inference.yml --profile ai-inference stop
```
Never run `down -v` — that deletes PostgreSQL volumes and all imported SHC/WoSIS/field data.
