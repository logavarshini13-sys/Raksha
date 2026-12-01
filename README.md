# DISASTER-X
**Agentic Generative AI-Powered Disaster Intelligence & Emergency Response Framework**  
*Initial Geographic Scope: Greater Chennai Corporation (GCC), Tamil Nadu, India | Positioning: ISRO NavIC + Multi-GNSS*

## Architecture Overview
DISASTER-X integrates multi-temporal satellite EO (Google Earth Engine Sentinel-1/2, Landsat, ISRO Bhuvan), chunked UAV video & computer vision inference, NavIC/GNSS camera-to-ground georeferencing, flood-aware Chennai road-network routing, and an 11-agent LangGraph orchestration + RAG framework backed by PostgreSQL/PostGIS and pgvector.

## Local Development Quickstart
1. Create a Python 3.11+ virtual environment (Python 3.11/3.12 recommended for full geospatial/CV wheel support):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -e ".[dev]"
   ```
2. Copy `.env.example` to `.env` and set secrets/tokens as needed.
3. Run backend tests:
   ```powershell
   python -m pytest
   ```
4. Run the FastAPI backend:
   ```powershell
   uvicorn app.main:app --app-dir backend --reload --port 8000
   ```
5. Frontend (`frontend/`, requires Node.js 20 LTS):
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
