# Semantic Search — Full‑Stack Demo (FastAPI + React)

A tiny, resume‑ready demo you can adapt to any data‑science project (search, anomaly detection, uplift, etc.).
Ships with:
- **Backend**: FastAPI (Python), `/search` endpoint using TF‑IDF + cosine (BM25‑ish baseline).
- **Frontend**: React (Vite) single‑page app.
- **Docker Compose** for one‑command local run.

## Quickstart (no Docker)

### Backend
```bash
cd backend
python -m venv .venv && source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload
```

### Frontend
```bash
cd ../frontend
npm install
npm run dev
# open http://localhost:5173 (backend defaults to http://localhost:8000)
```

## One‑command with Docker
```bash
docker compose up --build
# Frontend http://localhost:5173, Backend http://localhost:8000
```

## Customize for your project
- Replace `backend/app.py:/search` logic with your model (e.g., embeddings + cross‑encoder reranker).
- Add endpoints: `/metrics` for offline eval, `/feedback` to capture labels from users.
- Replace `backend/data/docs.json` with your dataset or call `/ingest` to upload docs dynamically.

### Suggested endpoints (common across DS demos)
- `POST /predict` or `POST /search` — main inference API.
- `GET /health` — readiness/liveness.
- `GET /metrics` — returns evaluation metrics JSON.
- `POST /feedback` — capture user labels for learning‑to‑rank or active learning.

## Deployment tips
- **Render** or **Railway**: push this repo and add two services (web for frontend, web for backend).
- **Fly.io**: `fly launch` for each folder; set `VITE_API_URL` for frontend.
- **Heroku**: convert each to a Procfile or serve frontend as static from backend if you prefer.

## Roadmap ideas to look advanced
- Add **conformal calibration** to convert similarity scores into calibrated confidences.
- Swap TF‑IDF with **Sentence‑Transformers** embeddings + **cross‑encoder** reranker.
- Add A/B toggles in the UI and plot **nDCG@k** and **MRR** vs. baseline.
- Log feedback and retrain on hard negatives.
