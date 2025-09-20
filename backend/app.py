from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from pathlib import Path
import orjson
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Semantic Search Demo", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_PATH = Path(__file__).parent / "data" / "docs.json"

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    rerank: bool = False 

class FeedbackRequest(BaseModel):
    query: str
    doc_id: str
    relevant: bool

class Doc(BaseModel):
    id: str
    title: str
    text: str

class SearchResult(BaseModel):
    doc_id: str
    title: str
    score: float
    snippet: str

class SearchResponse(BaseModel):
    results: List[SearchResult]
    meta: Dict[str, Any]

CORPUS: List[Doc] = [] 
_VECT = None
_MATRIX = None

def load_docs() -> List[Doc]:
    if not DATA_PATH.exists():
        return []
    with open(DATA_PATH, "rb") as f:
        raw = orjson.loads(f.read())
    out = [Doc(**d) for d in raw]

    
    return out

def build_index(docs: List[Doc]):
    global _VECT, _MATRIX
    texts = [d.title + " " + d.text for d in docs]
    _VECT = TfidfVectorizer(stop_words="english")
    _MATRIX = _VECT.fit_transform(texts)

@app.on_event("startup")
def _startup():
    global CORPUS
    CORPUS = load_docs()
    if CORPUS:
        build_index(CORPUS)

@app.get("/health")
def health():


    return {"status": "ok", "docs": len(CORPUS)}

@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    if _VECT is None or _MATRIX is None:
        raise HTTPException(status_code=500, detail="Index not built.")
    q_vec = _VECT.transform([req.query])
    sims = cosine_similarity(q_vec, _MATRIX).ravel()
    top_idx = sims.argsort()[::-1][:req.top_k]
    results: List[SearchResult] = []
    for i in top_idx:
        d = CORPUS[i]
        score = float(sims[i])
        snippet = d.text[:180] + ("…" if len(d.text) > 180 else "")
        results.append(SearchResult(doc_id=d.id, title=d.title, score=score, snippet=snippet))
    meta = {"query": req.query, "top_k": req.top_k, "rerank": req.rerank}
    
    
    return SearchResponse(results=results, meta=meta)

@app.post("/feedback")
def feedback(req: FeedbackRequest):
    
    return {"ok": True, "saved": req.model_dump()}

@app.post("/ingest")
def ingest(new_docs: List[Doc]):
    global CORPUS
    CORPUS.extend(new_docs)
    uniq: Dict[str, Doc] = {d.id: d for d in CORPUS}
    CORPUS = list(uniq.values())
    build_index(CORPUS)


    payload = [d.model_dump() for d in CORPUS]
    DATA_PATH.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2))
    
    
    return {"ok": True, "count": len(CORPUS)}
