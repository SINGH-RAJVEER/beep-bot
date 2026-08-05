import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from slm.inference import Detoxifier

ADAPTER_PATH = os.getenv("ADAPTER_PATH", "output/bart-detox-childfriendly/final_adapter")
DICT_PATH = os.getenv("DICT_PATH", "data/euphemism_dict.json")
BASE_MODEL = os.getenv("BASE_MODEL", "facebook/bart-base")

detoxifier: Detoxifier | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global detoxifier
    print(f"Loading Beep Bot model from {ADAPTER_PATH} ...")
    detoxifier = Detoxifier(
        adapter_path=ADAPTER_PATH,
        euphemism_dict_path=DICT_PATH,
        base_model=BASE_MODEL,
    )
    print("Model ready.")
    yield
    detoxifier = None

app = FastAPI(title="Beep Bot Compiler", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

class DetoxifyRequest(BaseModel):
    text: str

class DetoxifyResponse(BaseModel):
    original: str
    detoxified: str

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": detoxifier is not None}

@app.post("/api/detoxify", response_model=DetoxifyResponse)
async def detoxify(req: DetoxifyRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    if detoxifier is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    cleaned = detoxifier.detoxify(req.text)
    return DetoxifyResponse(original=req.text, detoxified=cleaned)
