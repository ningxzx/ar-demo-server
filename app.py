from __future__ import annotations

import os
import time

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from matcher import SpotMatcher

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
matcher = SpotMatcher(BASE_DIR)

app = FastAPI(title="AR Demo 景点识别服务", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"ok": True, "templates": len(matcher.templates)}


@app.get("/api/spots")
def list_spots():
    return {"spots": matcher.list_spots()}


@app.post("/api/reload")
def reload_spots():
    count = matcher.reload()
    return {"ok": True, "templates": count, "spots": matcher.list_spots()}


@app.post("/api/recognize")
async def recognize(file: UploadFile = File(...), mode: str = Form("scan")):
    t0 = time.perf_counter()
    data = await file.read()
    result = matcher.recognize_bytes(data, fast=(mode == "track"))
    result["elapsedMs"] = round((time.perf_counter() - t0) * 1000, 1)
    return result
