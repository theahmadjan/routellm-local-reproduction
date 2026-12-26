"""Demo app. Run: .venv/bin/uvicorn app.server:app --port 8000"""
import json
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from router.config import LLM_NAMES, RESULTS
from router.llm import stream
from router.pipeline import RouterPipeline, log_decision, read_decisions

app = FastAPI(title="RouteLLM local prototype")
pipe = RouterPipeline()
RESULTS.mkdir(exist_ok=True)
app.mount("/results", StaticFiles(directory=RESULTS), name="results")


class Ask(BaseModel):
    query: str = Field(min_length=1, max_length=8000)
    alpha: float = Field(ge=0, le=1)


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/api/info")
def info():
    m = pipe.meta
    return {"models": LLM_NAMES, "alpha_for_strong_pct": m["alpha_for_strong_pct"],
            "router": {k: m[k] for k in ("variant", "n_train", "val_acc", "embed_model")}}


@app.post("/api/route")
def route_only(a: Ask):
    """Routing decision without generating an answer."""
    return pipe.decide(a.query, a.alpha)


@app.post("/api/ask")
def ask(a: Ask):
    """Streams NDJSON: one decision event, text events, then one done (or error) event."""
    try:
        d = pipe.decide(a.query, a.alpha)
    except httpx.HTTPError as e:
        raise HTTPException(503, f"Embedding server unavailable: {e}")

    def events():
        yield json.dumps({"type": "decision", **d}) + "\n"
        t, parts, usage, error = time.perf_counter(), [], {}, None
        try:
            for x in stream(d["routed_to"], [{"role": "user", "content": a.query}]):
                if isinstance(x, dict):
                    usage = x
                else:
                    parts.append(x)
                    yield json.dumps({"type": "text", "text": x}) + "\n"
        except (httpx.HTTPError, RuntimeError) as e:
            error = str(e) or type(e).__name__
        rec = {"query": a.query, **d, "response": "".join(parts), **usage,
               "generation_s": round(time.perf_counter() - t, 2), "error": error}
        log_decision(rec)
        yield json.dumps({"type": "error" if error else "done", "error": error, **usage,
                          "generation_s": rec["generation_s"]}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/api/log")
def decisions(limit: int = 50):
    rows = read_decisions()
    weak = sum(r["routed_to"] == "weak" for r in rows)
    return {"total": len(rows), "weak": weak, "strong": len(rows) - weak, "recent": rows[-limit:][::-1]}
