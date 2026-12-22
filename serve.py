"""A local HTTP API for a trained model.

    python serve.py out/tinystories                  # http://127.0.0.1:8090
    curl -X POST http://127.0.0.1:8090/generate -H "Content-Type: application/json" \
         -d '{"prompt": "Once upon a time", "max_new_tokens": 100}'

Endpoints:
    GET  /health      liveness
    GET  /info        model size, settings and validation loss
    POST /generate    {prompt, max_new_tokens, temperature, top_k, seed} -> {text, tokens}
    POST /tokenize    {text} -> how the tokenizer splits it
"""

from __future__ import annotations

import argparse
import threading

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from generate import generate_text
from tinygpt.checkpoint import load_model


class GenerateRequest(BaseModel):
    prompt: str = ""
    max_new_tokens: int = Field(200, ge=1, le=1000)
    temperature: float = Field(0.8, ge=0.0, le=2.0)
    top_k: int | None = Field(50, ge=1)
    seed: int | None = None


class TokenizeRequest(BaseModel):
    text: str


def create_app(model_dir: str, device: str | None = None) -> FastAPI:
    model, tokenizer, info = load_model(model_dir, device)
    # One request at a time: generation is GPU-bound, and seeding is global.
    lock = threading.Lock()
    app = FastAPI(title="tiny-gpt")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/info")
    def model_info():
        return {
            "model_dir": model_dir,
            "parameters": model.num_params(),
            "config": model.config.to_dict(),
            "tokenizer": tokenizer.kind,
            "step": info.get("iter"),
            "val_loss": info.get("val_loss"),
            "device": str(next(model.parameters()).device),
        }

    @app.post("/generate")
    def generate(req: GenerateRequest):
        with lock:
            if req.seed is not None:
                torch.manual_seed(req.seed)
            try:
                text = generate_text(model, tokenizer, req.prompt, req.max_new_tokens,
                                     req.temperature, req.top_k)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"prompt": req.prompt, "text": text, "tokens": len(tokenizer.encode(text))}

    @app.post("/tokenize")
    def tokenize(req: TokenizeRequest):
        try:
            ids = tokenizer.encode(req.text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ids": ids, "tokens": [tokenizer.decode([i]) for i in ids]}

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--device")
    args = parser.parse_args()
    uvicorn.run(create_app(args.model_dir, args.device), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
