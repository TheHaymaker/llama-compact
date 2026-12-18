#!/usr/bin/env python3
"""Stub OpenAI-compatible backend for testing the compaction proxy.
Records the last received payload at GET /last."""
import json
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI()
LAST = {"payload": None}


@app.get("/props")
def props():
    return {"n_ctx": 16384}


@app.post("/v1/chat/completions")
async def completions(request: Request):
    body = await request.json()
    LAST["payload"] = body
    msgs = body.get("messages", [])
    # echo-ish behavior: summarize request by noting message count
    text = f"stub reply (received {len(msgs)} messages)"
    if body.get("stream"):
        async def gen():
            chunk = {"id": "chatcmpl-stub", "object": "chat.completion.chunk",
                     "choices": [{"delta": {"content": text}, "index": 0}]}
            yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return JSONResponse({
        "id": "chatcmpl-stub", "object": "chat.completion",
        "choices": [{"message": {"role": "assistant", "content": text}, "index": 0,
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
    })


@app.get("/last")
def last():
    return LAST["payload"]