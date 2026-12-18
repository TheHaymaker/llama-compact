#!/usr/bin/env python3
"""llama-compact — OpenAI-compatible proxy that auto-compacts conversation
history before a small-context backend (llama-server @ 16k) runs out of window.

Contract:
  * Client sends ONLY new messages; the proxy owns history per session.
    Session id travels in the `X-Session-Id` header or a `session_id` field.
  * When the estimated prompt tokens >= threshold * context_window, the proxy
    compacts: older turns are summarized into a structured session-state that
    is carried in the system prompt, recent turns are kept verbatim, and the
    session continues under the same id — effectively a fresh logical context
    seeded with everything that matters.
  * A hard guard drops oldest kept messages if still over budget, so the
    backend window is never exhausted.
  * Sessions and summaries persist to disk and reload on restart.

Endpoints:
  POST /v1/chat/completions   OpenAI-compatible (stream SSE + non-stream)
  POST /v1/compact            force compaction now (body: {session_id?})
  POST /v1/sessions/new       fresh session (body: {from_session?} carries state)
  GET  /v1/sessions           list sessions with token estimates
  GET  /v1/sessions/{id}      full session state + history
  DELETE /v1/sessions/{id}
  GET  /health                backend URL, window, trigger level
"""
import argparse
import json
import os
import re
import uuid
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="llama-compact")

CFG = {
    "backend": "http://127.0.0.1:8080",
    "context_window": 16384,
    "threshold": 0.80,
    "keep_recent": 6,
    "system": "You are a helpful assistant.",
    "data_dir": str(Path.home() / ".llama-compact" / "sessions"),
}

COMPACT_TMPL = (
    "You are a context compactor for an AI assistant session.\n"
    "Condense the conversation below into a compact \"session state\" that lets a "
    "fresh assistant continue seamlessly.\n"
    "Preserve: (1) current goals and tasks, (2) decisions made, (3) key facts, "
    "names, numbers, file paths and code, (4) open questions and next steps, "
    "(5) user constraints and preferences.\n"
    "Omit: pleasantries, redundant or failed attempts, tool-output noise.\n"
    "{prior}"
    "Respond with plain text only, under {budget} tokens (~{words} words).\n\n"
    "Conversation so far:\n{conv}"
)


def est_tokens(msgs):
    """Rough token estimate: ~4 chars/token + per-message overhead.
    Deliberately over-estimates prose slightly so compaction fires early."""
    n = 0
    for m in msgs:
        c = m.get("content") or ""
        if isinstance(c, list):
            c = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
        n += max(1, len(str(c)) // 4) + 4
    return n


def fmt(msg):
    c = msg.get("content") or ""
    if isinstance(c, list):
        c = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
    c = re.sub(r"\s+", " ", str(c)).strip()
    return f"{msg.get('role', '?')}: {c}"


# ---------------------------------------------------------------- sessions

SESSIONS = {}  # in-memory cache; disk is source of truth across restarts


def _path(sid):
    return Path(CFG["data_dir"]) / f"{sid}.json"


def get_or_create(sid):
    if sid:
        p = _path(sid)
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                pass
    s = {
        "id": sid,  # None -> ephemeral (transparent mode: incoming messages are authoritative)
        "created": __import__("time").time(),
        "system": None,          # client override; None -> CFG["system"]
        "messages": [],          # history (no system message)
        "summary": None,         # carried session-state summary
        "compactions": 0,
        "last_compact_at": None,
    }
    if sid:
        SESSIONS[s["id"]] = s
        save(s)
    return s


def save(s):
    if not s.get("id"):
        return  # ephemeral sessions are never persisted
    Path(CFG["data_dir"]).mkdir(parents=True, exist_ok=True)
    _path(s["id"]).write_text(json.dumps(s, indent=1))


def effective_system(s):
    base = s.get("system") or CFG["system"]
    if s.get("summary"):
        base += "\n\n## Session state (carried from earlier in this session)\n" + s["summary"]
    return base


# ---------------------------------------------------------------- backend

async def backend_chat(messages, max_tokens=None, timeout=300.0):
    payload = {"model": "llama-server", "messages": messages}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(f"{CFG['backend']}/v1/chat/completions", json=payload)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


async def compact(s):
    """Summarize old turns into session-state; keep recent turns verbatim."""
    msgs = s["messages"]
    if not msgs:
        return
    keep = CFG["keep_recent"]
    recent = msgs[-keep:] if len(msgs) > keep else list(msgs)
    old = msgs[:-keep] if len(msgs) > keep else []

    prior = s.get("summary")
    prior_section = (
        "An earlier summary exists; merge it and keep still-relevant items:\n"
        + prior + "\n\n" if prior else ""
    )
    conv = "\n".join(fmt(m) for m in old)
    # cap summarization payload at ~60% of the window so compaction itself fits
    conv = conv[-int(CFG["context_window"] * 0.6 * 4):]

    budget = max(256, CFG["context_window"] - est_tokens(recent) - 512)
    prompt = COMPACT_TMPL.format(
        prior=prior_section, budget=budget, words=int(budget * 0.75), conv=conv
    )
    try:
        summary = (await backend_chat(
            [{"role": "system", "content": prompt}], max_tokens=budget)
        ).strip()
    except Exception as e:
        # summarization failed: fall back to dropping old turns entirely
        print(f"[compact] WARN summarization failed ({e}); dropping {len(old)} old messages", flush=True)
        summary = ""
    if summary:
        s["summary"] = summary
        s["compactions"] = s.get("compactions", 0) + 1
        s["last_compact_at"] = __import__("time").time()

    before = est_tokens([{"content": effective_system(s)}] + msgs)
    # hard guard: never exceed the window, even in the worst case
    kept = list(recent)
    head = {"role": "system", "content": effective_system(s)}
    while est_tokens([head] + kept) > CFG["context_window"] * CFG["threshold"] and len(kept) > 1:
        kept = kept[1:]
        head = {"role": "system", "content": effective_system(s)}
    s["messages"] = kept
    save(s)
    print(f"[compact] {(s['id'] or 'adhoc')[:8]}: {len(msgs)} msgs -> state {before} tok -> "
          f"{est_tokens([head] + kept)} tok, kept {len(kept)} recent", flush=True)


# ---------------------------------------------------------------- passthrough

async def _passthrough_get(path):
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.get(f"{CFG['backend']}{path}")
        return JSONResponse(r.json(), status_code=r.status_code)
    except Exception as e:
        raise HTTPException(502, f"backend unreachable: {e}")


@app.get("/props")
async def props_passthrough():
    """llama-server /props — the built-in UI reads n_ctx from here."""
    return await _passthrough_get("/props")


@app.get("/v1/models")
async def models_passthrough():
    return await _passthrough_get("/v1/models")


# ---------------------------------------------------------------- routes

@app.get("/health")
def health():
    return {
        "status": "ok",
        "backend": CFG["backend"],
        "context_window": CFG["context_window"],
        "threshold": CFG["threshold"],
        "trigger_tokens": int(CFG["context_window"] * CFG["threshold"]),
        "sessions": len(SESSIONS),
    }


@app.post("/v1/chat/completions")
async def chat(request: Request):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "invalid JSON body")
    sid = request.headers.get("x-session-id") or body.get("session_id")
    s = get_or_create(sid)

    new_msgs = body.get("messages") or []
    if new_msgs and new_msgs[0].get("role") == "system":
        s["system"] = new_msgs[0].get("content")
        new_msgs = new_msgs[1:]
    s["messages"].extend(new_msgs)

    compacted = False
    trigger = CFG["context_window"] * CFG["threshold"]
    if est_tokens([{"content": effective_system(s)}] + s["messages"]) >= trigger:
        await compact(s)
        compacted = True

    payload = {
        "model": body.get("model") or "llama-server",
        "messages": [{"role": "system", "content": effective_system(s)}] + s["messages"],
    }
    for k in ("temperature", "top_p", "max_tokens", "stop",
              "presence_penalty", "frequency_penalty"):
        if k in body:
            payload[k] = body[k]

    headers = {"X-Compacted": "1" if compacted else "0"}
    if s.get("id"):
        headers["X-Session-Id"] = s["id"]

    if body.get("stream"):
        payload["stream"] = True
        client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))
        req = client.build_request("POST", f"{CFG['backend']}/v1/chat/completions", json=payload)
        r = await client.send(req, stream=True)
        if r.status_code != 200:
            err = (await r.aread()).decode(errors="replace")[:500]
            await r.aclose()
            await client.aclose()
            raise HTTPException(r.status_code, detail=err)

        async def gen():
            try:
                async for chunk in r.aiter_text():
                    yield chunk
            finally:
                await r.aclose()
                await client.aclose()

        return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)

    async with httpx.AsyncClient(timeout=300.0) as client:
        r = await client.post(f"{CFG['backend']}/v1/chat/completions", json=payload)
        if r.status_code != 200:
            raise HTTPException(r.status_code, detail=r.text[:500])
        return JSONResponse(r.json(), headers=headers)


@app.post("/v1/compact")
async def force_compact(request: Request):
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    sid = request.headers.get("x-session-id") or body.get("session_id")
    s = get_or_create(sid)
    await compact(s)
    return {"session_id": s["id"], "summary": s.get("summary"),
            "compactions": s.get("compactions")}


@app.post("/v1/sessions/new")
async def new_session(request: Request):
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    src = body.get("from_session")
    s = get_or_create(uuid.uuid4().hex)
    if src:
        old = get_or_create(src)
        await compact(old)
        s["summary"] = old.get("summary")
        s["messages"] = old["messages"][-CFG["keep_recent"]:]
        s["compactions"] = 1
        save(s)
    return {"session_id": s["id"], "carried": bool(src)}


@app.get("/v1/sessions")
def list_sessions():
    out = []
    for sid, s in SESSIONS.items():
        out.append({
            "id": sid,
            "created": s.get("created"),
            "messages": len(s.get("messages", [])),
            "est_tokens": est_tokens([{"content": effective_system(s)}] + s.get("messages", [])),
            "compactions": s.get("compactions", 0),
        })
    return {"sessions": sorted(out, key=lambda x: -(x["created"] or 0))}


@app.get("/v1/sessions/{sid}")
def get_session(sid: str):
    if sid in SESSIONS:
        return SESSIONS[sid]
    p = _path(sid)
    if p.exists():
        return json.loads(p.read_text())
    raise HTTPException(404, "session not found")


@app.delete("/v1/sessions/{sid}")
def delete_session(sid: str):
    SESSIONS.pop(sid, None)
    p = _path(sid)
    if p.exists():
        p.unlink()
        return {"deleted": sid}
    raise HTTPException(404, "session not found")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="auto-compacting proxy for llama-server")
    ap.add_argument("--backend", default=os.environ.get("BACKEND_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8737")))
    ap.add_argument("--context-window", type=int, default=None,
                    help="override; default probes backend /props n_ctx, else 16384")
    ap.add_argument("--threshold", type=float, default=float(os.environ.get("COMPACTION_THRESHOLD", "0.80")))
    ap.add_argument("--keep-recent", type=int, default=int(os.environ.get("KEEP_RECENT", "6")))
    ap.add_argument("--system", default=os.environ.get("SYSTEM_PROMPT", "You are a helpful assistant."))
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR", str(Path.home() / ".llama-compact" / "sessions")))
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"),
                    help="bind address; use 0.0.0.0 to reach it from other devices")
    a = ap.parse_args()

    CFG.update(backend=a.backend, threshold=a.threshold,
               keep_recent=a.keep_recent, system=a.system, data_dir=a.data_dir)
    if a.context_window:
        CFG["context_window"] = a.context_window
    else:
        try:
            with httpx.Client(timeout=5) as c:
                nctx = c.get(f"{a.backend}/props").json().get("n_ctx")
            if nctx:
                CFG["context_window"] = int(nctx)
                print(f"[props] backend context window: {nctx}", flush=True)
        except Exception:
            pass  # keep 16384 default

    print(f"llama-compact: backend={CFG['backend']} window={CFG['context_window']} "
          f"trigger={int(CFG['context_window'] * CFG['threshold'])} tok, "
          f"keep_recent={CFG['keep_recent']}, data={CFG['data_dir']}", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()