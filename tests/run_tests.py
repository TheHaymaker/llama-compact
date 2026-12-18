#!/usr/bin/env python3
"""Drive the compaction proxy against the stub backend and assert behavior."""
import json
import sys
import uuid

import httpx

PROXY = "http://127.0.0.1:8737"
STUB = "http://127.0.0.1:8799"
sid = uuid.uuid4().hex
fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not cond:
        fails.append(name)


# 1. health reflects backend props (16384 window, trigger 13107)
h = httpx.get(f"{PROXY}/health", timeout=10).json()
check("health: window=16384, trigger=13107",
      h["context_window"] == 16384 and h["trigger_tokens"] == 13107, str(h))

# 1b. /props passthrough (built-in UI reads n_ctx from here)
p = httpx.get(f"{PROXY}/props", timeout=10).json()
check("props passthrough: n_ctx=16384", p.get("n_ctx") == 16384, str(p))

# 2. small conversation passes through untouched, session id returned
r = httpx.post(f"{PROXY}/v1/chat/completions",
               json={"messages": [{"role": "user", "content": "hello"}],
                     "session_id": sid}, timeout=30)
check("small chat: 200 + session id echoed",
      r.status_code == 200 and r.headers.get("x-session-id") == sid
      and r.headers.get("x-compacted") == "0", str(r.headers.get("x-compacted")))
last = httpx.get(f"{STUB}/last", timeout=10).json()
check("small chat: backend got system + 1 user msg",
      len(last["messages"]) == 2 and last["messages"][0]["role"] == "system")

# 3. push history past the trigger -> compaction fires
msgs = [{"role": "user", "content": f"task {i}: " + "detail " * 120} for i in range(120)]
r = httpx.post(f"{PROXY}/v1/chat/completions",
               json={"messages": msgs, "session_id": sid}, timeout=60)
check("overflow chat: X-Compacted=1", r.headers.get("x-compacted") == "1",
      str(r.headers.get("x-compacted")))
last = httpx.get(f"{STUB}/last", timeout=10).json()
payload_text = json.dumps(last["messages"])
check("overflow: backend payload under trigger",
      sum(max(1, len(str(m.get('content','')))//4)+4 for m in last["messages"]) < 13107,
      f"msgs={len(last['messages'])}")
check("overflow: system prompt carries carried state section",
      "Session state" in payload_text or "stub" in payload_text)

# 3b. transparent mode (built-in UI shape: full history, no session id)
msgs_t = [{"role": "user", "content": f"task {i}: " + "detail " * 120} for i in range(120)]
r = httpx.post(f"{PROXY}/v1/chat/completions",
               json={"messages": msgs_t}, timeout=60)
check("transparent overflow: X-Compacted=1, no session id required",
      r.status_code == 200 and r.headers.get("x-compacted") == "1"
      and not r.headers.get("x-session-id"), str(r.headers.get("x-compacted")))
last = httpx.get(f"{STUB}/last", timeout=10).json()
est = sum(max(1, len(str(m.get('content','')))//4)+4 for m in last["messages"])
check("transparent overflow: backend payload under trigger", est < 13107, f"msgs={len(last['messages'])} est={est}")
check("transparent overflow: summary framed in system prompt",
      "Session state" in json.dumps(last["messages"][0]))

# 4. streaming passthrough works
sid2 = uuid.uuid4().hex
with httpx.stream("POST", f"{PROXY}/v1/chat/completions",
                  json={"messages": [{"role": "user", "content": "hi"}],
                        "session_id": sid2, "stream": True}, timeout=30) as s:
    chunks = list(s.iter_text())
check("stream: SSE chunks + DONE received",
      s.status_code == 200 and any("[DONE]" in c for c in chunks),
      f"{len(chunks)} chunks")

# 5. session list + manual compact + carried new session
sessions = httpx.get(f"{PROXY}/v1/sessions", timeout=10).json()["sessions"]
check("sessions listed with token estimate",
      any(x["id"] == sid for x in sessions))
comp = httpx.post(f"{PROXY}/v1/compact", json={"session_id": sid}, timeout=60).json()
check("manual /v1/compact returns summary", bool(comp.get("summary")))
new = httpx.post(f"{PROXY}/v1/sessions/new", json={"from_session": sid}, timeout=60).json()
check("new session carries state", new["carried"] and bool(new["session_id"]))
full = httpx.get(f"{PROXY}/v1/sessions/{new['session_id']}", timeout=10).json()
check("carried session has summary + recent msgs",
      bool(full.get("summary")) and len(full["messages"]) >= 1)

print("\n" + ("ALL PASS" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)