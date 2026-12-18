# llama-compact

Auto-compacting proxy for a llama.cpp server with a small context window (16k).
It sits **in front of** llama-server (never modifies it) and, before the window
runs out, summarizes older turns into a structured **session state** carried
forward — so chat continues seamlessly instead of silently truncating.

Works with the built-in web UI: the UI keeps showing your full transcript;
the model receives the compacted context.

## How it works

- Token usage is estimated (~4 chars/token + overhead). At **80% of the window**
  (default: 13,107 of 16,384 tokens) it compacts before forwarding:
  - older turns → one summarized session-state (goals, constraints, progress,
    decisions, next steps, critical context) injected into the system prompt;
  - the most recent 6 messages kept verbatim;
  - a hard guard drops oldest kept messages if still over budget, so the
    backend window is never exhausted.
- Streaming (SSE) and non-streaming pass through unchanged; `/props` and
  `/v1/models` are passed through so the UI's context gauge keeps working.
- If the summarization call fails, it falls back to dropping old turns —
  overflow is impossible either way.
- Optional stateful session mode: send `session_id` (field or `X-Session-Id`
  header) with only new messages; history lives server-side and survives
  restarts (`~/.llama-compact/sessions/`).

## Deploy on the model machine

```bash
# 1. copy this folder there (scp over tailnet), e.g.:
scp -r ~/llama-compact user@MODEL-BOX:~/llama-compact

# 2. on the model box (python 3.10+):
cd ~/llama-compact
python3 -m pip install -r requirements.txt
BACKEND_URL=http://127.0.0.1:8080 bash start.sh   # your llama-server URL
```

The proxy listens on `127.0.0.1:8737`. Point the browser at
`http://127.0.0.1:8737` instead of llama-server's port — the built-in UI
works unchanged. To reach it from your phone/other devices, start it with
`--host 0.0.0.0` (or `HOST=0.0.0.0`) and use the box's tailnet IP.

Knobs (env or flags): `COMPACTION_THRESHOLD` (0.80), `KEEP_RECENT` (6),
`PORT` (8737), `--context-window` (auto-probed from llama-server `/props`
n_ctx when unset), `SYSTEM_PROMPT`, `DATA_DIR`.

## Use

Any OpenAI-format client works as-is (full history per request):

```bash
curl -s http://127.0.0.1:8737/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}]}'
```

Stateful mode (scripts/REPL): send `session_id` + only new messages; the
response carries `X-Session-Id` and `X-Compacted: 1` when compaction fired.
`chat_client.py` is a bundled REPL (`/compact /new /history /exit`).
Other endpoints: `POST /v1/compact`, `POST /v1/sessions/new`
(`{"from_session": id}` carries state into a fresh id), `GET /v1/sessions`,
`GET /v1/sessions/{id}`, `DELETE /v1/sessions/{id}`, `GET /health`.

## Tests

`tests/run_tests.py` drives the proxy against `tests/stub_backend.py`
(fake OpenAI backend, n_ctx 16384): props passthrough, small chats, overflow
compaction (stateful + transparent), streaming, manual compact, carried
sessions. 14/14 pass. Run with:

```bash
python3 -m uvicorn --app-dir tests stub_backend:app --port 8799 &
python3 compact_proxy.py --backend http://127.0.0.1:8799 --port 8737 --data-dir /tmp/lc-test-data &
python3 tests/run_tests.py
```