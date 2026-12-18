#!/usr/bin/env python3
"""Minimal REPL client for the llama-compact proxy.
Sends only new messages; the proxy owns history and auto-compacts.
Commands: /compact  /new  /history  /exit"""
import argparse
import json
import sys
import uuid

import httpx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8737")
    ap.add_argument("--no-stream", action="store_true")
    a = ap.parse_args()
    sid = uuid.uuid4().hex
    client = httpx.Client(timeout=300.0)
    print(f"session {sid} — proxy at {a.url}")

    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/exit":
            break
        if text == "/compact":
            r = client.post(f"{a.url}/v1/compact", json={"session_id": sid})
            print(json.dumps(r.json(), indent=2)[:2000])
            continue
        if text == "/new":
            sid = uuid.uuid4().hex
            print(f"new session {sid}")
            continue
        if text == "/history":
            r = client.get(f"{a.url}/v1/sessions/{sid}")
            print(json.dumps(r.json(), indent=2)[:4000])
            continue

        try:
            if a.no_stream:
                r = client.post(f"{a.url}/v1/chat/completions",
                               json={"messages": [{"role": "user", "content": text}],
                                     "session_id": sid})
                print("assistant> " + r.json()["choices"][0]["message"]["content"])
            else:
                out = []
                with client.stream("POST", f"{a.url}/v1/chat/completions",
                                  json={"messages": [{"role": "user", "content": text}],
                                        "session_id": sid, "stream": True}) as s:
                    for line in s.iter_lines():
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        d = json.loads(line[6:])
                        out.append(d.get("choices", [{}])[0].get("delta", {}).get("content", ""))
                print("assistant> " + "".join(out))
        except Exception as e:
            print(f"error: {e}", file=sys.stderr)
    client.close()


if __name__ == "__main__":
    main()