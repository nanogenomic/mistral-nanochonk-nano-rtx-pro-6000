#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Cleanroom OpenAI / Coding-Agent Compatibility Gateway for Mistral 5 Nano (NemoChonk-95B-A7B).

Fixes 4 real-world production friction points on Mistral's vLLM fork:
  1. Maps `chat_template_kwargs.reasoning_effort` (off/low/medium/high/xhigh) -> top-level `reasoning_effort` (low/high/max).
  2. Translates `message.reasoning` / `delta.reasoning` -> `reasoning_content` (while preserving original fields).
  3. Fixes Mistral vLLM's 9-char alphanumeric tool-call ID truncation collisions via reversible session-scoped base62 mapping.
  4. Fails closed (HTTP 503) on `/v1/models` and `/health` while upstream vLLM is still booting, and proxies `/metrics`.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import string
from typing import Any

from aiohttp import ClientSession, ClientTimeout, web

UPSTREAM = os.environ.get("M5_UPSTREAM", "http://127.0.0.1:18012").rstrip("/")
LISTEN_HOST = os.environ.get("M5_GATEWAY_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("M5_GATEWAY_PORT", "8012"))
SERVED_MODEL = os.environ.get("M5_SERVED_MODEL", "nemochonk-nano-95b-a7b")

B62 = string.digits + string.ascii_letters
EFFORT_MAP = {"off": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
VALID_MISTRAL_ID = re.compile(r"^[A-Za-z0-9]{9}$")


def to_mistral_id(orig_id: str, forward: dict[str, str], reverse: dict[str, str]) -> str:
    if orig_id in forward:
        return forward[orig_id]
    if VALID_MISTRAL_ID.match(orig_id) and orig_id not in reverse:
        forward[orig_id] = orig_id
        reverse[orig_id] = orig_id
        return orig_id
    salt = 0
    while True:
        digest = hashlib.sha256(f"{orig_id}:{salt}".encode("utf-8")).digest()
        val = int.from_bytes(digest[:8], "big")
        chars = []
        for _ in range(9):
            chars.append(B62[val % 62])
            val //= 62
        cand = "".join(chars)
        if cand not in reverse:
            forward[orig_id] = cand
            reverse[cand] = orig_id
            return cand
        salt += 1


def normalize_request(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    out = dict(payload)
    ctk = out.pop("chat_template_kwargs", None)
    if isinstance(ctk, dict) and "reasoning_effort" in ctk and "reasoning_effort" not in out:
        raw_eff = str(ctk["reasoning_effort"]).lower().strip()
        out["reasoning_effort"] = EFFORT_MAP.get(raw_eff, "high")
    elif "reasoning_effort" in out:
        raw_eff = str(out["reasoning_effort"]).lower().strip()
        out["reasoning_effort"] = EFFORT_MAP.get(raw_eff, raw_eff)

    fwd: dict[str, str] = {}
    rev: dict[str, str] = {}
    msgs = out.get("messages")
    if isinstance(msgs, list):
        new_msgs = []
        for m in msgs:
            if not isinstance(m, dict):
                new_msgs.append(m)
                continue
            mc = dict(m)
            if mc.get("role") == "tool" and isinstance(mc.get("tool_call_id"), str):
                mc["tool_call_id"] = to_mistral_id(mc["tool_call_id"], fwd, rev)
            tcs = mc.get("tool_calls")
            if isinstance(tcs, list):
                new_tcs = []
                for tc in tcs:
                    if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                        tcc = dict(tc)
                        tcc["id"] = to_mistral_id(tc["id"], fwd, rev)
                        new_tcs.append(tcc)
                    else:
                        new_tcs.append(tc)
                mc["tool_calls"] = new_tcs
            new_msgs.append(mc)
        out["messages"] = new_msgs
    return out, rev


def patch_response_obj(obj: dict[str, Any], rev: dict[str, str]) -> dict[str, Any]:
    choices = obj.get("choices")
    if not isinstance(choices, list):
        return obj
    for ch in choices:
        if not isinstance(ch, dict):
            continue
        for key in ("message", "delta"):
            blk = ch.get(key)
            if not isinstance(blk, dict):
                continue
            if "reasoning" in blk and "reasoning_content" not in blk:
                blk["reasoning_content"] = blk["reasoning"]
            tcs = blk.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if isinstance(tc, dict) and isinstance(tc.get("id"), str) and tc["id"] in rev:
                        tc["id"] = rev[tc["id"]]
    return obj


async def proxy_chat(request: web.Request) -> web.StreamResponse:
    raw = await request.json()
    norm_payload, rev = normalize_request(raw)
    stream = bool(norm_payload.get("stream", False))
    sess: ClientSession = request.app["http"]
    async with sess.post(f"{UPSTREAM}/v1/chat/completions", json=norm_payload) as resp:
        if not stream:
            data = await resp.json()
            if isinstance(data, dict):
                data = patch_response_obj(data, rev)
            return web.json_response(data, status=resp.status)
        out = web.StreamResponse(status=resp.status, headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await out.prepare(request)
        async for line_b in resp.content:
            line = line_b.decode("utf-8", errors="replace")
            if line.startswith("data: ") and line.strip() != "data: [DONE]":
                try:
                    chunk = json.loads(line[6:])
                    if isinstance(chunk, dict):
                        chunk = patch_response_obj(chunk, rev)
                        line = f"data: {json.dumps(chunk)}\n"
                except Exception:
                    pass
            await out.write(line.encode("utf-8"))
        await out.write_eof()
        return out


async def proxy_pass(request: web.Request) -> web.Response:
    sess: ClientSession = request.app["http"]
    url = f"{UPSTREAM}{request.path_qs}"
    try:
        async with sess.request(request.method, url, data=await request.read()) as resp:
            body = await resp.read()
            return web.Response(status=resp.status, body=body, content_type=resp.content_type)
    except Exception as exc:
        return web.json_response({"error": f"upstream_booting_or_unreachable: {exc}"}, status=503)


async def on_startup(app: web.Application) -> None:
    app["http"] = ClientSession(timeout=ClientTimeout(total=1800))


async def on_cleanup(app: web.Application) -> None:
    await app["http"].close()


def build_app() -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_post("/v1/chat/completions", proxy_chat)
    app.router.add_route("*", "/{tail:.*}", proxy_pass)
    return app


if __name__ == "__main__":
    web.run_app(build_app(), host=LISTEN_HOST, port=LISTEN_PORT)
