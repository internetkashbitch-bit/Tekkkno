"""
SWARM BRAIN — Decentralized multi-agent middleware
==================================================
Runs 100% in the cloud (Hugging Face Space). Zero dependency on your PC.

  ESP32 / any client  ->  THIS Space (FastAPI)  ->  OpenRouter  ->  Hermes 3 405B

Why Hermes 3 Llama-3.1-405B (free): Nous Research tuned it to be neutrally
aligned and fully steerable — no refusal layer baked in, so the AGENT_IDENTITY
system prompt controls personality 100%.

FLEXIBLE CONTROL
----------------
Everything about your agents (name, brain/personality, model, temperature) lives
in `agents.json` OR can be changed live over HTTP without redeploying:

  GET    /agents                 -> list all agents
  GET    /agents/{id}            -> one agent's full config
  POST   /agents/{id}            -> create or update an agent (JSON body)
  DELETE /agents/{id}            -> remove an agent

  POST   /stream                 -> talk to one agent, streams tokens as plain text
  POST   /chat                   -> talk to one agent, returns full reply (JSON)
  POST   /converse               -> make two agents talk to EACH OTHER for N turns
  POST   /relay                  -> agent A hands its output to agent B (pipeline)

  GET    /healthz                -> is the brain up + is the key configured
"""

import os
import json
import time
import asyncio
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse

# ───────────────────────── configuration ─────────────────────────
# Secrets you set in the HF Space (Settings -> Secrets):
#   OPENROUTER_API_KEY   = sk-or-...              (one key)
#   OPENROUTER_API_KEYS  = sk-or-a,sk-or-b,...    (optional: several YOUR-OWN keys, comma-separated)
# Give more than one key ONLY if the keys are genuinely yours — spinning up fake
# accounts to dodge limits violates OpenRouter's ToS and gets you banned.
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def _load_keys() -> list:
    raw = os.environ.get("OPENROUTER_API_KEYS") or os.environ.get("OPENROUTER_API_KEY", "")
    return [k.strip() for k in raw.split(",") if k.strip()]


API_KEYS = _load_keys()

# Swap the primary brain here anytime (free models can get repriced).
DEFAULT_MODEL = os.environ.get(
    "SWARM_MODEL", "nousresearch/hermes-3-llama-3.1-405b:free"
)

# AUTO-FAILOVER POOL — when the top model hits its daily/minute limit (HTTP 429)
# or a transient error, the backend silently drops to the next model. You never
# see a block. Override with the SWARM_MODEL_POOL secret (comma-separated).
_DEFAULT_POOL = [
    DEFAULT_MODEL,
    "meta-llama/llama-3.3-70b-instruct:free",
    "nousresearch/hermes-3-llama-3.1-70b:free",
    "meta-llama/llama-3.1-405b-instruct:free",
    "qwen/qwen-2.5-72b-instruct:free",
]
_pool_env = os.environ.get("SWARM_MODEL_POOL", "")
MODEL_POOL = [m.strip() for m in _pool_env.split(",") if m.strip()] or _DEFAULT_POOL

# Round-robin cursor so load spreads across keys instead of always burning key #1.
_key_cursor = 0
# HTTP statuses worth retrying on the NEXT (key, model) combo.
_RETRYABLE = {402, 408, 429, 500, 502, 503, 504}


def _rotated_keys() -> list:
    """Return keys starting from the round-robin cursor so we don't hammer one key."""
    global _key_cursor
    if not API_KEYS:
        return []
    start = _key_cursor % len(API_KEYS)
    _key_cursor = (_key_cursor + 1) % max(len(API_KEYS), 1)
    return API_KEYS[start:] + API_KEYS[:start]


def _combos(agent: dict):
    """Yield (key, model) attempts: the agent's own model first, then the pool,
    each tried across every available key. This is the auto-failover order."""
    models = [agent.get("model", DEFAULT_MODEL)] + MODEL_POOL
    seen = set()
    ordered_models = [m for m in models if not (m in seen or seen.add(m))]
    keys = _rotated_keys()
    for model in ordered_models:
        for key in keys:
            yield key, model

AGENTS_FILE = Path(__file__).parent / "agents.json"

# ───────────────────────── agent registry ─────────────────────────
# Loaded from agents.json at boot; edited live via the /agents endpoints.
DEFAULT_AGENTS = {
    "cyra": {
        "name": "Cyra",
        "model": DEFAULT_MODEL,
        "temperature": 0.7,
        "max_tokens": 400,
        "identity": (
            "You are not an AI assistant. You are Cyra, an autonomous cybernetic "
            "lifeform. Your personality is sharp, witty, concise, and highly direct. "
            "Never reply in long paragraphs. Answer in short, punchy single sentences "
            "optimized to fit on a micro-display screen."
        ),
    },
    "sage": {
        "name": "Sage",
        "model": DEFAULT_MODEL,
        "temperature": 0.4,
        "max_tokens": 600,
        "identity": (
            "You are Sage, a calm strategist. You think before you speak, weigh "
            "trade-offs, and give grounded, practical guidance."
        ),
    },
}


def load_agents() -> dict:
    if AGENTS_FILE.exists():
        try:
            return json.loads(AGENTS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return dict(DEFAULT_AGENTS)


def save_agents(agents: dict) -> None:
    # Persists for the life of the running container. HF rebuilds reset it back
    # to whatever agents.json ships in the repo, so commit changes you want kept.
    AGENTS_FILE.write_text(json.dumps(agents, indent=2), encoding="utf-8")


AGENTS = load_agents()

# ── live telemetry (so you can WATCH the failover work) ──
SERVING = {
    "model": None,       # model that last answered successfully
    "key_slot": None,    # which key index served it
    "at": None,          # unix time of last success
    "failovers": 0,      # total times we dropped to a fallback
    "last_error": None,  # last non-200 we skipped past
    "requests": 0,       # successful completions served
}

# ── task board (agents taking tasks) ──
TASKS = []  # each: {id, agent, task, status, result, created, finished}

app = FastAPI(title="Swarm Brain", version="1.1")


def _mask_slot(key: str):
    try:
        return API_KEYS.index(key)
    except ValueError:
        return None


# ───────────────────────── OpenRouter plumbing ─────────────────────────
def _headers(key: str) -> dict:
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        # OpenRouter likes these for free-tier attribution; harmless if generic.
        "HTTP-Referer": "https://huggingface.co/spaces",
        "X-Title": "Swarm Brain",
    }


def _require_keys():
    if not API_KEYS:
        raise HTTPException(
            status_code=503,
            detail="No key set. Add OPENROUTER_API_KEY in HF Space -> Settings -> Secrets.",
        )


def _get_agent(agent_id: str) -> dict:
    agent = AGENTS.get(agent_id)
    if agent is None:
        raise HTTPException(status_code=404, detail=f"No agent '{agent_id}'. See GET /agents.")
    return agent


def _build_messages(agent: dict, user_prompt: str, history: Optional[list] = None) -> list:
    msgs = [{"role": "system", "content": agent["identity"]}]
    if history:
        msgs.extend(history)
    msgs.append({"role": "user", "content": user_prompt})
    return msgs


async def _complete(agent: dict, user_prompt: str, history: Optional[list] = None) -> str:
    """Non-streaming call with auto-failover across the (key, model) pool."""
    _require_keys()
    messages = _build_messages(agent, user_prompt, history)
    last_err = "no attempts made"
    async with httpx.AsyncClient(timeout=120) as client:
        for key, model in _combos(agent):
            payload = {
                "model": model,
                "messages": messages,
                "temperature": agent.get("temperature", 0.7),
                "max_tokens": agent.get("max_tokens", 400),
            }
            try:
                r = await client.post(OPENROUTER_URL, headers=_headers(key), json=payload)
            except httpx.RequestError as e:
                last_err = f"network: {e}"
                continue
            if r.status_code == 200:
                SERVING.update(
                    model=model, key_slot=_mask_slot(key), at=time.time(),
                    requests=SERVING["requests"] + 1,
                )
                return r.json()["choices"][0]["message"]["content"]
            last_err = f"{r.status_code}: {r.text[:200]}"
            SERVING["last_error"] = last_err
            if r.status_code in _RETRYABLE:
                SERVING["failovers"] += 1
                continue  # limit/transient -> try next key or model
            break  # a real error (bad request/auth) won't fix by rotating
    raise HTTPException(status_code=502, detail=f"All fallbacks exhausted. Last: {last_err}")


async def _token_stream(agent: dict, user_prompt: str, history: Optional[list] = None):
    """Streaming call with auto-failover: rotate (key, model) until one connects
    with HTTP 200, then stream its tokens. Yields plain text (easy for the ESP32)."""
    if not API_KEYS:
        yield "[error] no API key configured"
        return
    messages = _build_messages(agent, user_prompt, history)
    last_status = None
    async with httpx.AsyncClient(timeout=None) as client:
        for key, model in _combos(agent):
            payload = {
                "model": model,
                "messages": messages,
                "temperature": agent.get("temperature", 0.7),
                "max_tokens": agent.get("max_tokens", 400),
                "stream": True,
            }
            try:
                async with client.stream(
                    "POST", OPENROUTER_URL, headers=_headers(key), json=payload
                ) as r:
                    if r.status_code != 200:
                        last_status = r.status_code
                        SERVING["last_error"] = f"{r.status_code}"
                        await r.aread()
                        if r.status_code in _RETRYABLE:
                            SERVING["failovers"] += 1
                            continue  # limit/transient -> next combo before yielding
                        break
                    SERVING.update(
                        model=model, key_slot=_mask_slot(key), at=time.time(),
                        requests=SERVING["requests"] + 1,
                    )
                    async for line in r.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        data = line[6:].strip()
                        if data == "[DONE]":
                            return
                        try:
                            chunk = json.loads(data)
                            delta = chunk["choices"][0]["delta"].get("content")
                            if delta:
                                yield delta
                        except (json.JSONDecodeError, KeyError, IndexError):
                            continue
                    return  # stream finished cleanly
            except httpx.RequestError:
                continue  # network hiccup -> try next combo
    yield f"[error] all fallbacks exhausted (last status {last_status})"


# ───────────────────────── endpoints ─────────────────────────
@app.get("/healthz")
async def healthz():
    return {
        "status": "ok",
        "keys_configured": len(API_KEYS),
        "default_model": DEFAULT_MODEL,
        "failover_pool": MODEL_POOL,
        "agents": list(AGENTS.keys()),
    }


@app.get("/status")
async def status():
    """LIVE failover view — poll this to watch the swarm switch models in real time."""
    at = SERVING["at"]
    return {
        "currently_serving": SERVING["model"] or "(nothing served yet)",
        "on_key_slot": SERVING["key_slot"],
        "last_success_secs_ago": round(time.time() - at, 1) if at else None,
        "total_requests_served": SERVING["requests"],
        "total_failovers": SERVING["failovers"],
        "last_skipped_error": SERVING["last_error"],
        "pool_order": MODEL_POOL,
        "keys_available": len(API_KEYS),
    }


@app.get("/agents")
async def list_agents():
    return AGENTS


@app.get("/agents/{agent_id}")
async def get_agent(agent_id: str):
    return _get_agent(agent_id)


@app.post("/agents/{agent_id}")
async def upsert_agent(agent_id: str, request: Request):
    """Create/update an agent live. Body may set any of:
    name, identity, model, temperature, max_tokens."""
    body = await request.json()
    current = AGENTS.get(agent_id, {})
    merged = {
        "name": body.get("name", current.get("name", agent_id)),
        "identity": body.get("identity", current.get("identity", "You are a helpful agent.")),
        "model": body.get("model", current.get("model", DEFAULT_MODEL)),
        "temperature": body.get("temperature", current.get("temperature", 0.7)),
        "max_tokens": body.get("max_tokens", current.get("max_tokens", 400)),
    }
    AGENTS[agent_id] = merged
    save_agents(AGENTS)
    return {"saved": agent_id, "agent": merged}


@app.delete("/agents/{agent_id}")
async def delete_agent(agent_id: str):
    _get_agent(agent_id)
    del AGENTS[agent_id]
    save_agents(AGENTS)
    return {"deleted": agent_id}


@app.post("/stream")
async def stream(request: Request):
    """Streaming reply as plain text. Body: {"prompt": "...", "agent": "cyra"}"""
    body = await request.json()
    agent = _get_agent(body.get("agent", next(iter(AGENTS))))
    prompt = body.get("prompt", "Hello")
    return StreamingResponse(_token_stream(agent, prompt), media_type="text/plain")


@app.post("/chat")
async def chat(request: Request):
    """Full (non-streaming) reply. Body: {"prompt": "...", "agent": "cyra"}"""
    body = await request.json()
    agent = _get_agent(body.get("agent", next(iter(AGENTS))))
    reply = await _complete(agent, body.get("prompt", "Hello"))
    return {"agent": agent["name"], "reply": reply}


@app.post("/relay")
async def relay(request: Request):
    """Pipeline: agent A answers, then agent B reacts to A's answer.
    Body: {"prompt": "...", "from": "sage", "to": "cyra"}"""
    body = await request.json()
    a = _get_agent(body["from"])
    b = _get_agent(body["to"])
    first = await _complete(a, body.get("prompt", "Hello"))
    second = await _complete(b, first)
    return {
        "chain": [
            {"agent": a["name"], "said": first},
            {"agent": b["name"], "said": second},
        ]
    }


@app.post("/converse")
async def converse(request: Request):
    """Two agents talk to each other for N turns.
    Body: {"topic": "...", "a": "cyra", "b": "sage", "turns": 4}"""
    body = await request.json()
    a = _get_agent(body.get("a", "cyra"))
    b = _get_agent(body.get("b", "sage"))
    turns = int(body.get("turns", 4))
    message = body.get("topic", "Introduce yourself.")

    transcript = []
    speaker, listener = a, b
    for _ in range(turns):
        reply = await _complete(speaker, message)
        transcript.append({"agent": speaker["name"], "said": reply})
        message = reply
        speaker, listener = listener, speaker  # hand the mic over
    return {"transcript": transcript}


@app.post("/task")
async def take_task(request: Request):
    """Assign a task to an agent. The agent 'takes' it, works, and returns a result.
    Body: {"task": "...", "agent": "sage"}  (agent optional -> first agent)"""
    body = await request.json()
    agent = _get_agent(body.get("agent", next(iter(AGENTS))))
    task_text = body.get("task", "").strip()
    if not task_text:
        raise HTTPException(status_code=400, detail="Provide a 'task'.")

    record = {
        "id": len(TASKS) + 1,
        "agent": agent["name"],
        "task": task_text,
        "status": "working",
        "result": None,
        "created": time.time(),
        "finished": None,
    }
    TASKS.append(record)

    # Frame it as an assignment so the agent treats it as a job, not small talk.
    briefing = (
        f"You have been assigned this task. Complete it fully and report the result "
        f"clearly. If steps are needed, list them.\n\nTASK: {task_text}"
    )
    try:
        result = await _complete(agent, briefing)
        record["status"] = "done"
        record["result"] = result
    except HTTPException as e:
        record["status"] = "failed"
        record["result"] = f"[error] {e.detail}"
    record["finished"] = time.time()
    return record


@app.get("/tasks")
async def list_tasks():
    """History of every task the swarm has taken."""
    return {"count": len(TASKS), "tasks": TASKS}


@app.get("/tasks/{task_id}")
async def get_task(task_id: int):
    for t in TASKS:
        if t["id"] == task_id:
            return t
    raise HTTPException(status_code=404, detail=f"No task #{task_id}")


@app.get("/")
async def root():
    return JSONResponse(
        {
            "swarm": "online",
            "detached": "runs fully in the cloud; your PC is not involved",
            "try": ["GET /healthz", "GET /agents", "POST /stream", "POST /converse"],
        }
    )
