"""Provider-neutral research harness over an OpenAI-compatible endpoint (NVIDIA NIM by default)."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from .agent import NAIVE_TOOLS, PAGED_TOOLS, SUBMIT_TOOL, SYSTEM, Arm, ToolBox

NIM_BASE_URL = os.environ.get("CTXMEM_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1")


@dataclass
class NimArm:
    name: str
    tools: str


NIM_ARMS = {"naive": NimArm("naive", "naive"), "paged": NimArm("paged", "paged")}


def est_tokens(s: str) -> int:
    return max(1, len(s) // 4)


def to_openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in tools]


def nim_client():
    from openai import OpenAI
    key = os.environ.get("NVIDIA_API_KEY")
    kf = Path(os.environ.get("CTXMEM_HOME", Path.home() / "ctxmem")) / "nvidia.key"
    if not key and kf.exists():
        key = kf.read_text().strip()
    if not key:
        raise SystemExit(f"no NVIDIA API key: set NVIDIA_API_KEY or write it to {kf}")
    return OpenAI(base_url=NIM_BASE_URL, api_key=key, max_retries=6, timeout=180)


@dataclass
class NimTurn:
    i: int
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int | None
    est_context: int
    prefix_reuse: float
    tool_calls: list[str]
    tool_result_chars: int
    evicted: int
    seconds: float


@dataclass
class NimResult:
    task_id: str
    arm: str
    model: str
    answer: dict | None = None
    stop: str = "max_turns"
    error: str | None = None
    turns: list[NimTurn] = field(default_factory=list)

    def summary(self) -> dict:
        t = self.turns
        return {"task": self.task_id, "arm": self.arm, "model": self.model, "stop": self.stop,
                "turns": len(t), "tool_calls": sum(len(x.tool_calls) for x in t),
                "prompt_tokens": sum(x.prompt_tokens for x in t),
                "peak_prompt_tokens": max((x.prompt_tokens for x in t), default=0),
                "completion_tokens": sum(x.completion_tokens for x in t),
                "prefix_reuse": 0.0, "evictions": 0,
                "seconds": round(sum(x.seconds for x in t), 1), "error": self.error}


def run_task_nim(client, model: str, task: dict, arm: NimArm, pager, *, max_turns: int = 16,
                 temperature: float = 0.0, log=None) -> NimResult:
    box = ToolBox(Arm(arm.name, arm.tools), pager)
    schemas = (NAIVE_TOOLS if arm.tools == "naive" else PAGED_TOOLS)
    tools = to_openai_tools(sorted(schemas, key=lambda t: t["name"]) + [SUBMIT_TOOL])
    messages: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["prompt"]}]
    res = NimResult(task["id"], arm.name, model)

    for i in range(max_turns):
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(model=model, messages=messages, tools=tools,
                                                  tool_choice="auto", temperature=temperature, max_tokens=4096)
        except Exception as e:
            res.stop, res.error = "api_error", f"{type(e).__name__}: {e}"[:500]
            break
        u = resp.usage
        turn = NimTurn(i, u.prompt_tokens if u else 0, u.completion_tokens if u else 0, None,
                       est_tokens(json.dumps(messages)), 0.0, [], 0, 0, round(time.perf_counter() - t0, 2))
        res.turns.append(turn)
        msg = resp.choices[0].message
        calls = msg.tool_calls or []
        messages.append({"role": "assistant", "content": msg.content or "",
                         **({"tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                            for c in calls]} if calls else {})})
        if not calls:
            res.stop = "no_tool_call"
            break
        for c in calls:
            turn.tool_calls.append(c.function.name)
            args = json.loads(c.function.arguments or "{}")
            if c.function.name == "submit_answer":
                res.answer, res.stop = args, "submitted"
                out = "received"
            else:
                try:
                    out = box.call(c.function.name, args)
                except Exception as e:
                    out = f"error: {e}"
            turn.tool_result_chars += len(out)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": out})
        if log:
            log(json.dumps({"task": task["id"], "arm": arm.name, **turn.__dict__}))
        if res.stop == "submitted":
            break
    return res
