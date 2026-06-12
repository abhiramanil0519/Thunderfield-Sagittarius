"""Provider-neutral research harness over an OpenAI-compatible endpoint (NVIDIA NIM by default).

Same tools, pager, tasks and grading as the Claude harness (agent.py); what differs:

* Eviction is client-side, with high/low watermarks (no server-side clearing on NIM).
  Evicted tool results become a stub; on the paged arm the stub keeps the handles, so the
  agent can re-page exactly what it needs. On the naive arm the content is simply gone.
* Prompt-cache effects are measured provider-independently as *prefix reuse*: the fraction
  of each request (serialized tools + messages) that is byte-identical to the previous
  request's prefix. That is the upper bound any prefix/KV cache can reuse. Every eviction
  edits history and breaks the prefix at that point; watermark batching amortizes it.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .agent import NAIVE_TOOLS, PAGED_TOOLS, SUBMIT_TOOL, SYSTEM, Arm, ToolBox

NIM_BASE_URL = os.environ.get("CTXMEM_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1")
HANDLE_RE = re.compile(r"c:[0-9a-f]{12}")


@dataclass
class NimArm:
    name: str
    tools: str                        # "naive" | "paged"
    evict_high: int | None = None     # est. tokens; evict when context exceeds this
    evict_low: int = 0                # ...down to this
    keep_last: int = 2                # never evict the most recent N tool results


NIM_ARMS = {
    "naive":       NimArm("naive", "naive"),
    "paged":       NimArm("paged", "paged"),
    "naive+evict": NimArm("naive+evict", "naive", evict_high=24000, evict_low=12000),
    "paged+evict": NimArm("paged+evict", "paged", evict_high=24000, evict_low=12000),
}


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
    prefix_reuse: float               # fraction of this request identical to previous request's prefix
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
        # token-weighted prefix reuse across the run (first request has nothing to reuse)
        w = sum(x.est_context for x in t[1:])
        reuse = sum(x.prefix_reuse * x.est_context for x in t[1:]) / w if w else 0.0
        return {"task": self.task_id, "arm": self.arm, "model": self.model, "stop": self.stop,
                "turns": len(t), "tool_calls": sum(len(x.tool_calls) for x in t),
                "prompt_tokens": sum(x.prompt_tokens for x in t),
                "peak_prompt_tokens": max((x.prompt_tokens for x in t), default=0),
                "completion_tokens": sum(x.completion_tokens for x in t),
                "prefix_reuse": round(reuse, 3), "evictions": sum(x.evicted for x in t),
                "seconds": round(sum(x.seconds for x in t), 1), "error": self.error}


def _evict(messages: list[dict], arm: NimArm) -> int:
    """Watermark eviction: when over `high`, stub out oldest tool results until under `low`."""
    if arm.evict_high is None:
        return 0
    size = est_tokens(json.dumps(messages))
    if size <= arm.evict_high:
        return 0
    tool_idx = [i for i, m in enumerate(messages) if m["role"] == "tool" and not m.get("_evicted")]
    candidates = tool_idx[: max(0, len(tool_idx) - arm.keep_last)]
    n = 0
    for i in candidates:
        if size <= arm.evict_low:
            break
        m = messages[i]
        before = len(m["content"])
        if arm.tools == "paged":
            hs = list(dict.fromkeys(HANDLE_RE.findall(m["content"])))[:10]
            m["content"] = ("[evicted by context manager; handles: " + " ".join(hs) + " - expand to recover]"
                            if hs else "[evicted by context manager]")
        else:
            m["content"] = "[evicted by context manager: earlier search results removed]"
        m["_evicted"] = True
        size -= (before - len(m["content"])) // 4
        n += 1
    return n


def _wire(messages: list[dict]) -> list[dict]:
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]


def run_task_nim(client, model: str, task: dict, arm: NimArm, pager, *, max_turns: int = 16,
                 temperature: float = 0.0, log=None) -> NimResult:
    box = ToolBox(Arm(arm.name, arm.tools), pager)
    schemas = (NAIVE_TOOLS if arm.tools == "naive" else PAGED_TOOLS)
    tools = to_openai_tools(sorted(schemas, key=lambda t: t["name"]) + [SUBMIT_TOOL])   # frozen order
    messages: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["prompt"]}]
    res = NimResult(task["id"], arm.name, model)
    prev_wire = ""
    nudged = False

    for i in range(max_turns):
        if i == max_turns - 2 and res.answer is None:   # turn budget: force a best-effort answer
            messages.append({"role": "user", "content": "Turn limit almost reached: call submit_answer now with your best answer."})
        evicted = _evict(messages, arm)
        wire_msgs = _wire(messages)
        # render order as providers do: tools, then messages (a sort_keys dict would put tools last)
        wire = json.dumps(tools, sort_keys=True) + json.dumps(wire_msgs, sort_keys=True)
        reuse = len(os.path.commonprefix([prev_wire, wire])) / len(wire) if prev_wire else 0.0
        prev_wire = wire
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(model=model, messages=wire_msgs, tools=tools,
                                                  tool_choice="auto", temperature=temperature, max_tokens=4096)
        except Exception as e:  # rate limits are retried by the client; anything left is recorded
            res.stop, res.error = "api_error", f"{type(e).__name__}: {e}"[:500]
            break
        u = resp.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None) if u else None
        turn = NimTurn(i, u.prompt_tokens if u else 0, u.completion_tokens if u else 0, cached,
                       est_tokens(wire), round(reuse, 4), [], 0, evicted, round(time.perf_counter() - t0, 2))
        res.turns.append(turn)
        msg = resp.choices[0].message
        calls = msg.tool_calls or []
        messages.append({"role": "assistant", "content": msg.content or "",
                         **({"tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                            for c in calls]} if calls else {})})
        if not calls:
            if nudged:
                res.stop = "no_tool_call"
                break
            nudged = True       # some models answer in prose: ask once for the tool call
            messages.append({"role": "user", "content": "Call submit_answer with your final answer."})
            continue
        for c in calls:
            turn.tool_calls.append(c.function.name)
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError as e:
                out = f"error: arguments were not valid JSON ({e})"
                messages.append({"role": "tool", "tool_call_id": c.id, "content": out})
                continue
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
