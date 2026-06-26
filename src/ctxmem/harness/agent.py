"""Research harness: one agent loop, swappable memory policies, full usage accounting.

Why our own harness (not Claude Code): we need to control and *measure* exactly what the
context-management literature argues about - prompt-cache hits, context growth, eviction -
per request, with identical prompts across arms.

Rules this harness follows (they are what keeps the prompt cache and Opus 5.5's thinking
blocks valid):
  * append-only history: never edit, reorder, or delete earlier turns client-side;
  * frozen `system` and `tools` for the whole session;
  * eviction only via server-side tool-result clearing (context editing), which the
    history-editing check does not count as an edit;
  * deterministic tool output (the pager guarantees byte-identical text for identical state).

Arms (see ARMS): the tool surface (naive full-code RAG vs handle paging) crossed with the
eviction policy (none vs server-side clearing with watermarks).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import anthropic

MODEL = "claude-opus-5-5"
# $ per million tokens, Claude Opus 5.5 (from the claude-api skill pricing table)
PRICE = {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write_5m": 5.00}

SYSTEM = (
    "You are a binary-analysis assistant with tools over a large, versioned index of compiled "
    "functions from C libraries (many releases, several compiler builds each). Work efficiently: "
    "your context is limited and every tool result costs context. When you are confident, call "
    "submit_answer exactly once."
)

SUBMIT_TOOL = {
    "name": "submit_answer",
    "description": "Submit the final answer. Call exactly once, when done.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "project": {"type": "string", "description": "library name, e.g. zlib"},
            "function": {"type": "string", "description": "function name"},
            "changed_in": {"type": "array", "items": {"type": "string"},
                           "description": "release versions in which this function's code changed vs the previous release"},
            "notes": {"type": "string"},
        },
        "required": ["project", "function", "changed_in", "notes"],
        "additionalProperties": False,
    },
}

PAGED_TOOLS = [
    {"name": "search", "description": "Search functions by natural language or pasted assembly. Returns compact handles (c:...), one line per function family (all versions/builds grouped). scope: current|history.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string"}, "k": {"type": "integer", "default": 8},
         "scope": {"type": "string", "enum": ["current", "history"], "default": "current"},
         "project": {"type": "string"}}, "required": ["query"]}},
    {"name": "expand", "description": "Page in detail for a handle. level: summary (versions, variants with their handles, callees, constants) < code (first max_lines instructions) < full.",
     "input_schema": {"type": "object", "properties": {
         "handle": {"type": "string"}, "level": {"type": "string", "enum": ["summary", "code", "full"], "default": "summary"},
         "max_lines": {"type": "integer", "default": 40}}, "required": ["handle"]}},
    {"name": "diff", "description": "Unified diff between two code variants (handles). Cheaper than expanding both.",
     "input_schema": {"type": "object", "properties": {
         "handle_a": {"type": "string"}, "handle_b": {"type": "string"}}, "required": ["handle_a", "handle_b"]}},
]

NAIVE_TOOLS = [
    {"name": "search", "description": "Semantic search over compiled functions. Returns the top-k matches with full code and their release/build.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string"}, "k": {"type": "integer", "default": 8}}, "required": ["query"]}},
]


@dataclass
class Arm:
    name: str
    tools: str                      # "paged" | "naive"
    clearing: dict | None = None    # server-side context-editing edit, or None


ARMS = {
    "naive":          Arm("naive", "naive"),
    "naive+clear":    Arm("naive+clear", "naive", {"type": "clear_tool_uses_20250919",
                                                    "trigger": {"type": "input_tokens", "value": 30000},
                                                    "keep": {"type": "tool_uses", "value": 3},
                                                    "clear_at_least": {"type": "input_tokens", "value": 10000}}),
    "paged":          Arm("paged", "paged"),
    "paged+clear":    Arm("paged+clear", "paged", {"type": "clear_tool_uses_20250919",
                                                    "trigger": {"type": "input_tokens", "value": 30000},
                                                    "keep": {"type": "tool_uses", "value": 3},
                                                    "clear_at_least": {"type": "input_tokens", "value": 10000}}),
}


@dataclass
class Turn:
    i: int
    input_tokens: int
    cache_read: int
    cache_write: int
    output_tokens: int
    context_tokens: int             # total prompt size seen by the model this request
    tool_calls: list[str]
    tool_result_chars: int
    seconds: float
    cleared: Any = None             # context-management report, if any


@dataclass
class RunResult:
    task_id: str
    arm: str
    answer: dict | None
    stop: str
    turns: list[Turn] = field(default_factory=list)
    error: str | None = None

    def cost(self) -> float:
        t = self.turns
        return (sum(x.input_tokens for x in t) * PRICE["input"] + sum(x.output_tokens for x in t) * PRICE["output"]
                + sum(x.cache_read for x in t) * PRICE["cache_read"]
                + sum(x.cache_write for x in t) * PRICE["cache_write_5m"]) / 1e6

    def summary(self) -> dict:
        t = self.turns
        prompt = sum(x.input_tokens + x.cache_read + x.cache_write for x in t)
        return {"task": self.task_id, "arm": self.arm, "stop": self.stop, "turns": len(t),
                "tool_calls": sum(len(x.tool_calls) for x in t),
                "peak_context": max((x.context_tokens for x in t), default=0),
                "prompt_tokens": prompt, "cache_read_ratio": round(sum(x.cache_read for x in t) / prompt, 3) if prompt else 0,
                "output_tokens": sum(x.output_tokens for x in t), "cost_usd": round(self.cost(), 4),
                "error": self.error}


class ToolBox:
    """Executes tool calls against the pager (paged arm) or the naive baseline."""

    def __init__(self, arm: Arm, pager):
        self.arm, self.pager = arm, pager

    def schemas(self) -> list[dict]:
        tools = NAIVE_TOOLS if self.arm.tools == "naive" else PAGED_TOOLS
        return sorted(tools, key=lambda t: t["name"]) + [SUBMIT_TOOL]      # frozen, deterministic

    def call(self, name: str, args: dict) -> str:
        p = self.pager
        if self.arm.tools == "naive":
            from ..baseline import naive_search
            if name == "search":
                return naive_search(p.conn, p.embedder, args["query"], int(args.get("k", 8)))
        else:
            if name == "search":
                return p.search(args["query"], k=int(args.get("k", 8)), scope=args.get("scope", "current"),
                                project=args.get("project"))
            if name == "expand":
                return p.expand(args["handle"], level=args.get("level", "summary"), max_lines=int(args.get("max_lines", 40)))
            if name == "diff":
                return p.diff(args["handle_a"], args["handle_b"])
        raise ValueError(f"unknown tool {name}")


def run_task(client: anthropic.Anthropic, task: dict, arm: Arm, pager, *, max_turns: int = 16,
             effort: str = "medium", log=None) -> RunResult:
    box = ToolBox(arm, pager)
    tools = box.schemas()
    messages: list[dict] = [{"role": "user", "content": task["prompt"]}]
    res = RunResult(task["id"], arm.name, None, "max_turns")
    kwargs: dict[str, Any] = dict(model=MODEL, max_tokens=8000, system=SYSTEM, tools=tools,
                                  cache_control={"type": "ephemeral"}, output_config={"effort": effort})
    betas = []
    if arm.clearing:
        betas.append("context-management-2025-06-27")
        kwargs["context_management"] = {"edits": [arm.clearing]}

    for i in range(max_turns):
        t0 = time.perf_counter()
        try:
            resp = client.beta.messages.create(messages=messages, betas=betas, **kwargs) if betas \
                else client.messages.create(messages=messages, **kwargs)
        except anthropic.APIStatusError as e:
            res.stop, res.error = "api_error", f"{e.status_code}: {e.message}"[:500]
            break
        u = resp.usage
        cr, cw = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
        turn = Turn(i, u.input_tokens, cr, cw, u.output_tokens, u.input_tokens + cr + cw, [], 0,
                    round(time.perf_counter() - t0, 2), getattr(resp, "context_management", None))
        res.turns.append(turn)
        if resp.stop_reason == "refusal":
            res.stop = "refusal"
            break
        messages.append({"role": "assistant", "content": resp.content})     # append verbatim (thinking intact)
        if resp.stop_reason != "tool_use":
            res.stop = resp.stop_reason
            break
        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            turn.tool_calls.append(block.name)
            if block.name == "submit_answer":
                res.answer, res.stop = dict(block.input), "submitted"
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": "received"})
                continue
            try:
                out = box.call(block.name, dict(block.input))
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": out})
            except Exception as e:  # tool errors go back to the model, never dropped
                out = f"error: {e}"
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": out, "is_error": True})
            turn.tool_result_chars += len(out)
        messages.append({"role": "user", "content": results})               # all results in one message
        if log:
            log(json.dumps({"task": task["id"], "arm": arm.name, **asdict(turn)}, default=str))
        if res.stop == "submitted":
            break
    return res
