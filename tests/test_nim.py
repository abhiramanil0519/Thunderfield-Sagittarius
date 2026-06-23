import json
from types import SimpleNamespace as NS

from ctxmem.harness.nim import NimArm, _evict, run_task_nim


def call(i, name, args):
    return NS(id=f"c{i}", function=NS(name=name, arguments=json.dumps(args)))


class StubNim:
    def __init__(self, n_searches):
        script = [[call(i, "search", {"query": f"q{i}"})] for i in range(n_searches)]
        script.append([call(99, "submit_answer", {"project": "demo", "function": "f", "changed_in": [], "notes": ""})])
        self._it = iter(script)
        self.chat = NS(completions=self)

    def create(self, **kw):
        return NS(usage=NS(prompt_tokens=1000, completion_tokens=10, prompt_tokens_details=None),
                  choices=[NS(message=NS(content="", tool_calls=next(self._it)))])


class BigPager:
    conn = embedder = None

    def search(self, query, **kw):
        return "# search\n" + "\n".join(f"c:{i:012x}  demo:f{i}  " + "x" * 400 for i in range(20))


def test_append_only_run_has_high_prefix_reuse():
    res = run_task_nim(StubNim(4), "m", {"id": "t", "prompt": "p"}, NimArm("paged", "paged"), BigPager())
    s = res.summary()
    assert s["stop"] == "submitted" and s["evictions"] == 0
    assert s["prefix_reuse"] > 0.6              # every request extends the previous one


def test_eviction_keeps_handles_on_paged_and_breaks_prefix():
    arm = NimArm("paged+evict", "paged", evict_high=3000, evict_low=1500, keep_last=1)
    res = run_task_nim(StubNim(6), "m", {"id": "t", "prompt": "p"}, arm, BigPager())
    s = res.summary()
    assert s["evictions"] > 0
    assert any(t.prefix_reuse < 0.5 for t in res.turns[1:] if t.evicted)   # eviction edits history


def test_evict_stub_contents():
    msgs = [{"role": "tool", "content": "c:0123456789ab big " + "x" * 8000},
            {"role": "tool", "content": "recent " + "y" * 8000}]
    assert _evict(msgs, NimArm("p", "paged", evict_high=1000, evict_low=100, keep_last=1)) == 1
    assert "c:0123456789ab" in msgs[0]["content"] and msgs[1]["content"].startswith("recent")
    msgs = [{"role": "tool", "content": "c:0123456789ab big " + "x" * 8000},
            {"role": "tool", "content": "recent"}]
    _evict(msgs, NimArm("n", "naive", evict_high=1000, evict_low=100, keep_last=1))
    assert "c:" not in msgs[0]["content"]       # naive arm: content is simply gone
