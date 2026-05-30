from types import SimpleNamespace as NS

from ctxmem.bench.tasks import grade, mask
from ctxmem.harness.agent import ARMS, run_task


def test_mask_hides_internal_symbols_keeps_imports():
    code = "call memcpy\ncall inflate_fast\nmov rax,QWORD PTR [rip+crc_table]\njmp inflate_fast"
    m = mask(code, {"inflate_fast"})
    assert m == "call memcpy\ncall FUNC\nmov rax,QWORD PTR [rip+DATA]\njmp FUNC"


def test_grade():
    task = {"truth": {"project": "zlib", "function": "crc32_z", "changed_in": ["1.2.12", "1.3"]}}
    g = grade(task, {"project": "zlib", "function": "crc32_z", "changed_in": ["v1.2.12", "1.3"], "notes": ""})
    assert g == {"identified": True, "changed_exact": True, "changed_f1": 1.0}
    g = grade(task, {"project": "zlib", "function": "crc32", "changed_in": ["1.2.12"], "notes": ""})
    assert g["identified"] is False and 0 < g["changed_f1"] < 1
    assert grade(task, None)["identified"] is False


class StubClient:
    """Scripted model: one search call, then submit_answer. Records every request body."""

    def __init__(self):
        self.requests = []
        script = [
            [NS(type="tool_use", id="t1", name="search", input={"query": "crc"})],
            [NS(type="tool_use", id="t2", name="submit_answer",
                input={"project": "demo", "function": "crc32", "changed_in": [], "notes": ""})],
        ]
        self._script = iter(script)
        self.messages = self
        self.beta = NS(messages=self)

    def create(self, **kw):
        import copy
        self.requests.append(copy.deepcopy(kw))       # snapshot: the harness reuses its list
        content = next(self._script)
        return NS(content=content, stop_reason="tool_use", context_management=None,
                  usage=NS(input_tokens=100, cache_read_input_tokens=900 * len(self.requests),
                           cache_creation_input_tokens=50, output_tokens=20))


class StubPager:
    conn = embedder = None

    def search(self, query, **kw):
        return "# search\nc:abc  demo:crc32"


def test_agent_loop_is_append_only_and_accounts_usage():
    client = StubClient()
    task = {"id": "demo:crc32:gcc-O0", "prompt": "identify"}
    res = run_task(client, task, ARMS["paged"], StubPager())
    assert res.stop == "submitted" and res.answer["function"] == "crc32"
    r1, r2 = client.requests
    # frozen system/tools, and request 1's messages are an exact prefix of request 2's
    assert r1["system"] == r2["system"] and r1["tools"] == r2["tools"]
    assert len(r2["messages"]) == len(r1["messages"]) + 2
    assert repr(r2["messages"][: len(r1["messages"])]) == repr(r1["messages"])
    s = res.summary()
    assert s["turns"] == 2 and s["tool_calls"] == 2 and s["cost_usd"] > 0
    assert s["peak_context"] == 100 + 1800 + 50
